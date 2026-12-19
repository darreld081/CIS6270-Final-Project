"""Native uniform-source PepDFM sampler and peptide evaluation utilities."""
from __future__ import annotations
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from kernel import common_target_draw, native_attempt_probability

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ASSETS = ROOT/'runs/pep_assets/MOG-DFM'
CHECKPOINT = 'ckpt/peptide/cnn_epoch200_lr0.0001_embed512_hidden256_loss3.1051.ckpt'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def source_classes(path, names, namespace=None):
    """Load selected, unchanged upstream class definitions without optional models."""
    tree = ast.parse(Path(path).read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError('Upstream class definitions missing')
    scope = dict(torch=torch, nn=nn, np=np)
    scope.update(namespace or {})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def load_model(assets=DEFAULT_ASSETS, device='cpu'):
    path = assets/'models/peptide_models.py'
    if sha(path) != '8ca98c1ebf1d2b09bd4ce3e98f936b8cde68a8f404446e083155c5564981a685':
        raise ValueError('Unexpected native PepDFM model source; review before execution')
    if sha(assets/CHECKPOINT) != '0b7040a7f28bc7a96fa99a809b001236d5215ec520aa42d8a5a704adcd9aa442':
        raise ValueError('Unexpected PepDFM checkpoint')
    scope = source_classes(path, ['GaussianFourierProjection', 'Dense', 'Swish', 'CNNModel'])
    model = scope['CNNModel'](alphabet_size=24, embed_dim=512, hidden_dim=256)
    model.load_state_dict(torch.load(assets/CHECKPOINT, map_location='cpu', weights_only=True), strict=True)
    return model.eval().requires_grad_(False).to(device)


def read_splits(assets=DEFAULT_ASSETS):
    import pyarrow as pa
    from pyarrow import ipc
    expected = json.loads((ROOT/'experiments/pepDFM/tests/reference_pair_report.json').read_text())['inputs_sha256']
    splits, audit, earlier = {}, {}, set()
    for split in ('train', 'val', 'test'):
        rows, paths = [], sorted((assets/'dataset/tokenized_peptide'/split).glob('*.arrow'))
        if not paths:
            raise FileNotFoundError('Missing peptide split '+split)
        for path in paths:
            key = 'MOG-DFM/'+str(path.relative_to(assets))
            if expected.get(key) != sha(path):
                raise ValueError('Dataset checksum mismatch: '+key)
            with pa.memory_map(str(path), 'r') as handle:
                for batch in ipc.open_stream(handle):
                    for ids, masks in zip(batch['input_ids'].to_pylist(), batch['attention_mask'].to_pylist(), strict=True):
                        for row, mask in zip(ids, masks, strict=True):
                            clean = tuple(t for t, keep in zip(row, mask, strict=True) if keep)
                            if len(clean) >= 8 and clean[0] == 0 and clean[-1] == 2 and all(4 <= t < 24 for t in clean[1:-1]):
                                rows.append(clean)
        unique = list(dict.fromkeys(rows))
        usable = [row for row in unique if row not in earlier]
        audit[split] = dict(records=len(rows), duplicates=len(rows)-len(unique), prior_overlap=len(unique)-len(usable), eligible=len(usable))
        splits[split] = usable
        earlier.update(unique)
    return splits, audit


def choose_targets(train, length=20, positions=(5, 6, 13, 14)):
    rows = [row for row in train if len(row) == length+2]
    if not rows:
        raise ValueError('Training records do not support requested length')
    pattern, count = Counter(tuple(row[i] for i in positions) for row in rows).most_common(1)[0]
    return dict(name='motif', length=length, positions=list(positions), targets=list(pattern), training_pattern_count=count)


@torch.inference_mode()
def sample(model, spec, n, k, *, gamma=0., value='independent', timing='independent',
           method='guided', rho_policy=None, seed=0, batch_size=64, device='cpu'):
    if k < 1 or n < 1 or gamma < 0 or value not in ('independent','joint','common') or timing not in ('independent','shared','stratified'):
        raise ValueError('Invalid sampler configuration')
    generator = torch.Generator(device=device).manual_seed(seed)
    positions = torch.tensor(spec['positions'], device=device, dtype=torch.long)
    targets = torch.tensor(spec['targets'], device=device, dtype=torch.long)
    m, length = len(positions), spec['length']+2
    grid = [i/k for i in range(k)] + [.999]
    if grid[-2] >= .999:
        raise ValueError('Budget too fine for native endpoint')
    chunks, matches, weights = [], np.zeros(k), np.zeros(k)
    started = time.perf_counter()
    for start in range(0, n, batch_size):
        bs = min(batch_size, n-start)
        x = torch.randint(4, 24, (bs, length), generator=generator, device=device)
        x[:, 0] = 0; x[:, -1] = 2
        if method == 'clamp':
            x[:, positions] = targets
        for step, t in enumerate(grid[:-1]):
            p = model(x=x, t=torch.full((bs,), t, device=device)).softmax(-1)
            y = torch.multinomial(p.reshape(-1,24),1,generator=generator).reshape(bs,length)
            pm = p[:, positions].double()
            pt = pm.gather(-1,targets.view(1,m,1).expand(bs,m,1)).squeeze(-1)
            r = pt.prod(-1)
            w = gamma*r/(1+gamma*r) if method == 'guided' else torch.zeros_like(r)
            if method == 'guided':
                base = y[:, positions]
                if value == 'common':
                    q = (1-w[:,None,None])*pm
                    q.scatter_add_(-1,targets.view(1,m,1).expand(bs,m,1),w[:,None,None].expand(bs,m,1))
                    y[:, positions] = common_target_draw(q, targets, generator=generator)
                else:
                    shape = (bs,1) if value == 'joint' else (bs,m)
                    coin = torch.rand(shape,device=device,dtype=torch.float64,generator=generator)
                    y[:, positions] = torch.where(coin < w[:,None],targets,base)
            d = native_attempt_probability(t, grid[step+1]-t, final=step==k-1)
            attempts = torch.rand(x.shape,device=device,generator=generator) < d
            if method == 'guided' and timing != 'independent' and step != k-1:
                if timing == 'shared':
                    if rho_policy is None:
                        rho = torch.ones(bs,device=device)
                    else:
                        mismatch = x[:,positions] != targets
                        cut = max(1,m//2)
                        rho = rho_policy(t,mismatch[:,:cut].sum(1),mismatch[:,cut:].sum(1),r).to(device).clamp(0,1)
                    use = torch.rand((bs,),device=device,generator=generator) < rho
                    shared = (torch.rand((bs,1),device=device,generator=generator) < d).expand(bs,m)
                    attempts[:,positions] = torch.where(use[:,None],shared,attempts[:,positions])
                else:
                    counts = torch.floor(m*d+torch.rand((bs,),device=device,generator=generator)).long()
                    ranks = torch.rand((bs,m),device=device,generator=generator).argsort(1).argsort(1)
                    attempts[:,positions] = ranks < counts[:,None]
            x = torch.where(attempts,y,x)
            if method == 'clamp':
                x[:,positions] = targets
            matches[step] += (x[:,positions] == targets).all(1).sum().item()
            weights[step] += w.sum().item()
        chunks.append(x.cpu().numpy().astype(np.int8))
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    return np.concatenate(chunks), dict(ms_per_seq=1000*elapsed/n, elapsed_seconds=elapsed,
        denoiser_sequence_evaluations=n*k, denoiser_batch_calls=k*((n+batch_size-1)//batch_size),
        motif_hit_trajectory=(matches/n).tolist(), mean_w_trajectory=(weights/n).tolist())


def js(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if a.sum()==0 or b.sum()==0:
        return None
    a=a/a.sum();b=b/b.sum();mid=(a+b)/2
    def kl(x):
        keep=x>0
        return float(np.sum(x[keep]*np.log2(x[keep]/mid[keep])))
    return .5*(kl(a)+kl(b))


def pattern_counts(rows,k,positions=None,where='all'):
    count=np.zeros(24**k)
    groups={}
    for row in rows:
        groups.setdefault(len(row),[]).append(row)
    for length,group in groups.items():
        if length-2<k:
            continue
        windows=np.lib.stride_tricks.sliding_window_view(np.asarray(group)[:,1:-1],k,axis=1)
        starts=np.arange(1,length-k)
        overlaps=np.array([any(p in range(i,i+k) for p in (positions or [])) for i in starts])
        if where=='outside': windows=windows[:,~overlaps]
        elif where=='spanning': windows=windows[:,overlaps]
        indices=(windows*(24**np.arange(k-1,-1,-1))).sum(-1)
        count+=np.bincount(indices.ravel(),minlength=24**k)
    return count


def evaluate(sequences, reference, train, spec, seed=0):
    interior=sequences[:,1:-1];n=len(sequences)
    rng=np.random.default_rng(seed)
    a=rng.integers(n,size=50000);b=(a+rng.integers(1,n,size=50000))%n if n>1 else a
    pos=spec['positions'];target=np.array(spec['targets'])
    valid=((interior>=4)&(interior<24)).all(1)&(sequences[:,0]==0)&(sequences[:,-1]==2)
    train_set=set(train);same=[r for r in train if len(r)==sequences.shape[1]]
    nearest=[]
    if same:
        bank=np.array(same,dtype=np.int8)[:,1:-1]
        for chunk in np.array_split(interior,max(1,(n+31)//32)):
            nearest.extend((chunk[:,None,:]!=bank[None,:,:]).mean(-1).min(-1).tolist())
    result=dict(num_samples=n,reference_size=len(reference),hit_rate=float((sequences[:,pos]==target).all(1).mean()),
        site_hit_rates=(sequences[:,pos]==target).mean(0).tolist(),valid_fraction=float(valid.mean()),
        residue_only_valid_fraction=float(((interior>=4)&(interior<24)).all(1).mean()),
        special_token_fraction=float((interior<4).mean()),unique_fraction=float(len(np.unique(sequences,axis=0))/n),
        diversity=float((interior[a]!=interior[b]).mean()),
        memorization_fraction=float(np.mean([tuple(row) in train_set for row in sequences.tolist()])),
        mean_nearest_training_hamming=float(np.mean(nearest)) if nearest else None)
    for k in [1,2,3]:
        for where in ['all','outside','spanning']:
            result[f'{where}_{k}mer_js']=js(pattern_counts(sequences,k,pos,where),pattern_counts(reference,k,pos,where))
    hist=np.stack([np.bincount(row,minlength=24) for row in interior]).astype(float)/interior.shape[1]
    result['mean_sequence_entropy_bits']=float(-(hist*np.log2(hist.clip(1e-30))).sum(1).mean())
    return result
