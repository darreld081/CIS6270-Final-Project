"""Full-size, resumable common-coupling evaluation on the official peptide splits."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from native import ROOT, DEFAULT_ASSETS, CHECKPOINT, sha, save, load_model, read_splits, choose_targets, sample, evaluate
sys.path.insert(0,str(ROOT/'src'))
from dfm.policies import ExpressionPolicy, constant_candidates, hand_written_candidates, simple_searched_candidates


def summarize(records):
    keys=[k for k,v in records[0].items() if isinstance(v,(int,float)) and not isinstance(v,bool)]
    return {k:dict(mean=float(np.mean([r[k] for r in records])),std=float(np.std([r[k] for r in records],ddof=1)) if len(records)>1 else 0.) for k in keys}


def cells(gamma):
    out=[dict(name=name,method=name) for name in ('unguided','overwrite','clamp')]
    out.extend(dict(name=f'{timing}_{value}',method='guided',value=value,timing=timing,gamma=gamma)
               for timing in ('independent','shared','stratified') for value in ('independent','joint','common'))
    return out


class Benchmark:
    def __init__(self,args):
        self.args=args;self.out=args.out;self.started=time.time();self.done=0;self.groups={}
        self.model=load_model(args.assets,args.device)
        self.splits,self.audit=read_splits(args.assets)
        self.spec=choose_targets(self.splits['train'])
        config=dict(protocol='native_peptide_common_v1',checkpoint_sha256=sha(args.assets/CHECKPOINT),
                    model_source_sha256=sha(args.assets/'models/peptide_models.py'),
                    source_hashes={p.name:sha(p) for p in Path(__file__).parent.glob('*.py') if p.name in ('native.py','kernel.py','run_native_benchmark.py')},
                    split_audit=self.audit,canonical=self.spec,val_samples=args.val_samples,test_samples=args.test_samples,
                    val_seeds=[0,1,2],test_seeds=[1501,1502,1503],budgets=[16,32,100],
                    gamma_grid=[0,10,100,1000,10000,100000,1000000,10000000],
                    policy_budget=8,device=args.device,batch_size=args.batch_size,
                    precision='float32; float64 coupling',TF32=False,torch=torch.__version__,
                    quality_selection=dict(outside_2mer_js_increase=.01,diversity_drop=.02),
                    source_distribution='uniform amino-acid IDs 4..23, initial BOS/EOS; all 24 predicted labels retained',
                    boundary_handling='native solver updates all sites, including boundary tokens; invalid output explicitly reported')
        path=self.out/'manifest.json'
        if path.exists() and json.loads(path.read_text())!=config:
            raise ValueError('Existing run differs in code/data/configuration; use a new output directory')
        save(path,config);self.config=config

    def run(self,spec,k,cell,split='val'):
        n=self.args.val_samples if split=='val' else self.args.test_samples
        seeds=[0,1,2] if split=='val' else [1501,1502,1503]
        records=[]
        for seed in seeds:
            task=dict(spec=spec,steps=k,cell=cell,split=split,samples=n,seed=seed)
            import hashlib
            ident=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()[:24]
            path=self.out/'tasks'/f'{ident}.json';seqpath=self.out/'sequences'/f'{ident}.npy'
            if path.exists():
                cached=json.loads(path.read_text())
                if cached['task']!=task:raise ValueError('Cache collision')
                records.append(cached['metrics']);continue
            print('START',split,spec['name'],'K',k,'seed',seed,cell['name'],flush=True)
            if cell['method']=='overwrite':
                basecell=dict(name='unguided',method='unguided')
                self.run(spec,k,basecell,split)
                basetask=dict(task,cell=basecell)
                baseid=hashlib.sha256(json.dumps(basetask,sort_keys=True).encode()).hexdigest()[:24]
                sequences=np.load(self.out/'sequences'/f'{baseid}.npy').copy()
                sequences[:,spec['positions']]=spec['targets']
                diag=json.loads((self.out/'tasks'/f'{baseid}.json').read_text())['metrics']['diagnostics']
                diag=dict(diag,reused_unguided=True)
            else:
                kwargs={key:cell[key] for key in ('method','gamma','value','timing') if key in cell}
                if 'rho_expr' in cell:
                    kwargs['rho_policy']=ExpressionPolicy(cell['rho_expr'],name=cell['name'])
                sequences,diag=sample(self.model,spec,n,k,seed=seed,batch_size=self.args.batch_size,device=self.args.device,**kwargs)
            metrics=evaluate(sequences,self.splits[split],self.splits['train'],spec,seed)
            metrics.update(seed=seed,ms_per_seq=diag['ms_per_seq'],diagnostics=diag)
            seqpath.parent.mkdir(parents=True,exist_ok=True);np.save(seqpath,sequences)
            save(path,dict(task=task,metrics=metrics));records.append(metrics);self.done+=1
            save(self.out/'progress.json',dict(status='running',new_tasks=self.done,last_task=task,elapsed_seconds=time.time()-self.started))
            print('DONE hit',round(metrics['hit_rate'],4),'valid',round(metrics['valid_fraction'],4),flush=True)
        return dict(cell=cell,summary=summarize(records),per_run=records)

    def group(self,name,k,allcells,split='val',spec=None):
        spec=spec or self.spec;results={}
        for cell in allcells:
            results[cell['name']]=self.run(spec,k,cell,split)
            save(self.out/f'{name}.json',dict(spec=spec,split=split,steps=k,results=results))
        self.groups[name]=results
        self.report()
        return results

    def report(self):
        text=['# Native PepDFM common-coupling benchmark','',
              'Partial until progress.json reports complete. No paired-outcome significance is inferred from common seed labels.',
              'All reference records come from the checksum-verified official splits. Peptide γ is selected on validation, not inherited from DNA.', '']
        for name,data in self.groups.items():
            text += [f'## {name}','','| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |',
                     '|---|---:|---:|---:|---:|---:|---:|']
            for key,r in data.items():
                s=r['summary'];text.append(f'| {key} | {100*s["hit_rate"]["mean"]:.2f} | {100*s["valid_fraction"]["mean"]:.2f} | {s["diversity"]["mean"]:.4f} | {s["outside_2mer_js"]["mean"]:.5f} | {s["spanning_2mer_js"]["mean"]:.5f} | {s["ms_per_seq"]["mean"]:.2f} |')
            text.append('')
        (self.out/'summary.md').write_text('\n'.join(text)+'\n')

    def execute(self):
        gammas={};frozen={};winners=[]
        for k in (16,32,100):
            base=self.group(f'validation_unguided_K{k}',k,[dict(name='unguided',method='unguided')])['unguided']['summary']
            sweep=[dict(name=f'{value}_gamma_{g}',method='guided',timing='independent',value=value,gamma=g)
                   for value in ('independent','joint','common') for g in self.config['gamma_grid']]
            data=self.group(f'validation_gamma_K{k}',k,sweep)
            candidates=[(name,r) for name,r in data.items() if r['cell']['value']=='joint']
            feasible=[(name,r) for name,r in candidates if r['summary']['outside_2mer_js']['mean']<=base['outside_2mer_js']['mean']+.01
                      and r['summary']['diversity']['mean']>=base['diversity']['mean']-.02]
            name,best=max(feasible or candidates,key=lambda item:(item[1]['summary']['hit_rate']['mean'],-item[1]['summary']['spanning_2mer_js']['mean']))
            gammas[str(k)]=dict(gamma=best['cell']['gamma'],any_feasible=bool(feasible),selection=name)
            self.group(f'validation_ablation_K{k}',k,cells(best['cell']['gamma']))
        g=gammas['32']['gamma']
        for value in ('joint','common'):
            for family,options in [('constant',constant_candidates(8)),('hand_written',hand_written_candidates(8)),('searched',simple_searched_candidates(8,seed=0))]:
                candidates=[dict(name=f'{value}_{family}_{c.name}',method='guided',value=value,timing='shared',gamma=g,rho_expr=c.expr) for c in options]
                data=self.group(f'validation_policy_{value}_{family}',32,candidates)
                # Match the validation quality criterion used for gamma selection.
                base=self.groups['validation_unguided_K32']['unguided']['summary']
                ok=[r for r in data.values() if r['summary']['outside_2mer_js']['mean']<=base['outside_2mer_js']['mean']+.01
                    and r['summary']['diversity']['mean']>=base['diversity']['mean']-.02]
                winner=max(ok or list(data.values()),key=lambda r:(r['summary']['hit_rate']['mean'],-r['summary']['spanning_2mer_js']['mean']))
                frozen[f'{value}_{family}']=dict(cell=winner['cell'],summary=winner['summary'],any_feasible=bool(ok))
                winners.append(winner['cell'])
        lock=dict(gamma_selection=gammas,policies=frozen,canonical=self.spec,
                  transfer='adjacent/separated pairs, two shifted motifs, lengths 10 and 30',test_seeds=[1501,1502,1503])
        path=self.out/'holdout_lock.json'
        if path.exists() and json.loads(path.read_text())!=lock:raise ValueError('Holdout lock changed')
        save(path,lock)
        for k in (16,32,100):
            gs=gammas[str(k)]['gamma']
            adapted=[dict(w,gamma=gs) for w in winners]
            self.group(f'test_canonical_K{k}',k,cells(gs)+adapted,split='test')
        specs=[]
        targets=self.spec['targets']
        for name,length,pos,tgt in [('adjacent_pair',20,[8,9],targets[:2]),('separated_pair',20,[5,15],targets[:2]),
            ('shift_left',20,[2,3,9,10],targets),('shift_right',20,[10,11,17,18],targets),
            ('length10',10,[2,3,7,8],targets),('length30',30,[10,11,23,24],targets)]:
            specs.append(dict(name=name,length=length,positions=pos,targets=tgt))
        for spec in specs:
            self.group('test_transfer_'+spec['name'],32,cells(g)+winners,split='test',spec=spec)
        save(self.out/'progress.json',dict(status='complete',tasks=len(list((self.out/'tasks').glob('*.json'))),elapsed_seconds=time.time()-self.started))
        self.report()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=DEFAULT_ASSETS)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/peptide_common_native')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--val-samples',type=int,default=512)
    parser.add_argument('--test-samples',type=int,default=1024)
    parser.add_argument('--batch-size',type=int,default=64)
    args=parser.parse_args();args.out=args.out.resolve();args.assets=args.assets.resolve()
    if min(args.val_samples,args.test_samples,args.batch_size)<1:parser.error('Counts must be positive')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    Benchmark(args).execute()


if __name__=='__main__':main()
