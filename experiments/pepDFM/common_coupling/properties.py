"""Memory-bounded evaluation of the five original MOG-DFM peptide objectives.

The two neural property checkpoints contain frozen ESM backbones. They are
shared only after tensor-for-tensor equality verification. Original head class
bodies are loaded unchanged; only their embedding provider is cached.
"""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
import pickle
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from native import source_classes, sha

PROPERTY_NAMES=['anti_hemolysis','nonfouling','solubility','log10_half_life','affinity']
# Exact target from the original upstream README's command-line example.
DEMO_TARGET='GSHMIEPNVISVRLFKRKVGGLGFLVKERVSKPPVIISDLIRGGAAEQSGLIQAGDIILAVNDRPLVDLSYDSALEVLRGIASETHVVLILRGPEGFTTHLETTFTGDGTPKTIRVTQPLGPPTKAV'
# ESM vocabulary IDs 4..23, as used by PepDFM.
AMINO_ACIDS='LAGVSERTIDPKQNFYMHWC'


def read_checkpoint(path):
    try:
        return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    except pickle.UnpicklingError:
        # Legacy training metadata contains numpy scalars and arrays. These constructors
        # are allowed explicitly; arbitrary pickle execution remains disabled.
        import numpy.core.multiarray
        allowed=[numpy.core.multiarray.scalar,numpy.core.multiarray._reconstruct,np.ndarray,np.dtype]
        allowed.extend(type(np.dtype(name)) for name in
                       ['bool','int8','int16','int32','int64','uint8','uint16','uint32','uint64','float16','float32','float64'])
        with torch.serialization.safe_globals(allowed):
            return torch.load(path,map_location='cpu',weights_only=True,mmap=True)


def verify_hidden_backbone(left,right):
    """Require exact token-embedding weights; unused pooler output is irrelevant.

    Both original property heads explicitly consume last_hidden_state. ESM's
    optional pooler computes a separate output that never feeds that tensor.
    """
    if left.keys()!=right.keys():
        raise ValueError('Property ESM backbone key sets differ')
    ignored=[]
    for key,value in left.items():
        if not torch.equal(value,right[key]):
            if key in ('pooler.dense.weight','pooler.dense.bias'):
                ignored.append(key)
            else:
                raise ValueError('Property ESM token-embedding weight differs: '+key)
    return sorted(ignored)


def preserve_legacy_position_table(backbone,state):
    """Retain the old, unused absolute table under ESM-2's rotary configuration."""
    key='embeddings.position_embeddings.weight'
    if key in state and not hasattr(backbone.embeddings,'position_embeddings'):
        if backbone.config.position_embedding_type!='rotary':
            raise ValueError('Unexpected positional-embedding architecture mismatch')
        backbone.embeddings.position_embeddings=nn.Embedding.from_pretrained(
            state[key],freeze=True,padding_idx=backbone.config.pad_token_id)
        return True
    return False


class CachedBackbone(nn.Module):
    def __init__(self,provider):
        super().__init__();self.provider=provider
    def forward(self,input_ids,attention_mask=None,**kwargs):
        return SimpleNamespace(last_hidden_state=self.provider(input_ids))


class PropertyScorers:
    def __init__(self,assets,device='cuda',microbatch=4,cache_size=10000):
        import xgboost as xgb
        from transformers import EsmConfig,EsmModel
        self.device=device;self.microbatch=microbatch;self.cache_size=cache_size;self.cache=OrderedDict()
        self.stats=dict(scored_sequences=0,unique_scored_sequences=0,esm_sequence_evaluations=0)
        self.assets=Path(assets);self.target=None;self.target_hidden=None;self.uncached=False
        directory=self.assets/'classifier_ckpt'
        required={'best_model_half_life.pth':'f80f1b20e90ba30503804c738aad4b3bb253424ff2e6e8a86c8e13a2fa1669f9',
                  'binding_affinity_unpooled.pt':'fc28ae9f09b981b07547a773ca2e07f241cb08b3b8aa901e66627ff153f3aa8b'}
        for name,digest in required.items():
            if sha(directory/name)!=digest:raise ValueError('Original property checkpoint hash mismatch: '+name)
        half=read_checkpoint(directory/'best_model_half_life.pth')
        affinity_blob=read_checkpoint(directory/'binding_affinity_unpooled.pt')
        affinity=affinity_blob['model_state_dict']
        left={k.removeprefix('esm_model.'):v for k,v in half.items() if k.startswith('esm_model.')}
        right={k.removeprefix('esm_model.'):v for k,v in affinity.items() if k.startswith('esm_model.')}
        self.unused_pooler_differences=verify_hidden_backbone(left,right)
        # Read the original ESM architecture configuration, cached during setup.
        config=EsmConfig.from_pretrained(str(self.assets/'esm_config'),local_files_only=True)
        self.backbone=EsmModel(config)
        self.legacy_position_table_preserved=preserve_legacy_position_table(self.backbone,left)
        self.backbone.load_state_dict(left,strict=True,assign=True)
        self.backbone=self.backbone.eval().requires_grad_(False).to(device)
        self.binding_hidden=None;self.binding_tokens=None
        cached=CachedBackbone(self._hidden)
        factory=SimpleNamespace(from_pretrained=lambda *a,**kw:cached)
        cfg=SimpleNamespace(from_pretrained=lambda *a,**kw:config)
        scope=source_classes(self.assets/'models/peptide_classifiers.py',
                             ['UnpooledBindingPredictor','PeptideCNN'],
                             dict(F=F,AutoModel=factory,AutoConfig=cfg,EsmModel=factory))
        self.half=scope['PeptideCNN'](1280,[640,320],160,.3)
        self.half.load_state_dict({k:v for k,v in half.items() if not k.startswith('esm_model.')},strict=True)
        self.half=self.half.eval().requires_grad_(False).to(device)
        self.affinity=scope['UnpooledBindingPredictor'](hidden_dim=384,kernel_sizes=[3,5,7],n_heads=8,n_layers=4,dropout=.14561457009902096,freeze_esm=True)
        self.affinity.load_state_dict({k:v for k,v in affinity.items() if not k.startswith('esm_model.')},strict=True)
        self.affinity=self.affinity.eval().requires_grad_(False).to(device)
        self.trees=[xgb.Booster(model_file=str(directory/f'best_model_{name}.json')) for name in ['hemolysis','nonfouling','solubility']]
        del half,affinity,affinity_blob,left,right
        self.parity=None

    @torch.inference_mode()
    def _encode(self,ids):
        self.stats['esm_sequence_evaluations']+=len(ids)
        return self.backbone(input_ids=ids).last_hidden_state

    def _hidden(self,ids):
        if self.uncached:return self._encode(ids)
        if self.target is not None and ids.shape[1]==self.target.shape[1] and torch.equal(ids,self.target.expand(len(ids),-1)):
            return self.target_hidden.expand(len(ids),-1,-1)
        if self.binding_tokens is not None and torch.equal(ids,self.binding_tokens):return self.binding_hidden
        raise RuntimeError('Property head requested an embedding outside the active batch')

    @torch.inference_mode()
    def set_target(self,sequence):
        sequence=sequence.replace(' ','').upper()
        if any(aa not in AMINO_ACIDS for aa in sequence):raise ValueError('Unsupported target amino acid')
        self.target=torch.tensor([[0]+[4+AMINO_ACIDS.index(a) for a in sequence]+[2]],device=self.device)
        self.target_hidden=self._encode(self.target)
        self.cache.clear()

    @torch.inference_mode()
    def _batch(self,ids):
        import xgboost as xgb
        self.binding_tokens=ids;self.binding_hidden=self._encode(ids)
        features=self.binding_hidden.mean(1).float().cpu().numpy()
        features=np.clip(np.nan_to_num(features,nan=0),np.finfo(np.float32).min,np.finfo(np.float32).max)
        matrix=xgb.DMatrix(features)
        tree=[np.asarray(model.predict(matrix)) for model in self.trees]
        half=self.half(ids).squeeze(-1).clamp(max=2)
        affinity=self.affinity(protein_input_ids=self.target.expand(len(ids),-1),binder_input_ids=ids).squeeze(-1)
        return torch.stack([torch.tensor(1-tree[0],device=self.device),torch.tensor(tree[1],device=self.device),
                            torch.tensor(tree[2],device=self.device),half,affinity],-1).double()

    @torch.inference_mode()
    def score(self,ids):
        self.stats['scored_sequences']+=len(ids)
        keys=[tuple(row) for row in ids.detach().cpu().tolist()]
        missing=list(dict.fromkeys(k for k in keys if k not in self.cache))
        self.stats['unique_scored_sequences']+=len(missing)
        fresh={}
        for start in range(0,len(missing),self.microbatch):
            subset=missing[start:start+self.microbatch]
            values=self._batch(torch.tensor(subset,dtype=torch.long,device=self.device)).cpu().numpy()
            for key,value in zip(subset,values):
                fresh[key]=value;self.cache[key]=value
        output=np.stack([fresh[k] if k in fresh else self.cache[k] for k in keys])
        while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return torch.tensor(output,device=ids.device,dtype=torch.float64)

    @torch.inference_mode()
    def check_cached_parity(self,ids):
        cached=self._batch(ids)
        self.uncached=True
        try:
            half=self.half(ids).squeeze(-1).clamp(max=2)
            affinity=self.affinity(protein_input_ids=self.target.expand(len(ids),-1),binder_input_ids=ids).squeeze(-1)
        finally:self.uncached=False
        expected=torch.stack([half,affinity],-1).double()
        torch.testing.assert_close(cached[:,-2:],expected,rtol=1e-4,atol=1e-4)
        self.parity=dict(token_embedding_backbones_tensor_identical=True,
                        ignored_unused_pooler_differences=self.unused_pooler_differences,
                        legacy_unused_position_table_preserved=self.legacy_position_table_preserved,
                        maximum_head_difference=float((cached[:,-2:]-expected).abs().max()),tolerance=1e-4)
        return self.parity
