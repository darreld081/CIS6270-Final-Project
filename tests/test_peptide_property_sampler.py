from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).parents[1]/'experiments/pepDFM/common_coupling'))
from native import DEFAULT_ASSETS
from run_property_benchmark import load_guidance,generate,plans


class ToyModel(nn.Module):
    def forward(self,x,t):
        return torch.zeros((*x.shape,24))


class ToyScorers:
    device='cpu'
    def __init__(self):
        self.stats=dict(scored_sequences=0,unique_scored_sequences=0,esm_sequence_evaluations=0)
    def score(self,x):
        self.stats['scored_sequences']+=len(x)
        a=x.double().mean(1)/24
        return torch.stack([a,a*a,a.sin(),a.cos(),a],-1)


@pytest.mark.skipif(not (DEFAULT_ASSETS/'flow_matching/utils/multi_guidance.py').exists(),reason='Official guidance source missing')
def test_property_single_site_common_and_independent_are_identical():
    guidance=load_guidance(DEFAULT_ASSETS)
    kwargs=dict(model=ToyModel(),guidance=guidance,length=6,n=8,k=5,block=1,objectives=[0,1],seed=21,batch_size=4)
    a,stats=generate(scorers=ToyScorers(),coupling='independent',**kwargs)
    b,_=generate(scorers=ToyScorers(),coupling='common',**kwargs)
    np.testing.assert_array_equal(a,b)
    assert stats['denoiser_sequence_evaluations']==40
    assert stats['position_evaluations']==32
    assert stats['logical_property_sequence_evaluations']==32*24*2


@pytest.mark.skipif(not (DEFAULT_ASSETS/'flow_matching/utils/multi_guidance.py').exists(),reason='Official guidance source missing')
def test_property_block_updates_keep_boundaries_and_account_for_scorers():
    out,stats=generate(ToyModel(),ToyScorers(),load_guidance(DEFAULT_ASSETS),6,7,4,2,'common',[0,1],3,4)
    assert out.shape==(7,8)
    assert (out[:,0]==0).all() and (out[:,-1]==2).all()
    assert stats['denoiser_sequence_evaluations']==7*4
    assert stats['position_evaluations']==7*3*2
    assert stats['logical_property_sequence_evaluations']==7*3*2*24*2


def test_legacy_property_checkpoint_numpy_metadata_loads_safely(tmp_path):
    from properties import read_checkpoint
    path=tmp_path/'legacy.pt'
    expected=dict(model_state_dict={'weight':torch.arange(4.)},
                  losses=np.array([.3,.2],dtype=np.float64),epoch=np.int64(4),validation=np.float32(.2))
    torch.save(expected,path)
    actual=read_checkpoint(path)
    torch.testing.assert_close(actual['model_state_dict']['weight'],expected['model_state_dict']['weight'])
    np.testing.assert_array_equal(actual['losses'],expected['losses'])
    assert actual['epoch']==expected['epoch']


def test_backbone_verification_allows_only_unused_pooler_differences():
    from properties import verify_hidden_backbone
    a={'encoder.weight':torch.ones(2),'pooler.dense.weight':torch.zeros(2)}
    b={'encoder.weight':torch.ones(2),'pooler.dense.weight':torch.ones(2)}
    assert verify_hidden_backbone(a,b)==['pooler.dense.weight']
    b['encoder.weight'][0]=2
    with pytest.raises(ValueError,match='token-embedding weight differs'):
        verify_hidden_backbone(a,b)


def test_legacy_position_table_is_preserved_only_for_rotary_models():
    from properties import preserve_legacy_position_table
    from types import SimpleNamespace
    backbone=SimpleNamespace(embeddings=nn.Module(),config=SimpleNamespace(position_embedding_type='rotary',pad_token_id=1))
    weight=torch.randn(12,8)
    assert preserve_legacy_position_table(backbone,{'embeddings.position_embeddings.weight':weight})
    torch.testing.assert_close(backbone.embeddings.position_embeddings.weight,weight)
    assert not preserve_legacy_position_table(backbone,{'embeddings.position_embeddings.weight':weight})
    backbone=SimpleNamespace(embeddings=nn.Module(),config=SimpleNamespace(position_embedding_type='absolute',pad_token_id=1))
    with pytest.raises(ValueError,match='architecture mismatch'):
        preserve_legacy_position_table(backbone,{'embeddings.position_embeddings.weight':weight})
