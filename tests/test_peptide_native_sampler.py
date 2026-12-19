from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).parents[1]/'experiments/pepDFM/common_coupling'))
from native import sample, pattern_counts, load_model, DEFAULT_ASSETS


class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.calls=[]
    def forward(self,x,t):
        self.calls.append(len(x))
        p=torch.full((*x.shape,24),.8/23,device=x.device)
        p[:,1,4]=.2;p[:,3,5]=.2
        # Non-target sites have a normalized independent distribution too.
        p[:,[0,2,4,5],:]=1/24
        return p.log()


@pytest.mark.parametrize('value',['independent','joint','common'])
def test_native_final_draw_law_and_revisable_motif(value):
    model=Toy();spec=dict(length=4,positions=[1,3],targets=[4,5])
    x,diag=sample(model,spec,18000,1,gamma=25,value=value,seed=13)
    w=25*.2**2/(1+25*.2**2);u=w+(1-w)*.2
    assert np.mean(x[:,1]==4)==pytest.approx(u,abs=.015)
    assert np.mean(x[:,3]==5)==pytest.approx(u,abs=.015)
    expected={'independent':u*u,'joint':w+(1-w)*.2**2,'common':u}[value]
    assert np.mean((x[:,1]==4)&(x[:,3]==5))==pytest.approx(expected,abs=.015)
    assert diag['denoiser_sequence_evaluations']==18000


def test_native_budget_clamp_and_chunking():
    model=Toy();spec=dict(length=4,positions=[1,3],targets=[4,5])
    x,diag=sample(model,spec,5,4,method='clamp',batch_size=2,seed=1)
    assert model.calls==[2]*8+[1]*4
    assert (x[:,[1,3]]==[4,5]).all()
    assert diag['denoiser_sequence_evaluations']==20


def test_vectorized_peptide_pattern_counts_match_enumeration():
    rows=[[0,4,5,6,7,2],[0,7,4,4,5,6,2]]
    for k in (1,2,3):
        for where in ('all','outside','spanning'):
            expected=np.zeros(24**k)
            for row in rows:
                for start in range(1,len(row)-k):
                    overlap=3 in range(start,start+k)
                    if where=='outside' and overlap or where=='spanning' and not overlap:continue
                    idx=0
                    for token in row[start:start+k]:idx=24*idx+token
                    expected[idx]+=1
            np.testing.assert_array_equal(pattern_counts(rows,k,[3],where),expected)


@pytest.mark.skipif(not (DEFAULT_ASSETS/'models/peptide_models.py').exists(),reason='Official model not downloaded')
def test_frozen_peptide_checkpoint_native_modes():
    model=load_model();spec=dict(length=8,positions=[2,3],targets=[4,5])
    for value in ('independent','joint','common'):
        x,diag=sample(model,spec,3,4,gamma=100,value=value,seed=2)
        assert x.shape==(3,10)
        assert ((x>=0)&(x<24)).all()
        assert diag['denoiser_batch_calls']==4


def test_native_unguided_supports_no_target_positions():
    model=Toy()
    x,diag=sample(model,dict(length=4,positions=[],targets=[]),7,4,method='unguided',seed=3)
    assert x.shape==(7,6)
    assert ((x>=0)&(x<24)).all()
    assert diag['denoiser_sequence_evaluations']==28
