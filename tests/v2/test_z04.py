from itertools import product
import numpy as np
import pytest
from delivery.v2.common import CFG,read
from delivery.v2.planner import law,fit,checked,summaries
from delivery.v2.dev_eval import true_table,play
from delivery.v2.dev_policy import execute,Rule
from delivery.v2.dynamic import uniforms,synthesize,observe,fingerprint
from delivery.v2.truth import Truth
from delivery.v2.z04 import pool

CFG0=read(CFG)
M=dict(CFG0['model'],J=2,T=3,K=3,rho=[.2,.9])


def sample():
    draws,_=uniforms(M,CFG0['random'],0,0,'train',24)
    return list(synthesize(M,draws))


def test_disclosure_fit():
    traces=sample()
    a,b=[fit(traces,r,2,2) for r in 'FD']
    assert np.array_equal(a['line'],b['line'])
    assert not np.array_equal(a['plan'],b['plan'])
    assert np.array_equal(a['load'],b['load'])
    # reconstruct a line conditional directly from t-1 publications and t classes
    counts=np.ones(4)
    for tr in traces:
        for x,y in zip(tr.events,tr.events[1:]):
            if x.published[0]==0 and y.load==1:
                counts['ABCD'.index(y.requests[0].kind)]+=1
    assert np.allclose(a['line'][0,1,0],counts/counts.sum())


@pytest.mark.parametrize('regime',list('FD'))
def test_against_rational_z03(regime):
    ref=Truth(M,regime,ordered=True)
    curves=true_table(M,regime)
    for t,l,s in product(range(1,4),range(2),curves):
        assert np.max(abs(curves[s][3-t,l]-np.array(ref.future(t,l,s),float)))<1e-10


@pytest.mark.parametrize('regime',list('FD'))
@pytest.mark.parametrize('base',[True,False])
def test_ordered(base,regime):
    traces=sample()
    model=fit(traces,regime,2,2)
    stats=summaries(traces,10,CFG0['intervals'])
    iv=np.array([[stats[l,k]['interval'] for k in 'ABCD'] for l in (0,1)])
    t,cx,log=checked(model,iv,regime,3,2,3,base,1e-9)
    assert log['max_error']<1e-10 and not t[0].any()
    assert len(cx)==(1 if base else 4)


def test_policy_and_timeout(tmp_path):
    tr=sample()
    stats=summaries(tr,10,CFG0['intervals'])
    rule=Rule('STATIC','exact_group',stats,None,[],3,2)
    test=tr[17:]
    ids=list(map(fingerprint,test))
    for mode in ['limited','unlimited']:
        waits,result,cov=play(rule,M,'D',mode,tr,test,ids,tmp_path/mode,None,0)
        assert result['invalid']==0 and not cov
        if mode=='limited':
            assert result['timeouts']==len(test)*3 and result['calls']==0
        else:
            assert result['timeouts']==0 and result['calls']>0
    assert execute((2,),True,50,50)==((2,),0)
    assert execute((2,),True,50.001,50)==((),1)


def test_forbidden_root(tmp_path):
    with pytest.raises(ValueError,match='dev only'):
        pool(CFG0,M,8101,tmp_path)
