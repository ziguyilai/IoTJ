import math
import torch as th
import pytest
from delivery.value import project,targets,Value,calibrate,checks
from delivery.ppo import Actor,gae
from delivery.planning import table
from delivery.io import read,PROTO

def test_s3_fixtures():
    assert len(checks())==3
    assert all(r['passed'] for r in checks())

def test_permutation():
    th.manual_seed(68)
    x=th.randn(3,4,10)
    c=th.randn(3,5)
    v=Value(6,10)
    y=v(x,c)
    assert y.shape==(3,2,6)
    assert th.allclose(y,v(x.flip(1),c),atol=1e-5)
    assert (y[:,0]<=y[:,1]).all() and (y[:,:,1:]<=y[:,:,:-1]).all()
    z=targets(th.tensor([[[2.,7.,8.],[3.,7.,9.]]]),th.tensor([[[8.,5.,4.],[8.,5.,4.]]]),1)
    assert z.tolist()==[[[8,8,5],[9,8,5]]]

def test_joint():
    model=Actor(8,2)
    for p in model.parameters():
        p.data.zero_()
    x=th.zeros(5,4,8)
    c=th.zeros(5,5)
    b=th.tensor([2,2,2,1,0])
    seq=th.tensor([[0,-1],[2,0],[1,4],[2,-1],[-1,-1]])
    acts,logp,entropy,val=model(x,c,b,6,actions=seq)
    assert th.allclose(logp.exp(),th.tensor([1/5,1/20,1/20,1/5,1.]))
    assert th.allclose(entropy,-logp)
    assert model(x,c,b,6)[0].tolist()==[[0,-1]]*4+[[-1,-1]]
    seq[2,1]=1
    with pytest.raises(ValueError):
        model(x,c,b,6,actions=seq)

def test_gae_terminal():
    r=th.tensor([[1.,2.],[5.,0.]])
    v=th.zeros_like(r)
    assert th.allclose(gae(r,v,.95),th.tensor([[2.9,2.],[5.,0.]]))

def test_calibration_nonmissing():
    assert calibrate(10,40,.025,[(10000,1.)])==pytest.approx(1+10*math.sqrt(math.log(3200)/20000))

def test_plans_and_info():
    from delivery.simulator import make_trace,observe,Action
    from delivery.pilot import Policy,enforce
    from delivery.planning import training_stats,features,fit_model
    from dataclasses import replace
    p=read(PROTO)
    traces=[tuple(make_trace(p,'pilot',1103,'train',i)) for i in range(1,6)]
    stats=training_stats(traces,10,p['bounds'])
    kernel=fit_model(traces)
    curves=table(*kernel,{k:d['interval'] for k,d in stats.items()},2,4,6,8)
    assert curves.shape==(8,2,2,6)
    assert (curves[0]==0).all() and (curves[1,:,:,2:]==0).all()
    assert (curves[:,:,1]>=curves[:,:,0]).all()
    s=traces[0][0]
    view=observe(s,8,2,6,6)
    mutated=replace(s,items=tuple(replace(i,D=8,B=9,cross=True) for i in s.items))
    assert observe(mutated,8,2,6,6)==view
    assert len(features(view,stats,10,False)[0][0])==8
    assert features(view,stats,10,True)==features(replace(view,b=1),stats,10,True)
    actor=Policy('PPO',10,stats,Actor(8,2))
    assert all('interval' not in val for val in actor.stats.values())
    assert Policy('ROLL',10,stats,curves=curves[:1])(view)[0]==Policy('STATIC',10,stats)(view)[0]
    assert enforce(Action(1,(2,)),51,50)[0].ids==()
    assert enforce(Action(1,(2,)),50,50)[0].ids==(2,)
