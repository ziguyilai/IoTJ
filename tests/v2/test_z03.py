from fractions import Fraction as Q
from itertools import product
from dataclasses import fields
import numpy as np
import pytest

from delivery.v2.common import read,CFG
from delivery.v2.dynamic import (dist, uniforms, synthesize, observe, settle, View,
                                 fingerprint, Event, Trace, Request)
from delivery.v2.truth import Truth, prices, expected_gain, plans
from delivery.v2.z03 import panel, instance
from delivery.v2.z03_controls import view_probe, cross_tables, bridge

CFG0=read(CFG)
A11=next(x for x in read('fixtures/v2/acceptance_v2.json')['cases'] if x['id']=='A11')
M=instance(CFG0,A11['input'],.75,.5)


@pytest.mark.parametrize('i,q',enumerate(A11['input']['q']))
def test_joint_law(i,q):
    r,events,p=panel(dict(M,q=q))
    e=A11['expect']
    assert [float(x) for x in p]==e['price_calm']+e['price_busy']
    assert r['G']==e['G_in_q_order'][i]
    assert len(events)==32 and sum(Q(x['mass']) for x in events)==1
    assert r['reference_D']==r['J_D_exact'] and r['reference_F']==r['J_F_exact']


def test_support_and_beta_zero():
    for l,s in product(range(2),repeat=2):
        p=dist(dict(M,beta=1),l,s)
        assert p[:2]==(0,0) and p[2]==Q(2+2*s,5) and sum(p)==1
        assert dist(dict(M,beta=0),l,s)==dist(dict(M,beta=0),l,1-s)
    assert panel(dict(M,beta=0))[0]['G']==0


def test_budget_edges_and_order():
    assert prices((5,4,4,1),3,3)==(4,4,5)
    assert prices((3,2,1),0,0)==()
    with pytest.raises(ValueError):
        prices((2,),0,1)
    law=Truth(dict(M,T=2,c=2,J=2,K=4,rho=[0,0]),'F')
    assert law.future(2,0,(0,0))==(0,)*4
    assert law.future(1,0,(0,0))[2:]==(0,0)
    for b in (0,1,2,4):
        assert law.choose(View(2,0,b,2,(0,0),((2,'D',2),(1,'D',2))))==(1,2)[:b]


def test_chain_and_joint_d_lag():
    # D's new signal both creates the successor request and indexes the
    # successor continuation value. Independence here would give a different result.
    model=dict(M,T=3,rho=[.4])
    law=Truth(model,'D')
    expected=Q(0)
    wrong=Q(0)
    for n,signal,new,w in law.transition(0,(0,)):
        assert signal==new
        for k,p in zip('ABCD',dist(model,n,new[0])):
            immediate=expected_gain(model,n,k)
            expected+=w*p*max(immediate,law.future(2,n,new)[0])
            for other,prob in plans(model,(0,)):
                wrong+=w*p*prob*max(immediate,law.future(2,n,other)[0])
    assert expected==law.future(1,0,(0,))[0] and expected!=wrong
    assert all(lag==(0,) for _,lag,_,_ in Truth(model,'F').transition(0,(0,)))


def test_two_line_transition_and_convolution():
    model=dict(M,J=2,m=1,rho=[.8,.2])
    assert sum(sum(v)*p for v,p in plans(model,(1,0)))==Q(13,10)
    assert sum(sum(v)*p for v,p in plans(model,(0,1)))==Q(7,10)
    assert len(cross_tables(model))==144


def test_generator_8192():
    w,rows=bridge(M)
    assert len(rows)==32 and w['D']-w['F']==Q(1931,128000)


def test_only_visible():
    assert [f.name for f in fields(View)]==['t','load','b','plan_version','plan','items']
    probes,_=view_probe(M,CFG0['random'])
    assert len(probes)==12
    assert probes[0]['action']!=probes[6]['action']
    assert probes[6]['view_hash']==probes[8]['view_hash']
    assert probes[6]['trace_hash']!=probes[8]['trace_hash']


def test_uniform_coupling():
    model=dict(M,J=2,rho=[1,0],m=2)
    u,meta=uniforms(model,CFG0['random'],0,0,'train',2)
    again,other=uniforms(dict(model,q=.25,beta=1,K=0),CFG0['random'],0,0,'train',2)
    assert meta==other and len({tuple(s['key']) for s in meta.values()})==7
    assert meta['rank']['key']==[202612202,0,0,2,2,11,3,0,0,0,0]
    for k,x in u.items():
        assert np.array_equal(x,again[k]) and x.dtype==np.float64
    assert np.array_equal(u['plan_redraw'],np.random.default_rng(meta['plan_redraw']['key']).random((2,2,2)))
    a,b=list(synthesize(model,u))
    assert a.events[0].retained==(True,False)
    assert a.initial[0]==a.events[-1].published[0]
    assert fingerprint(a)!=fingerprint(b)


def test_boundaries():
    u,_=uniforms(M,CFG0['random'],0,0,'train',1)
    for x in u.values():
        x.fill(0)
    u['classes'][0,0,0]=.175
    u['rank'][0,0,0]=.5
    u['cross'][0,0,0]=.25
    u['load'][0,1]=.85
    tr=next(synthesize(M,u))
    assert tr.events[0].requests==(Request(1,'B',1,5,5),)
    assert tr.events[1].load==1
    assert tr.initial==tr.events[0].published and tr.events[0].retained==(False,)
    assert all(r.kind in 'CD' for e in next(synthesize(dict(M,beta=1),u)).events for r in e.requests)


def test_settlement_is_not_feedback():
    e=Event(1,0,(Request(1,'C',2,0,11),),(1,),(False,))
    assert settle(M,e,1,())==(1,10)
    assert settle(M,e,1,(1,))==(0,2)
    for ids in ((2,),(1,1)):
        with pytest.raises(ValueError):
            settle(M,e,1,ids)
    with pytest.raises(ValueError):
        settle(M,e,0,(1,))
    with pytest.raises(ValueError):
        observe(Trace((0,),(e,)),1,1,'other')
