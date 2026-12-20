from dataclasses import fields,replace
import pytest
from delivery.io import read,PROTO
from delivery.simulator import Request,Slot,Action,step,observe,wait,make_trace
from delivery.baselines import fit,now
from delivery.acceptance import fixtures,execute

@pytest.mark.parametrize('case',fixtures(),ids=lambda c:c['id'])
def test_fixtures(case):
    assert execute(case)==case['expect']

item=Request(1,'A',1,1,5)
s=Slot(1,'calm',(item,))

@pytest.mark.parametrize('a',[Action(1,(1,1)),Action(0,(1,)),Action(1,(3,)),
                              Action(1,(1,),version=2),Action(1,(1,),point=2)])
def test_rejection(a):
    with pytest.raises(ValueError):
        step(s,3,3,a,10)
    assert step(s,3,3,Action(1,()),10).balance==3

def test_boundary():
    for args in [(-1,1,1),(1,-1,1),(1,1,-1)]:
        with pytest.raises(ValueError):
            wait(*args,10)
    assert step(s,1,0,Action(1,()),10).balance==1
    with pytest.raises(ValueError):
        step(s,1,0,Action(1,(1,)),10)
    for d in range(13):
        for b in range(13):
            for a in range(13):
                w0,w1,delta=wait(d,b,a,10)
                assert delta==max(0,min(10,b)-max(min(d,10),min(a,10)))
                assert 0<=delta<=w0<=10 and w0-w1==delta

def test_visibility():
    v=observe(s,2,1,1,1)
    assert {k.name for k in fields(v)}=={'t','T','load','c','b','K','items'}
    assert {k.name for k in fields(v.items[0])}=={'id','cls','a'}
    other=replace(s,items=(replace(item,D=7,B=0),))
    assert observe(other,2,1,1,1)==v
    assert not hasattr(v,'__dict__')

def test_now_uses_positive_part_before_averaging():
    slots=[replace(s,items=(replace(item,a=2,B=b),)) for b in (0,4)]
    table=fit([slots],10)
    assert table[('calm','A',2)]==1
    assert now(observe(slots[0],2,1,1,1),table)==(1,)
    assert now(observe(slots[0],2,1,0,1),table)==()

def test_streams():
    p=read(PROTO)
    def gen(split):
        return tuple(make_trace(p,'tiny',1103,split,1))
    assert gen('test')==gen('test')
    assert len({gen(k) for k in p['rng']['split']})==4
    p['profiles']['tiny']['n']=0
    assert all(not s.items for s in gen('test'))

def test_bad_shift():
    with pytest.raises(ValueError):
        step(s,1,1,Action(1,(1,),shift=2),10)

def test_tie_and_fallback():
    table=fit([[s]],10)
    slot=replace(s,items=(replace(item,id=2),replace(item,cls='B')))
    assert now(observe(slot,2,1,1,1),table)==(1,)
