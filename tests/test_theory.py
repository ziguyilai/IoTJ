import pytest
from delivery.bounds import identify,estimate
from delivery.regret import fixed,score,decide,prices,merge
from delivery.oracle import exhaustive
from delivery.theory import cases,example,error

@pytest.mark.parametrize('case',[x for x in cases() if x['id'] not in ('F17','F18')],ids=lambda c:c['id'])
def test_examples(case):
    assert error(case['expect'],example(case))<1e-9

def test_empty():
    assert fixed([],[])==((),0)
    assert decide([(1,2)],[],[])['S']==()
    assert prices((5,4,3),3,2)==(3,4)
    assert merge([1,1],[1,0,0],2)==(1,1,1)

def test_count():
    v=[(2,2)]*2
    d=decide(v,(0,0),(5,5))
    assert d['R']==4 and min(exhaustive(v,[(0,0),(5,5)]).values())==3

def test_bounds():
    assert identify([0,0],[3,5],1,10)==(3,3,3)
    assert identify([0],[3],10,10)==(0,0,0)
    assert estimate([],[],[],1,10)['interval']==(0,9)
    assert estimate([1]*10000,[1]*10000,[10]*10000,1,10)['conflict']
    with pytest.raises(ValueError):
        identify([-1],[2],1,10)

def test_ties():
    assert fixed([(0,0)],(0,),True)[0]==(0,)
    assert fixed([(0,0)],(0,),False)[0]==()
    assert score([(1,1)]*3,(0,), (2,))[1]==(2,)
    with pytest.raises(ValueError):
        fixed([(1,1)]*2,(2,1))

def test_class():
    v=[(2.5,2.5),(0,2),(0,2),(.5,.5)]
    assert fixed(v,(),exact=2)[0]==(0,3)
    assert exhaustive(v,[()],exact=2,labels='CAAB')[(0,1)]==.5

@pytest.mark.parametrize('T,K,n,c',[(1,0,0,0),(3,3,2,2),(2,1,2,1),(2,2,1,0)])
def test_bellman_boundaries(T,K,n,c):
    from delivery.dpcheck import verify
    from delivery.io import read,PROTO
    rows,initial,data=verify(read(PROTO)['model'],dict(T=T,K=K,n=n,c=c))
    assert len(rows)==3*data['states']
    assert len(initial)==3*data['initial']
    assert data['eq9_error']<1e-9
    assert data['eq17_violation']<1e-9

def test_original_order_in_ties():
    from delivery.dpcheck import verify
    from delivery.io import read,PROTO
    p=read(PROTO)
    rows,initial,data=verify(p['model'],p['profiles']['tiny'])
    end={r['order']:r for r in rows if r['method']=='ROBUST' and r['t']==2 and r['b']==1 and not r['load']}
    assert end['AB']['S']==end['BA']['S']==(0,)
    assert end['AB']['immediate']==1.5 and end['BA']['immediate']==.5
    assert end['BA']['gap']==1 and end['AB']['gap']==0
    assert abs(end['BA']['occupancy']-end['AB']['occupancy'])<1e-12
    assert len(end)==16 and data['policies']['ROBUST']['loss']>0
