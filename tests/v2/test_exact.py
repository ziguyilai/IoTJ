from itertools import product
from argparse import Namespace
import pytest
from delivery.v2.brute import enumerate_scores
from delivery.v2.exact import Exact, partitions, shared_q, select
from delivery.v2.common import start
from delivery.v2.replay import keyed, compare_files


def test_a01():
    args=([1,2],['a','a'],[(1,1)]*2,2,2,[0,0],[2.4,2.4],False)
    assert select('legacy_three_item',*args)==()
    s=Exact(*args)
    assert s.choice==(1,) and s.minimum==1.4
    assert s.gap==pytest.approx(0.6)
    assert s.optimal()==[(1,),(2,)]


def test_item_not_group():
    inputs=([1,2],['x','x'],[(1,3)]*2,1,1,[0],[0],True)
    g=Exact(*inputs)
    assert g.action([1])[0]==(0,0)
    assert Exact([1,2],[0,1],*inputs[2:]).action([1])[0]==(2,2)


def test_nonconsecutive_ties():
    args=([9,3,7],['x','z','z'],[(0,0)]*3,2,2,[0,0],[0,0])
    assert Exact(*args,True).choice==(3,7)
    assert Exact(*args,False).choice==()
    assert Exact(*args,True).action([3,7])[1]==((),0)


@pytest.mark.parametrize('key,value', [
    (0,[1,1]),(0,[0,2]),(2,[(2,1),(0,0)]),(2,[(0,1),(1,1)]),
    (3,-1),(4,-1),(5,[1,0]),(6,[0,0]),(6,[1,float('inf')]),(5,[1])])
def test_invalid(key,value):
    args=[[1,2],[0,0],[(1,1)]*2,2,2,[0,1],[1,2],False]
    args[key]=value
    with pytest.raises(ValueError):
        Exact(*args)


def test_partitions():
    assert len(list(partitions([0]*4)))==15
    assert len(list(partitions([0,1,0,1])))==4
    assert list(partitions([]))==[()]


def test_count_solver_against_vertices():
    for labels in partitions([1]*4):
        for terminal in (False,True):
            args=([1,2,3,4],labels,[(0,2)]*4,3,3,[0,0,1],[1,2,3],terminal)
            sol=Exact(*args)
            ends,witness,star,opt,pick=enumerate_scores(*args)
            assert (sol.minimum,sol.optimal(),sol.choice)==(star,opt,pick)
            for s in ends:
                assert sol.action(s)==(tuple(ends[s]),witness[s][2:])


def test_shared_parameter():
    assert shared_q([1,1],[0,2],[2,-2],[.7,.8])[1]==2


def test_nonempty(tmp_path):
    f=tmp_path/'keep'
    f.write_text('old')
    with pytest.raises(ValueError,match='nonempty'):
        start(Namespace(out=tmp_path))
    assert f.read_text()=='old'


def test_duplicate():
    row=dict(root=1,method='x',shift=1,t=2)
    with pytest.raises(ValueError,match='duplicate'):
        keyed([row,row])


def test_difference(tmp_path):
    head='root,method,shift,t,b_before,classes,selected,optimal,R_exec,R_star,gap\n'
    prefix='1,ROLL,1,1,3,AB,[],"[[1],[2]]",2,1,1\n'
    obs=tmp_path/'o'
    ref=tmp_path/'r'
    obs.write_text(head+prefix+prefix.replace('ROLL','TAB'))
    ref.write_text(head+prefix.replace('[[1],[2]]','[[2],[1]]').replace(',2,1,1\n',',3,1,1\n')+prefix.replace('ROLL','GUIDED'))
    diff,_=compare_files(obs,ref,tmp_path,1e-9)
    assert diff==dict(missing=1,unexpected=1,value_diff=1,max_audit_error=1.)
