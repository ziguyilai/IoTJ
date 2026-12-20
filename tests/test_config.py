import pytest
from delivery.io import PROTO,MATRIX,read,validate

@pytest.mark.parametrize('path,bad',[
    ('model.q',1.1),('model.H',0),('profiles.tiny.n',-1),('profiles.main.T',0),
    ('bounds.checkpoints',[0,8,8]),('bounds.J',2),('model.initial_load',[0.5,0.6]),
    ('model.typo',1),('profiles.tiny.K',True)])
def test_reject(path,bad):
    p=read(PROTO)
    obj=p
    *parts,key=path.split('.')
    for k in parts:
        obj=obj[k]
    obj[key]=bad
    with pytest.raises(ValueError):
        validate(p,read(MATRIX))

def test_contract():
    p,e=read(PROTO),read(MATRIX)
    validate(p,e,1103)
    with pytest.raises(ValueError):
        validate(p,e,999)
    e['runs'][0]['id']='E99'
    with pytest.raises(ValueError):
        validate(p,e)
