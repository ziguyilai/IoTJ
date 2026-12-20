"""Versioned input checks. The original checked-in documents define allowed keys."""
from pathlib import Path
import json, math, hashlib

BASE = Path(__file__).resolve().parents[2]
PROTO = BASE/'configs/protocol.json'
MATRIX = BASE/'configs/experiments.json'

def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(path):
    def unique(pairs):
        check(len(dict(pairs))==len(pairs), 'duplicate fields')
        return dict(pairs)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)

def fields(obj, ref, key=''):
    if isinstance(ref,dict):
        check(isinstance(obj,dict) and obj.keys()==ref.keys(), 'keys '+key)
        for k in ref:
            fields(obj[k],ref[k],key+'.'+k)
    elif isinstance(ref,list):
        check(isinstance(obj,list),'list '+key)
        if key=='.runs':
            check(len(obj)==len(ref),'runs')
            for a,b in zip(obj,ref):
                fields(a,b,b['id'])

def validate(p,e,root=None):
    original, matrix=read(PROTO),read(MATRIX)
    fields(p,original)
    fields(e,matrix)
    check(p['protocol']==e['protocol']=='IoTJ-delivery-1.0','protocol')
    def integer(x,lo=0):
        check(type(x) is int and x>=lo,'invalid integer')
    def prob(x):
        check(type(x) in (int,float) and 0<=x<=1,'invalid probability')
    def probs(row,n):
        check(len(row)==n and abs(sum(row)-1)<1e-12,'probability row')
        for x in row:
            prob(x)
    m=p['model']
    check(m['H']>0 and math.isfinite(m['H']),'H')
    prob(m['q'])
    prob(m['stay_probability'])
    probs(m['initial_load'],2)
    check(len(m['class_weights'])==2 and m['class_order']==list('ABCD') and
          m['load_order']==['calm','busy'],'layout')
    for row in m['class_weights']:
        probs(row,4)
    for d in m['classes'].values():
        check(len(d['B'])==2 and all(len(row)==2 for row in [d['D'],*d['B']]),'support')
        check(min(d['a'],*d['D'],*sum(d['B'],[]))>=0,'time')
    b=p['bounds']
    cp=b['checkpoints']
    integer(b['J'],1)
    for n in cp:
        integer(n)
    check(cp and cp[0]==0 and len(cp)<=b['J'] and sorted(set(cp))==cp,'checkpoints')
    roots=p['rng']['roots']
    check(roots==original['rng']['roots'] and (root is None or root in roots),'unknown root')
    for v in p['profiles'].values():
        for k,n in v.items():
            integer(n, int(k in ('T','repeats')))
        check(v['repeats']<=len(roots),'repeats')
    check(e==matrix,'unknown experiment or unversioned matrix change')
    check(p==original,'unversioned protocol change')
    return p,e
