"""Independently audit replay rows against archived generator and query traces."""
import csv,gzip,hashlib,importlib.util,itertools,json,math,sys
from pathlib import Path
import numpy as np
from delivery.v3.model import generate,truth,fingerprint

out,reference=map(Path,sys.argv[1:])
spec=importlib.util.spec_from_file_location('reference_pilot',reference)
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
manifest=json.loads((out/'manifest.json').read_text())
inputs={}
scenarios=('smooth','delay','separated','reversal')
for case in manifest['history_inputs']:
    sc,rep,seed=(case[k] for k in ('scenario','rep','seed'))
    rng,test,_=[np.random.default_rng(x) for x in np.random.SeedSequence([seed,0 if sc=='reversal' else scenarios.index(sc),rep]).spawn(3)]
    h,f=generate(seed,rep,sc)
    for actual,expected in zip(h+f,old.generate(sc,False,rng)+old.generate(sc,True,test),strict=True):
        np.testing.assert_array_equal(actual,expected)
    assert case['history']==fingerprint(h) and case['future']==fingerprint(f)
    np.testing.assert_allclose(truth(sc),old.truth(sc),rtol=0,atol=1e-12)
    def gain(data):
        D,B=data
        return np.maximum(B-D,0)-np.maximum(np.minimum(B,2)-D,0)
    inputs[sc,rep]=(gain(h).mean(1),gain(f).mean(1),np.maximum(f[1]-f[0],0).mean(1).sum())

assert len(inputs)==20
sets=list(itertools.combinations(range(6),2))
lookup={s:i for i,s in enumerate(sets)}
left={(a,b):tuple(set(a)-set(b)) for a in sets for b in sets}
paths={}
hist_steps=0
lookup_steps={}
tol=1e-10
with gzip.open(out/'trace.jsonl.gz','rt',encoding='utf-8') as file:
    for line in file:
        x=json.loads(line)
        key=(x['scenario'],x['rep'],x['method'])
        state=paths.setdefault(key,dict(records=0,ids=set(),stops={},last=None,trace=[]))
        n=x['total']
        assert n==state['records']*5 and len(state['ids'])==n
        b=x['bounds']
        choice=tuple(x['choice'])
        Q=tuple(x['challenger'])
        g,_,_=inputs[key[:2]]
        assert all(lo-tol<=y<=hi+tol for (lo,hi),y in zip(b,g))
        def r(a,c):return (sum(b[j][1] for j in left[c,a])-sum(b[j][0] for j in left[a,c]))
        top={a:max(r(a,c) for c in sets) for a in sets}
        val,selected=min(top.values()),top[choice]
        assert abs(val-x['r_star'])<tol and abs(selected-x['actual_risk'])<tol
        assert abs(r(choice,Q)-x['challenger_score'])<tol
        assert choice==next(a for a in sets if top[a]<=val+tol)
        assert Q==next(c for c in sets if r(choice,c)>=selected-tol)
        history=max(sum(g[list(a)]) for a in sets)-sum(g[list(choice)])
        assert -tol<=history<=selected+tol
        expected=[]
        if n%30==0:
            for e in (.05,.1,.2):
                if x['actual_risk']<=e and e not in state['stops']:
                    expected.append(e)
                    state['stops'][e]=n
        assert x['reached']==expected
        if state['last'] is not None:
            prior=state['last']
            assert x['r_star']<=prior['r_star']+tol
            assert x['incoming']==[prior['query'][0],prior['query'][1],prior['reply']]
            for (lo,hi),(lo0,hi0) in zip(b,prior['bounds']):
                assert lo>=lo0-tol and hi<=hi0+tol
        if n<600:
            c,ids,*_=x['query']
            assert 0<=c<6 and len(ids)==len(set(ids))==len(x['reply'])==5
            assert not any((c,i) in state['ids'] for i in ids)
            state['ids'].update((c,i) for i in ids)
        else:
            assert x['query'] is None and len(state['stops'])==3 and val<=tol
        lookup_steps[key,n]=x
        state['records']+=1
        state['last']=x
        state['trace'].append((x['query'],x['reply'],x['choice']))
        hist_steps+=1
assert len(paths)==140 and all(x['records']==121 for x in paths.values())
for (sc,rep,m),state in paths.items():
    if sc=='reversal': assert state['trace']==paths['smooth',rep,m]['trace']
with (out/'runs.csv').open() as f: rows=list(csv.DictReader(f))
assert len(rows)==1740
row_key=set()
for z in rows:
    k=z['scenario'],int(z['rep']),z['method']; n=int(z['queries']); mode=z['mode']
    joint=(k,mode,z['budget'],z['epsilon_s'])
    assert joint not in row_key
    row_key.add(joint)
    a=tuple(int(i)-1 for i in z['choice'].split('-'))
    assert a in sets
    g,f,base=inputs[k[:2]]
    assert abs(float(z['historical_loss_s'])-(max(sum(g[list(s)]) for s in sets)-sum(g[list(a)])))<tol
    assert abs(float(z['future_wait_s'])-(base-sum(f[list(a)])))<tol
    p=truth(k[0])
    assert abs(float(z['future_loss_s'])-(max(sum(p[i] for i in s) for s in sets)-sum(p[i] for i in a)))<tol
    if k in paths:
        x=lookup_steps[k,n]
        assert tuple(x['choice'])==a and float(z['bound_s'])==x['actual_risk']
        if mode=='stop':
            assert paths[k]['stops'][float(z['epsilon_s'])]==n
        else:
            assert int(z['budget'])==n
    elif k[2]=='R_CV':
        cv_trace=lookup_steps[(k[0],k[1],'E_RANDOM'),n]
        bands=cv_trace['bounds']
        cv_r=max(sum(bands[j][1] for j in left[c,a])-sum(bands[j][0] for j in left[a,c]) for c in sets)
        assert abs(float(z['bound_s'])-cv_r)<tol and int(z['budget'])==n
    else: assert n==(0 if k[2]=='NONE' else 600)
assert hist_steps==16940
print('INDEPENDENT AUDIT OK: 20 exact generator matches, 16,940 history checks, 1,740 rows, zero exceptions')
