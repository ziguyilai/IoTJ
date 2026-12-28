"""Audit all V32 observations using reference data and a separate risk identity."""
import csv,hashlib,importlib.util,itertools,json,sys
from pathlib import Path
import numpy as np
from delivery.v3.model import generate,truth,fingerprint
from delivery.v3.policy import METHODS

root,ref=map(Path,sys.argv[1:])
manifest=json.loads((root/'manifest.json').read_text())
spec=importlib.util.spec_from_file_location('reference_pilot',ref)
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
cases={(d['scenario'],d['rep']):d for d in manifest['history_inputs']}
assert len(cases)==400
scenarios=manifest['scenarios']
tol=1e-10
sets=list(itertools.combinations(range(6),2))
flags=np.array([[i in s for i in range(6)] for s in sets])
lookup={s:i for i,s in enumerate(sets)}
pos=np.asarray(sets)
levels=(.05,.1,.2)
points={0,30,60,120,240,360,480,600}

with (root/'runs.csv').open() as f:
    rows=list(csv.DictReader(f))
def key(x):
    return x['scenario'],int(x['rep']),x['method'],x['mode'],x['budget'] or x['epsilon_s']
result={key(r):r for r in rows}
assert len(result)==len(rows)==34800
evaluated=set()
smooth={}
count=0
for sc in scenarios:
    with (root/'trace'/f'{sc}.jsonl').open() as f:
        for rep in range(100):
            case=cases[sc,rep]
            r1,r2,_=[np.random.default_rng(s) for s in np.random.SeedSequence(
                [28122027,0 if sc=='reversal' else scenarios.index(sc),rep]).spawn(3)]
            h,future=generate(28122027,rep,sc)
            for x,y in zip(h+future,old.generate(sc,False,r1)+old.generate(sc,True,r2),strict=True):
                np.testing.assert_array_equal(x,y)
            assert fingerprint(h)==case['history'] and fingerprint(future)==case['future']
            np.testing.assert_allclose(truth(sc),old.truth(sc),rtol=0,atol=1e-12)
            def gain(data):
                D,B=data
                return np.maximum(B-D,0)-np.maximum(np.minimum(B,2)-D,0)
            hist=gain(h).mean(1)
            fg=gain(future).mean(1)
            base=np.maximum(future[1]-future[0],0).mean(1).sum()
            known=np.array(truth(sc))
            ends={}
            for c,(d,b) in enumerate(zip(*h,strict=True)):
                for j,i in enumerate(np.argsort(b,kind='stable')):
                    cid=hashlib.sha256(f"IoTJ-V31-opaque-v1/{c}/{j}".encode()).hexdigest()[:20]
                    ends[c,cid]=d[i]
            def evaluate(k,bands=None):
                r=result[k]
                a=tuple(int(i)-1 for i in r['choice'].split('-'))
                j=lookup[a]
                assert abs(float(r['historical_loss_s'])-((hist[pos].sum(1)).max()-hist[list(a)].sum()))<tol
                assert abs(float(r['future_wait_s'])-(base-fg[list(a)].sum()))<tol
                assert abs(float(r['future_loss_s'])-((known[pos].sum(1)).max()-known[list(a)].sum()))<tol
                if bands is not None:
                    l,u=bands.T
                    q=np.where(flags[j],l,u)
                    assert abs(float(r['bound_s'])-(np.partition(q,4)[-2:].sum()-l[list(a)].sum()))<tol
                assert -tol<=float(r['historical_loss_s'])<=float(r['bound_s'])+tol
                evaluated.add(k)
                return r
            for method in METHODS:
                checked=set()
                reached=set()
                last=None
                digest=hashlib.sha256()
                for n in range(0,601,5):
                    x=json.loads(next(f))
                    assert (x['scenario'],x['rep'],x['method'],x['total'])==(sc,rep,method,n)
                    choice=tuple(x['choice'])
                    j=lookup[choice]
                    b=np.asarray(x['bounds'])
                    l,u=b.T
                    assert np.all(l-tol<=hist) and np.all(hist<=u+tol)
                    adjusted=np.where(flags,l[None,:],u[None,:])
                    values=np.partition(adjusted,4,axis=1)[:,-2:].sum(1)-l[pos].sum(1)
                    rmin=float(values.min())
                    assert abs(rmin-x['r_star'])<tol and abs(values[j]-x['actual_risk'])<tol
                    assert values[j]<=rmin+2*tol
                    if j:
                        assert np.min(values[:j])>=rmin-2*tol
                    candidates=adjusted[j,pos].sum(1)-l[list(choice)].sum()
                    assert abs(candidates[lookup[tuple(x['challenger'])]]-x['challenger_score'])<tol
                    assert x['challenger_score']+2*tol>=x['actual_risk']
                    assert (hist[pos].sum(1)).max()-hist[list(choice)].sum()<=x['actual_risk']+tol
                    if last is not None:
                        lp,up=last['bounds'].T
                        assert np.all(l>=lp-tol) and np.all(u<=up+tol) and x['r_star']<=last['r_star']+tol
                    hits=[e for e in levels if e not in reached and n%30==0 and x['actual_risk']<=e]
                    assert hits==x['reached']
                    reached.update(hits)
                    wanted=[('stop',str(p)) for p in hits]
                    if n in points:wanted.append(('fixed',str(n)))
                    for m,k in wanted:
                        r=evaluate((sc,rep,method,m,k))
                        assert int(r['queries'])==n and r['choice']=='-'.join(str(i+1) for i in choice)
                        assert float(r['bound_s'])==x['actual_risk']
                    if method=='E_RANDOM' and n in points:
                        r=evaluate((sc,rep,'R_CV','fixed',str(n)),b)
                        assert int(r['queries'])==n
                    if n<600:
                        c,ids,*_=x['query']
                        ids=[(c,i) for i in ids]
                        assert len(ids)==len(set(ids))==len(x['reply'])==5
                        assert not checked.intersection(ids)
                        assert [ends[k] for k in ids]==x['reply']
                        checked.update(ids)
                    else:
                        assert x['query'] is None and len(reached)==3 and len(checked)==600
                    last={'bounds':b,'r_star':x['r_star']}
                    digest.update(json.dumps([x['query'],x['reply'],x['choice'],x['reached']],separators=(',',':')).encode())
                    count+=1
                if sc=='smooth':smooth[rep,method]=digest.digest()
                if sc=='reversal':assert smooth[rep,method]==digest.digest()
            evaluate((sc,rep,'NONE','fixed','0'))
            evaluate((sc,rep,'FULL','fixed','600'))
        assert not f.readline()
    print(sc,'independent audit complete',flush=True)
assert count==338800 and len(evaluated)==34800
print('V32 INDEPENDENT AUDIT OK: 400 inputs, 338800 states, 34800 outcome rows')
