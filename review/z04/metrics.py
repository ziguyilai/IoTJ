"""Recompute descriptive estimates from shift rows, bootstrap and read coverage."""
import numpy as np
from pathlib import Path
import csv,sys,json,collections,itertools
Z,out=map(Path,sys.argv[1:])
def csvrows(path):
    with path.open() as f:return list(csv.DictReader(f))
arr={}; cov={};td={}
for a in csvrows(Z/'metrics.csv'):
    f=Z/a['path']
    h=csvrows(f/'shifts.csv')
    assert len(h)==256 and [int(x['shift_id']) for x in h]==list(range(1,257))
    assert [x['trace_hash'] for x in h]==td.setdefault((a['beta'],a['root']),[x['trace_hash'] for x in h])
    y=np.array([int(x['wait_total']) for x in h])
    assert y.mean()==float(a['mean']) and y.sum()==int(a['total'])
    assert all(int(x['passive_total'])-int(x['saved_total'])==int(x['wait_total']) and
               int(x['calls'])+int(x['unused'])==6 for x in h)
    key=(a['beta'],a['timing_mode'],'/'.join(a[j] for j in ['regime','method','selector']),a['root'])
    assert key not in arr
    arr[key]=y
    slots=csvrows(f/'slots.csv')
    times=np.array([float(x['elapsed_ms']) for x in slots])
    assert np.allclose(np.percentile(times,[50,95,100]),[float(a[k]) for k in ('p50_ms','p95_ms','max_ms')])
    if (f/'decisions.csv').exists():
        decisions=csvrows(f/'decisions.csv')
        assert len(decisions)==2048 and sum(float(x['R_chosen'])-float(x['R_star'])>1e-9 for x in decisions)==int(a['misses'])
        assert all(json.loads(x['action_ids'])==json.loads(s['proposed_ids']) for x,s in zip(decisions,slots))
    if (f/'coverage.csv').exists():
        cnt=collections.Counter(); vis=collections.Counter(); read=collections.Counter()
        for s in slots:
            state=int(s['t']),int(s['load']),s['visible_plan']
            vis[state]+=1
            b=int(s['b_before'])
            for i in range(max(1,b-1),b+1):read[state,i]+=1
        for x in csvrows(f/'coverage.csv'):
            t,j=int(x['t']),int(x['r'])
            z=t,int(x['load']),x['plan']
            lo,hi=json.loads(x['prediction']);ref=float(x['reference'])
            good=lo-1e-9<=ref<=hi+1e-9
            assert good==int(x['covered']) and (j>(8-t)*2)==int(x['structural_zero'])
            assert vis[z]==int(x['visits']) and read[z,j]==int(x['read_count'])
            for group,n in [('all',vis[z]),('positive',vis[z]*(ref>0)),('structural',vis[z]*(j>(8-t)*2)),('read',read[z,j]),('read_positive',read[z,j]*(ref>0))]:
                cnt[group]+=n;cnt[group+'_covered']+=good*n
        assert cnt['all']==2048*6
        cov[key]=cnt
for a in csvrows(Z/'coverage_summary.csv'):
    cnt=cov[a['beta'],a['timing_mode'],'/'.join(a[j] for j in ['regime','method','selector']),a['root']]
    assert all(int(a[k])==v for k,v in cnt.items())
def diff(a,root):
    x,y=[arr[a['beta'],a['timing_mode'],a[k],root] for k in ['left','right']]
    if 'mean_left' in a:
        assert x.mean()==float(a['mean_left']) and y.mean()==float(a['mean_right'])
        assert np.count_nonzero(x-y)==int(a['changed']) and int(a['missing'])==int(a['duplicates'])==0
    return x-y
for a in csvrows(Z/'paired.csv'):
    assert diff(a,a['root']).mean()==float(a['difference'])
rng=np.random.default_rng([202612202,22,78011,4,1,55,9,0,0,0,0])
r=rng.integers(2,size=(2000,2));b=rng.integers(256,size=(2000,2,256))
indices=(256*r[:,:,None]+b).reshape(2000,-1)
for a in csvrows(Z/'contrasts.csv'):
    y=np.concatenate([diff(a,x) for x in ('7013','7043')])
    assert y.mean()==float(a['difference'])
    q=np.percentile(y[indices].mean(1),[2.5,97.5])
    np.testing.assert_allclose(q,[float(a['low']),float(a['high'])],atol=1e-12,rtol=0)
assert len(arr)==192 and len(cov)==144
print('192 conditions, 144 coverage tables, 248 paired means and 124 bootstrap intervals OK')
