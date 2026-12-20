"""Post-hoc descriptive checks; no changes to models or decisions."""
from pathlib import Path
import json,sys,csv
from collections import defaultdict,Counter
from delivery.oracle import bellman
from delivery.io import read
from delivery.evaluation import dump,write
p=read("configs/protocol.json")
prob,mu,w,V,best=bellman(p['model'],p['profiles']['pilot'])
d=Path(sys.argv[1])
def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))
tallies=defaultdict(Counter)
actions=[];spikes=[]
for root in (1103,2207):
    folder=d/(d.name+'-r'+str(root))
    for name in ('PASS','NOW','STATIC','ROLL','TAB','PPO','PPO_I','GUIDED'):
        path=folder/name
        slots=rows(path/'limited/slots.csv')
        free=rows(path/'unlimited/slots.csv')
        assert all(all(a[k]==b[k] for k in ['trace_hash','executed_ids','wait_total','b_after']) for a,b in zip(slots,free,strict=True))
        by_t=Counter()
        for s in slots:
            by_t[int(s['t'])]+=len(json.loads(s['executed_ids']))
            if float(s['elapsed_ms'])>5:
                spikes.append(dict(method=name,**s))
        actions.append(dict(method=name,root=root,**{'t'+str(i):by_t[i] for i in range(1,9)}))
        if name not in ('ROLL','TAB','GUIDED'):
            continue
        for s,r in zip(slots,rows(path/'limited/decisions.csv'),strict=True):
            t=int(r['t']);b=int(s['b_before'])
            if t==8:
                continue
            l=int(r['load']=='busy')
            lo,hi=json.loads(r['curves'])
            for j in range(1,7):
                target=float(w[t,l,j]-w[t,l,j-1])
                ok=lo[j-1]-1e-9<=target<=hi[j-1]+1e-9
                for label,keep in [('all',True),('zero' if target==0 else 'positive',True),
                                   ('priced',b-int(s['u'])<j<=b),('t'+str(t),True)]:
                    if not keep:
                        continue
                    z=tallies[name,label]
                    z['N']+=1
                    z['hits']+=int(ok)
                    z['below']+=int(target>hi[j-1]+1e-9)
                    z['above']+=int(target<lo[j-1]-1e-9)
                    z['full']+=int(lo[j-1]==0 and hi[j-1]==10)
                    z['width']+=hi[j-1]-lo[j-1]
summary=[dict(method=k,range=what,n=z['N'],hits=z['hits'],coverage=z['hits']/z['N'],
             predicted_low=z['below'],predicted_high=z['above'],full=z['full'],mean_width=z['width']/z['N'])
             for (k,what),z in tallies.items()]
for n in ('ROLL','TAB','GUIDED'):
    assert tallies[n,'all']['hits']==sum(int(x['covered']) for x in rows(d/'audit/coverage_summary.csv') if x['method']==n)
write(d/'audit/strata.csv',summary)
write(d/'audit/call_timing.csv',actions)
write(d/'audit/latency_above5ms.csv',spikes)
