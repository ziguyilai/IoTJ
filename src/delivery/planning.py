"""Only training statistics and whitelisted views enter this module."""
from collections import defaultdict
from itertools import combinations_with_replacement
from math import factorial,prod
import numpy as np
from .regret import merge
from .bounds import estimate
from .io import check

LOAD=('calm','busy')
CLS='ABCD'

def training_stats(train,H,bounds):
    # Full paired acquisition, fixed before validation or test access.
    pools=defaultdict(list)
    for trace in train:
        for s in trace:
            for x in s.items:
                pools[s.load,x.cls].append((min(H,x.D),min(H,x.B),min(H,x.a)))
    stats={}
    for key,rows in pools.items():
        d,b,a=zip(*rows)
        check(len(set(a))==1 and len(rows)<=bounds['checkpoints'][-1],'unsupported pool')
        delta=[max(0,y-max(x,z)) for x,y,z in rows]
        z=estimate(d,b,delta,a[0],H,bounds['M'],bounds['J'],bounds['alpha_g'])
        # Final checkpoint equals availability, determined by counts alone.
        z.update(mean_d=sum(d)/len(d),mean_b=sum(b)/len(b),missing=0,
                 checkpoints=[n for n in bounds['checkpoints'] if n<len(rows)]+[len(rows)])
        stats[key]=z
    check(len(stats)==8,'pilot requires all classes')
    return stats

def fit_model(traces):
    trans=np.ones((2,2))
    counts=np.ones((2,4))
    for slots in traces:
        for i,s in enumerate(slots):
            l=LOAD.index(s.load)
            if i:
                trans[LOAD.index(slots[i-1].load),l]+=1
            for x in s.items:
                counts[l,CLS.index(x.cls)]+=1
    return trans/trans.sum(1,keepdims=True),counts/counts.sum(1,keepdims=True)

def table(trans,weights,intervals,c,n,K,horizon):
    # Index d is number of future slots. Both endpoints use the same fitted kernel.
    out=np.zeros((horizon,2,2,K))
    combos=[]
    for seq in combinations_with_replacement(range(4),n):
        mult=factorial(n)//prod(factorial(seq.count(x)) for x in range(4))
        combos.append((seq,[mult*prod(float(w[i]) for i in seq) for w in weights]))
    check(np.allclose(np.sum([m for _,m in combos],axis=0),1),'probability')
    for d in range(1,horizon):
        mean=np.zeros((2,2,K))
        for seq,pr in combos:
            for l in range(2):
                for j in (0,1):
                    cur=[intervals[LOAD[l],CLS[i]][j] for i in seq]
                    mean[l,j]+=np.asarray(merge(cur,out[d-1,l,j],c))*pr[l]
        out[d]=np.einsum('ij,jhk->ihk',trans,mean)
    return out

def features(view,stats,H,with_interval):
    rows=[]
    for x in view.items:
        s=stats[view.load,x.cls]
        row=[int(x.cls==k) for k in CLS]+[x.a/H,s['mean_d']/H,s['mean_b']/H]
        if with_interval:
            row.extend(v/H for v in s['interval'])
        rows.append(row+[s['missing']])
    n=len(rows)
    return rows,[int(view.load==l) for l in LOAD]+[view.t/view.T,view.c/max(1,n),n]
