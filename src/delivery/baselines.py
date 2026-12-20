from collections import defaultdict
from statistics import mean
from types import MappingProxyType

def fit(train,H):
    """Read only training B. Missing classes use the pooled training B distribution."""
    dist=defaultdict(list)
    all_b=[]
    for trace in train:
        for s in trace:
            for x in s.items:
                dist[s.load,x.cls,x.a].append(min(H,x.B))
                all_b.append(min(H,x.B))
    if not all_b:
        raise ValueError('empty training pool')
    table={key:mean(max(b-key[-1],0) for b in vals) for key,vals in dist.items()}
    for a in range(H+1):
        table[None,None,a]=mean(max(b-a,0) for b in all_b)
    return MappingProxyType(table)

def passive(view,table):
    return ()

def now(view,table):
    scores=[(table.get((view.load,x.cls,x.a),table[None,None,x.a]),x.id) for x in view.items]
    ranked=sorted((-score,i) for score,i in scores if score>0)
    return tuple(i for _,i in ranked[:min(view.b,view.c)])
