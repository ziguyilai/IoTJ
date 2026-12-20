"""A1-A4. Enumerate count vectors, not the individual subsets.
Use exact integer arithmetic on a common binary scale for strict ties.
"""
from itertools import accumulate, combinations, product
from math import isfinite
from .common import check


def shared_q(v, intercept, slope, q_range):
    def dot(q):
        return sum(w*(a+q*d) for w,a,d in zip(v,intercept,slope,strict=True))
    ends = list(map(dot,q_range))
    return ends, max(ends)


def partitions(bands):
    """Restricted growth strings, including equal bands in separate groups."""
    def visit(labels, seen):
        if len(labels)==len(bands):
            yield labels
            return
        band=bands[len(labels)]
        for j,z in enumerate(seen):
            if band==z:
                yield from visit(labels+(j,),seen)
        yield from visit(labels+(len(seen),),seen+(band,))
    yield from visit((),())


def vectors(stock, limit, prefix=()):
    if len(prefix)==len(stock):
        yield prefix
    else:
        for k in range(min(stock[len(prefix)],limit)+1):
            yield from vectors(stock,limit-k,prefix+(k,))


class Exact:
    def __init__(self, ids, groups, bands, b, c, low, high, terminal):
        check(type(b) is int and type(c) is int and min(b,c)>=0,'budget')
        check(all(type(j) is int and j>0 for j in ids) and len(ids)==len(set(ids)), 'IDs')
        check(len(groups)==len(ids)==len(bands),'shape')
        self.u=u=min(b,c,len(ids))
        check(len(low)==len(high)==u,'price length')
        check(all(x<=y for x,y in zip(low,high)) and
              all(list(p)==sorted(p) for p in (low,high)), 'price order')
        members={}
        bounds={}
        self.labels={}
        for j,g,band in zip(ids,groups,bands):
            check(len(band)==2 and band[0]<=band[1], 'bounds')
            check(bounds.setdefault(g,tuple(band))==tuple(band),'inconsistent group')
            members.setdefault(g,[]).append(j)
            self.labels[j]=g
        nums=[*low,*high,*(v for band in bands for v in band)]
        check(all(isfinite(v) and v>=0 for v in nums), 'nonfinite or negative input')
        unit=max((v.as_integer_ratio()[1] for v in nums),default=1)
        def scale(v):
            a,d=v.as_integer_ratio()
            return a*(unit//d)
        self.keys=tuple(members)
        self.pool=[sorted(js) for js in members.values()]
        endpoints=[list(map(scale,bounds[g])) for g in members]
        prices=[list(accumulate(map(scale,p),initial=0)) for p in (low,high)]
        ids_by_x={x:tuple(sorted(j for js,n in zip(self.pool,x) for j in js[:n]))
                  for x in vectors(list(map(len,self.pool)),u)}
        self.scores={}
        self.challengers={}
        for x,action in ids_by_x.items():
            pair=[0,0]
            best=None
            for y,alt in ids_by_x.items():
                support=sum((r-s)*band[int(r>s)] for r,s,band in zip(y,x,endpoints))
                for e,cost in enumerate(prices):
                    value=support+cost[len(action)]-cost[len(alt)]
                    pair[e]=max(pair[e],value)
                    key=(-value,len(alt),alt,e)
                    if best is None or key<best:
                        best=key
            self.scores[x]=tuple(pair)
            self.challengers[x]=best[2:]
        ranked=sorted((max(pair),-len(ids_by_x[x]) if terminal else len(ids_by_x[x]),
                       ids_by_x[x],x) for x,pair in self.scores.items())
        self.unit=unit
        self.minimum=ranked[0][0]/unit
        self.choice=ranked[0][2]
        self.ties=[x for v,_,_,x in ranked if v==ranked[0][0]]
        self.gap=(ranked[1][0]-ranked[0][0])/unit if len(ranked)>1 else None

    def action(self, ids):
        check(len(set(ids))==len(ids)<=self.u and all(j in self.labels for j in ids),'illegal')
        x=tuple(sum(self.labels[j]==k for j in ids) for k in self.keys)
        return tuple(v/self.unit for v in self.scores[x]), self.challengers[x]

    def optimal(self):
        return sorted(tuple(sorted(j for sub in parts for j in sub)) for x in self.ties
                      for parts in product(*(combinations(js,n) for js,n in zip(self.pool,x))))


def select(mode, ids, groups, bands, b, c, low, high, terminal):
    check(mode in ('exact_item','exact_group','legacy_three_item'),'selector')
    problem=Exact(ids,groups if mode=='exact_group' else ids,bands,b,c,low,high,terminal)
    if mode=='legacy_three_item':
        from delivery.regret import decide
        check(list(ids)==sorted(ids),'legacy ID order')
        return tuple(ids[i] for i in decide(bands,low,high,terminal)['S'])
    return problem.choice
