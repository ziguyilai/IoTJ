"""Threshold solver and independent post-score using the selected-lower construction.
Indices refer to requests in increasing ID order. No exhaustive reference imports.
"""
from .io import check
from math import isfinite
from itertools import accumulate

def merge(current,future,c):
    return tuple(sorted(sorted(current,reverse=True)[:c]+list(future),reverse=True)[:len(future)])

def prices(curve,b,u):
    check(0<=u<=b<=len(curve),'invalid budget index')
    return tuple(curve[b-u:b][::-1])

def _size(v,p,exact):
    u=len(p) if exact is None else exact
    check(0<=u<=len(v) and (exact is None or not p),'cardinality')
    check(all(0<=l<=h and isfinite(h) for l,h in v),'gain bounds')
    check(all(isfinite(x) and x>=0 for x in p) and list(p)==sorted(p),'nonmonotone cost')
    return u

def score(v,p,S,exact=None):
    u=_size(v,p,exact)
    chosen=set(S)
    check(len(chosen)==len(S) and chosen<=set(range(len(v))) and
          (len(S)<=u if exact is None else len(S)==u),'action')
    y=[pair[0 if i in chosen else 1] for i,pair in enumerate(v)]
    order=sorted(range(len(v)),key=lambda i:(-y[i],i not in chosen,i))
    top=list(accumulate((y[i] for i in order[:u]),initial=0))
    cost=list(accumulate(p,initial=0)) if exact is None else [0]*(u+1)
    m=max(range(u+1),key=lambda k:top[k]-cost[k]) if exact is None else u
    return top[m]-cost[m]-sum(y[i] for i in S)+cost[len(S)],tuple(sorted(order[:m]))

def fixed(v,p,terminal=False,exact=None):
    """Eq.16 with one dummy per price, or exactly k real items without dummies."""
    u=_size(v,p,exact)
    if u==0:
        return (),0
    n=len(v)
    data=list(v)+[(x,x) for x in p]
    best=None
    for x in sorted({x for pair in data for x in pair}):
        w=[l+max(0,h-x)-max(0,l-x) for l,h in data]
        ids=sorted(range(len(w)),key=lambda j:(-w[j],(j<n)!=terminal,j))[:u]
        S=tuple(sorted(i for i in ids if i<n))
        obj=u*x+sum(max(0,h-x) for _,h in data)-sum(w[i] for i in ids)
        key=(obj,-len(S) if terminal else len(S),S)
        if best is None or key<best:
            best=key
    val,_=score(v,p,best[2],exact)
    check(abs(val-best[0])<=1e-9,'threshold and independent rescore disagree')
    return best[2],val

def decide(v,low,high,terminal=False):
    check(len(low)==len(high) and all(a<=b for a,b in zip(low,high)),'crossing prices')
    mid=tuple((a+b)/2 for a,b in zip(low,high))
    sets=[]; options=[]
    for p in (low,mid,high):
        s,r=fixed(v,p,terminal)
        sets.append(s)
        ends=[score(v,x,s) for x in (low,high)]
        R,Q=max(ends,key=lambda x:x[0])
        options.append((R,-len(s) if terminal else len(s),s,Q,r,ends))
    R,_,S,Q,_,ends=min(options,key=lambda x:x[:3])
    return dict(S=S,R=R,Q=Q,sets=sets,R_low=ends[0][0],R_high=ends[1][0],
                mid=options[1][4],half=sum(b-a for a,b in zip(low,high))/2)
