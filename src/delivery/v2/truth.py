"""Finite-grid DP_TRUE reference. Intended for small analytical instances only."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod

from .common import check
from .dynamic import crossing, dist, rat


def expected_gain(model,l,k):
    r=model['classes'][k]
    cross=crossing(model,k)
    H=model['H']
    total=Q(0)
    for i,flip in product(range(2),repeat=2):
        p=(cross if flip else 1-cross)/2
        ready=min(r['D'][i],H)
        normal=min(r['B'][l][i^flip],H)
        total+=p*max(0,normal-max(ready,min(H,r['a'])))
    return total


def plans(m,prior):
    """Combine retention and uniform redraw, including redraw to the old point."""
    n=m['m']+1
    for new in product(range(n),repeat=m['J']):
        weight=prod((1-rat(p))/n+rat(p)*(j==i)
                    for i,j,p in zip(prior,new,m['rho'],strict=True))
        if weight:
            yield new,weight


def prices(curve,b,u):
    check(0<=u<=b<=len(curve),'capacity')
    return tuple(reversed(curve[b-u:b]))


class Truth:
    """Marginal recursion via convolution or direct Bellman via ordered lists."""
    def __init__(self,m,regime,ordered=False):
        check(regime in ('F','D'),'regime')
        self.model=m
        self.regime=regime
        self.ordered=ordered
        self.gain={(l,k):expected_gain(m,l,k) for l in (0,1) for k in m['class_order']}
        self.cache={}
        self.batches={}

    def batches_for(self,l,lag):
        key=l,lag
        if key in self.batches:
            return self.batches[key]
        m=self.model
        lines=[[(self.gain[l,k],p) for k,p in zip(m['class_order'],dist(m,l,Q(s,m['m']))) if p]
               for s in lag]
        if self.ordered:
            result=[(tuple(g for g,_ in r),prod(p for _,p in r)) for r in product(*lines)]
        else:
            # Truncate only after sorting. Ties consume separate capacity.
            top={():Q(1)}
            for options in lines:
                nxt=defaultdict(Q)
                for seq,w in top.items():
                    for g,p in options:
                        nxt[tuple(sorted((*seq,g),reverse=True)[:m['c']])]+=w*p
                top=nxt
            result=list(top.items())
        check(sum(p for _,p in result)==1,'request mass')
        self.batches[key]=result
        return result

    def transition(self,l,visible):
        stay=rat(self.model['stay_probability'])
        for n in (0,1):
            for drawn,weight in plans(self.model,visible):
                # F conditions the next requests on the signal already visible.
                # D integrates one latent signal shared by requests and successor.
                lag=visible if self.regime=='F' else drawn
                yield n,lag,drawn,weight*(stay if n==l else 1-stay)

    def future(self,t,l,visible):
        key=t,l,visible
        if key in self.cache:
            return self.cache[key]
        m=self.model
        K=m['K']
        acc=[Q(0)]*K
        mass=Q(0)
        if t<m['T']:
            for n,lag,new,w in self.transition(l,visible):
                successor=self.future(t+1,n,new)
                for gains,p in self.batches_for(n,lag):
                    mass+=w*p
                    if self.ordered:
                        # Enumerate all feasible subsets at each balance: equations 11-12.
                        for b in range(1,K+1):
                            v=max(sum(chosen)+sum(successor[:b-size])
                                  for size in range(min(len(gains),m['c'],b)+1)
                                  for chosen in combinations(gains,size))
                            acc[b-1]+=w*p*v
                    else:
                        merged=sorted((*gains,*successor),reverse=True)
                        for i,g in enumerate(merged[:K]):
                            acc[i]+=w*p*g
            check(mass==1,'transition mass')
        if self.ordered:
            acc=[a-b for a,b in zip(acc,[0]+acc)]
        check(acc==sorted(acc,reverse=True) and all(0<=v<=m['H'] for v in acc),'marginal')
        check(not any(acc[m['c']*(m['T']-t):]),'tail')
        self.cache[key]=tuple(acc)
        return self.cache[key]

    def choose(self,v):
        m=self.model
        check(v.plan_version==v.t-int(self.regime=='D'),'disclosure')
        curve=self.future(v.t,v.load,v.plan)
        candidates=sorted(((-self.gain[v.load,k],i) for i,k,_ in v.items))
        cost=prices(curve,v.b,min(v.b,m['c'],len(candidates)))
        return tuple(sorted(i for (ng,i),p in zip(candidates,cost)
                            if -ng>p or (v.t==m['T'] and -ng==p)))
