"""Frozen synthetic environment and restricted query state."""
from dataclasses import dataclass
from hashlib import sha256
from functools import lru_cache
from math import exp,log,sqrt,pi
import json
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from .risk import infer,w

SCENARIOS=("smooth","delay","separated","reversal")
RHO=np.array([.90,.75,.60,.45,.30,.15])
A,SD,SB=2.,.38,.42

def index(sc):
    return 0 if sc=="reversal" else SCENARIOS.index(sc)


def parameters(sc,future):
    b=np.full(6,3.) if sc!="separated" else np.array([2.1,2.5,2.8,3.2,4.1,4.7])
    rho=RHO[::-1] if future and sc=="reversal" else RHO
    return b,rho,.10 if sc=="delay" else 0.


def _generate(sc,future,rng):
    b,rho,p=parameters(sc,future)
    n=10000 if future else 100
    x,y=rng.normal(size=(2,n,6))
    d=3*np.exp(SD*x)
    arrival=b*np.exp(SB*(rho*x+np.sqrt(1-rho**2)*y))
    arrival*=np.where(rng.random((n,6))<p,2.2,1.)
    return d.T,arrival.T


def generate(seed,rep,sc):
    left,right,_=np.random.SeedSequence([seed,index(sc),rep]).spawn(3)
    return _generate(sc,False,np.random.default_rng(left)),_generate(sc,True,np.random.default_rng(right))


@lru_cache
def _gain(b,rho):
    sd=SD*sqrt(1-rho*rho)
    def integrand(z):
        mu=log(3)+SD*rho*z
        def put(x):
            h=(log(x)-mu)/sd
            return x*ndtr(h)-exp(mu+sd*sd/2)*ndtr(h-sd)
        return (put(b*exp(SB*z))-put(A))*exp(-z*z/2)/sqrt(2*pi)
    return quad(integrand,log(A/b)/SB,12,epsabs=1e-11)[0]


@lru_cache
def truth(sc):
    b,rho,p=parameters(sc,True)
    return tuple((1-p)*_gain(x,r)+p*_gain(2.2*x,r) for x,r in zip(b,rho))


def _id(category,rank):
    return sha256(f"IoTJ-V31-opaque-v1/{category}/{rank}".encode()).hexdigest()[:20]


@dataclass(frozen=True)
class PublicClass:
    d: tuple
    ids: tuple
    b: tuple
    replies: tuple


@dataclass(frozen=True)
class State:
    classes: tuple
    bounds: tuple


class Query:
    def __init__(self,history):
        d,b=history
        self._hidden=[]
        self._left=[]
        self._ids=[]
        self._answers=[[] for _ in range(6)]
        self._known=[0.]*6
        for c,(di,bi) in enumerate(zip(d,b,strict=True)):
            order=np.argsort(bi,kind='stable')
            ids=tuple(_id(c,j) for j in range(len(order)))
            self._ids.append(ids)
            self._hidden.append({rid:(float(di[j]),float(bi[j])) for rid,j in zip(ids,order,strict=True)})
            self._left.append(list(map(float,sorted(di))))

    def query(self,c,ids):
        if c not in range(6) or len(ids)!=5 or len(set(ids))!=5:
            raise ValueError("invalid query batch")
        row=self._hidden[c]
        if any(rid not in row for rid in ids):
            raise ValueError("previously queried or unknown identifier")
        reply=[]
        for rid in ids:
            d,b=row.pop(rid)
            self._left[c].remove(d)
            self._known[c]+=max(0.,b-max(2.,d))
            self._answers[c].append((rid,d))
            reply.append(d)
        return tuple(reply)

    def snapshot(self):
        data,band=[],[]
        for c,row in enumerate(self._hidden):
            rest=tuple(sorted(row,key=lambda rid:(row[rid][1],rid)))
            b=tuple(row[rid][1] for rid in rest)
            d=tuple(self._left[c])
            data.append(PublicClass(d,rest,b,tuple(self._answers[c])))
            band.append(infer(self._known[c],d,b,100))
        return State(tuple(data),tuple(band))


def prepare(history,seed,rep,sc):
    query=Query(history)
    initial=query.snapshot()
    _,_,third=np.random.SeedSequence([seed,index(sc),rep]).spawn(3)
    rng=np.random.default_rng(third)
    permutations=tuple(tuple(c.ids[j] for j in rng.permutation(len(c.ids)))
                       for c in initial.classes)
    return query,permutations


def fingerprint(arrays):
    return {k:sha256(np.asarray(a,dtype='<f8',order='C').tobytes()).hexdigest()
            for k,a in zip(('D','B'),arrays,strict=True)}
