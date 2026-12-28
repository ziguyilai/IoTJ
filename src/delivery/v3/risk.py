"""History-only gain bounds and decision certificates."""
from itertools import combinations
from functools import lru_cache
import numpy as np

DECISION_TOLERANCE = 1e-10


def w(d,b,a=2.):
    return np.maximum(0,np.asarray(b)-np.maximum(a,d))


def infer(paid,d,b,original_count,a=2.):
    if len(d)!=len(b) or not 0<=len(b)<=original_count:
        raise ValueError("invalid residual marginal lengths")
    d=np.sort(d); b=np.sort(b)
    return ((paid+w(d,b,a).sum())/original_count,
            (paid+w(d,b[::-1],a).sum())/original_count)


def width(d,u,original_count,a=2.):
    n=len(u)//2
    left=np.maximum(a,np.maximum(d[:n],u[:n]))
    right=np.minimum(d[::-1][:n],u[::-1][:n])
    return float(np.maximum(0,right-left).sum()/original_count)


@lru_cache
def _masks(n,k):
    actions=tuple(combinations(range(n),k))
    masks=np.array([[i in s for i in range(n)] for s in actions])
    plus=(masks[None,:,:]&~masks[:,None,:]).astype(float)
    minus=(masks[:,None,:]&~masks[None,:,:]).astype(float)
    return actions,masks,plus,minus


def matrix(bounds,k):
    band=np.asarray(bounds,dtype=float)
    if not np.isfinite(band).all() or np.any(band[:,0]>band[:,1]+DECISION_TOLERANCE):
        raise ValueError("invalid gain intervals")
    actions,_,plus,minus=_masks(len(bounds),k)
    return actions,plus@band[:,1]-minus@band[:,0]


def score(bounds,k=2):
    actions,m=matrix(bounds,k)
    exact=m.max(axis=1)
    optimum=float(exact.min())
    chosen=int(np.flatnonzero(exact<=optimum+DECISION_TOLERANCE)[0])
    actual=float(exact[chosen])
    challenger=int(np.flatnonzero(m[chosen]>=actual-DECISION_TOLERANCE)[0])
    return actions[chosen],actions[challenger],optimum,actual,float(m[chosen,challenger])


def risk_of(bounds,choice):
    actions,m=matrix(bounds,len(choice))
    return float(m[actions.index(tuple(choice))].max())


def stop(actual,threshold):
    """Threshold comparison uses the unrounded supported risk of the selected set."""
    return actual<=threshold
