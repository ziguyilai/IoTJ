"""Known discrete marginals and pointwise simultaneous bands, specification 02."""
from bisect import bisect_right
from math import sqrt,log,isfinite
from .io import check

def _integrals(D,B,a,H,ed,eb):
    check(H>0 and all(isfinite(x) and x>=0 for x in [a,H,*D,*B]),'invalid duration')
    if a>=H:
        return 0,0,0
    d,b=sorted(D),sorted(B)
    knots=sorted({a,H,*[x for x in d+b if a<x<H]})
    lo=hi=ind=0
    for x,y in zip(knots,knots[1:]):
        f=bisect_right(d,x)/len(d) if d else 0
        g=bisect_right(b,x)/len(b) if b else 0
        lo+=(y-x)*max(0,max(0,f-ed)-min(1,g+eb))
        hi+=(y-x)*min(1,f+ed,1-max(0,g-eb))
        ind+=(y-x)*f*(1-g)
    return lo,hi,ind if d and b else None

def identify(D,B,a,H):
    check(len(D)>0 and len(B)>0,'known marginals required')
    return _integrals(D,B,a,H,0,0)

def estimate(D,B,paired_delta,a,H,M=8,J=16,alpha=.025):
    """One predeclared checkpoint. Queue and checkpoint admissibility are caller duties."""
    check(0<alpha<1 and M>=1 and J>=1,'band inputs')
    check(all(0<=x<=H for x in paired_delta),'invalid saving')
    def radius(n):
        return sqrt(log(6*M*J/alpha)/(2*n)) if n else 1
    lo,hi,_=_integrals(D,B,a,H,radius(len(D)),radius(len(B)))
    n=len(paired_delta)
    if n:
        avg=sum(paired_delta)/n
        r=H*radius(n)
        lo,hi=max(lo,avg-r,0),min(hi,avg+r,H)
    return dict(interval=(0,H) if lo>hi else (lo,hi),conflict=lo>hi,n=n)
