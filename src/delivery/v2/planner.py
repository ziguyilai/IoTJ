"""Z04 transition fitting and finite-horizon planning. No evaluator imports."""
from collections import defaultdict
from itertools import product, combinations_with_replacement
from math import factorial, prod
import numpy as np

from delivery.bounds import estimate
from .common import check
from .dynamic import observe


def norm(x):
    return x/x.sum(-1,keepdims=True)


def summaries(train,H,intervals):
    groups=defaultdict(list)
    for tr in train:
        for event in tr.events:
            for i in event.requests:
                groups[event.load,i.kind].append(tuple(min(H,x) for x in (i.ready,i.normal,i.a)))
    check(bool(groups),'empty training pool')
    rows={}
    for l,k in product(range(2),'ABCD'):
        pairs=groups[l,k]
        if not pairs:
            rows[l,k]=dict(interval=(0,H),n=0,missing=1,now=0.,conflict=False)
            continue
        d,b,a=zip(*pairs)
        check(len(set(a))==1,'inconsistent active path')
        g=[max(y-max(x,z),0) for x,y,z in pairs]
        iv=estimate(d,b,g,a[0],H,intervals['groups'],intervals['checkpoint_cap'],intervals['alpha_g'])
        rows[l,k]=dict(**iv,missing=0,now=sum(max(y-a[0],0) for y in b)/len(b))
    return rows


def fit(train,regime,J,M,prior=1):
    """Each within-shift transition provides the very same next requests in F and D."""
    loads=np.full((2,2),float(prior))
    plans=np.full((J,M,M),float(prior))
    lines=np.full((J,2,M,4),float(prior))
    pooled=np.full((2,4),float(prior))
    for tr in train:
        views=[observe(tr,t,0,regime) for t in range(1,len(tr.events)+1)]
        for v in views:
            for _,k,_ in v.items:
                pooled[v.load,'ABCD'.index(k)]+=1
        for a,b in zip(views,views[1:]):
            loads[a.load,b.load]+=1
            lag=a.plan if regime=='F' else b.plan
            for j,(line,k,_) in enumerate(b.items):
                check(j+1==line,'line order')
                plans[j,a.plan[j],b.plan[j]]+=1
                lines[j,b.load,lag[j],'ABCD'.index(k)]+=1
    return dict(load=norm(loads),plan=norm(plans),line=norm(lines),base=norm(pooled))


def kernel(model,base=False):
    J,_,M,_=model['line'].shape
    contexts=[()] if base else list(product(range(M),repeat=J))
    P=np.ones((1,1))
    if not base:
        for p in model['plan']:
            P=np.kron(P,p)
    weights=np.array([[[model['base'][l] if base else model['line'][j,l,s[j]]
                        for j in range(J)] for s in contexts] for l in range(2)])
    return contexts,P,weights


def law(lines,seqs,ordered,base):
    if ordered or base:
        return np.array([prod(lines[j,k] for j,k in enumerate(s))*
                         (1 if ordered else factorial(len(s))/
                          prod(factorial(s.count(k)) for k in range(4))) for s in seqs])
    mass={():1.}
    for prob in lines:
        new=defaultdict(float)
        for prefix,p in mass.items():
            for k,w in enumerate(prob):
                new[tuple(sorted(prefix+(k,)))]+=p*w
        mass=new
    return np.array([mass[s] for s in seqs])


def joint_values(cur,fut,ordered):
    # axes: request, successor plan, endpoint, balance position
    n,h,c=cur.shape
    v,_,K=fut.shape
    gains=np.broadcast_to(cur[:,None],(n,v,h,c))
    future=np.broadcast_to(fut[None],(n,v,h,K))
    if not ordered:
        return np.sort(np.concatenate([gains,future],axis=-1),axis=-1)[...,::-1][...,:K]
    # Independent Bellman calculation by budget splits, retaining equal gains.
    a=np.pad(gains.cumsum(-1),[(0,0)]*3+[(1,0)])
    b=np.pad(future.cumsum(-1),[(0,0)]*3+[(1,0)])
    vs=np.stack([np.maximum.reduce([a[...,i]+b[...,r-i] for i in range(min(c,r)+1)])
                 for r in range(K+1)],axis=-1)
    return np.diff(vs,axis=-1)


def build(model,iv,regime,K,c,steps,base=False,ordered=False):
    """steps counts current slot. l=0 denotes the last slot."""
    contexts,P,weights=kernel(model,base)
    J=weights.shape[2]
    S=len(contexts)
    seqs=list(product(range(4),repeat=J) if ordered else combinations_with_replacement(range(4),J))
    mass=np.array([[law(lines,seqs,ordered,base) for lines in row] for row in weights])
    check(np.max(abs(mass.sum(2)-1))<1e-12 and np.max(abs(P.sum(1)-1))<1e-12,'mass')
    cur=np.sort(iv[:,np.asarray(seqs),:].transpose(0,1,3,2),axis=-1)[...,::-1][...,:c]
    tab=np.zeros((steps,2,S,2,K))
    for t in range(1,steps):
        batch=np.empty_like(tab[t])
        for l in range(2):
            vals=joint_values(cur[l],tab[t-1,l],ordered)
            if ordered:
                if regime=='F':
                    batch[l]=np.einsum('ia,ij,ajhk->ihk',mass[l],P,vals)
                else:
                    batch[l]=np.einsum('ja,ij,ajhk->ihk',mass[l],P,vals)
            else:
                avg=(mass[l]@vals.reshape(len(seqs),-1)).reshape(S,S,2,K)
                if regime=='F':
                    batch[l]=np.einsum('ij,ijhk->ihk',P,avg)
                else:
                    batch[l]=np.einsum('ij,jjhk->ihk',P,avg)
        tab[t]=np.einsum('ln,nshk->lshk',model['load'],batch)
        check(np.max(np.diff(tab[t],axis=-1),initial=0)<1e-10,'monotone')
        check(np.min(tab[t,:,:,1]-tab[t,:,:,0])>=-1e-10,'endpoints')
        check(np.max(abs(tab[t,...,c*t:]),initial=0)<1e-10,'tail')
    return tab,contexts


def checked(model,iv,regime,K,c,horizon,base,tol):
    from time import perf_counter
    start=perf_counter()
    tab,contexts=build(model,iv,regime,K,c,horizon,base)
    elapsed=perf_counter()-start
    ref,_=build(model,iv,regime,K,c,horizon,base,True)
    err=abs(tab-ref)
    check(err.max()<=tol,'ordered and grouped recurrences disagree')
    check(np.min(tab)>=0 and np.all(tab[:,:,:,1]>=tab[:,:,:,0]) and
          (np.diff(tab,axis=-1)<=0).all(),'nonmonotone raw prices')
    return tab,contexts,dict(seconds=elapsed,verify_seconds=perf_counter()-start-elapsed,
                             bytes=tab.nbytes,compared=tab.size,max_error=float(err.max()))
