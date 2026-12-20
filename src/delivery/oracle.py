"""Independent references. No imports of simulator, bounds, threshold or merge functions."""
from itertools import combinations,product
from math import factorial,prod
from fractions import Fraction as F

def actions(n,u,exact=None):
    return [s for k in (range(u+1) if exact is None else [exact])
            for s in combinations(range(n),k)]

def exhaustive(v,costs,exact=None,labels=None):
    """Enumerate gain corners, price curves, action and challenger in net-value space."""
    n=len(v)
    feasible=actions(n,len(costs[0]),exact)
    labels=list(range(n)) if labels is None else list(labels)
    support=dict(zip(labels,v,strict=True))
    assert all(support[k]==pair for k,pair in zip(labels,v))
    worst={s:0 for s in feasible}
    for corner in product(*support.values()):
        g=dict(zip(support,corner))
        rewards=[sum(g[labels[i]] for i in s) for s in feasible]
        for p in costs:
            net=[r-sum(p[:len(s)]) for r,s in zip(rewards,feasible)]
            for s,x in zip(feasible,net):
                worst[s]=max(worst[s],max(y-x for y in net))
    return worst

def coupling(D,B,a):
    from itertools import permutations
    for indices in permutations(range(len(B))):
        yield sum(max(B[i]-d,0)-max(min(a,B[i])-d,0) for d,i in zip(D,indices))/len(D)

def states(m,n):
    prob={}
    for l,w in enumerate(m['class_weights']):
        for c in product(range(n+1),repeat=len(w)):
            if sum(c)!=n:
                continue
            mult=factorial(n)//prod(factorial(x) for x in c)
            prob[l,c]=mult*prod(F(str(x))**y for x,y in zip(w,c))
        assert sum(p for (j,_),p in prob.items() if j==l)==1
    return prob

def means(m):
    out={}
    for l in range(2):
        for k,d in m['classes'].items():
            p=F(str(m['q']))
            x={'q':p,'1-q':1-p}.get(d['cross'],F(1,2))
            total=F(0)
            for r in (0,1):
                for offset,pr in enumerate([1-x,x]):
                    a=min(m['H'],d['a'])
                    D=min(m['H'],d['D'][r])
                    B=min(m['H'],d['B'][l][r^offset])
                    total+=pr*(max(0,B-D)-max(0,min(a,B)-D))/2
            out[l,k]=total
    return out

def bellman(m,profile):
    """Full Eq.8 using exact rational probabilities. No sorted gains or shadow prices."""
    prob=states(m,profile['n'])
    gain=means(m)
    stay=F(str(m['stay_probability']))
    values={};W={};best={}
    for t in range(profile['T'],0,-1):
        for b in range(profile['K']+1):
            for l in range(2):
                W[t,l,b]=sum((stay if j==l else 1-stay)*q*values[t+1,(j,c),b]
                           for (j,c),q in prob.items()) if t<profile['T'] else F(0)
            for z in prob:
                l,c=z
                g=[gain[l,k] for k,x in zip(m['class_order'],c) for _ in range(x)]
                net={s:sum(g[i] for i in s)+W[t,l,b-len(s)] for s in actions(len(g),min(profile['c'],b))}
                best[t,z,b]=max(net,key=net.get)
                values[t,z,b]=max(net.values())
    return prob,gain,W,values,best
