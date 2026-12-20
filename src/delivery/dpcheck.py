"""Statewise checks with explicit forward occupancy. No sample-path optimum."""
from itertools import product
from collections import defaultdict
from math import prod
from .oracle import bellman
from .regret import prices,merge,decide,fixed,score
from .bounds import identify
from .io import check

def verify(m,profile):
    T,K,n,c=(profile[k] for k in ('T','K','n','c'))
    prob,g,W,V,opt=bellman(m,profile)
    # Separate construction on ordered draws, aggregated only after probabilities are formed.
    P={}; grouped=defaultdict(float)
    def group(z):
        return (z[0],tuple(z[1].count(k) for k in m['class_order']))
    for l,w in enumerate(m['class_weights']):
        for seq in product(range(4),repeat=n):
            z=(l,''.join(m['class_order'][i] for i in seq))
            P[z]=prod(w[i] for i in seq)
            grouped[group(z)]+=P[z]
    check(set(grouped)==set(prob) and max(abs(grouped[z]-float(prob[z])) for z in prob)<1e-12,'multinomial')
    def trans(l,z):
        return P[z]*(m['stay_probability'] if z[0]==l else 1-m['stay_probability'])
    bands={}; gains={}
    for z in P:
        l,counts=group(z)
        a=[]; b=[]
        for k in z[1]:
            d=m['classes'][k]
            lo,hi,_=identify(d['D'],d['B'][l],d['a'],m['H'])
            x={'q':m['q'],'1-q':1-m['q']}.get(d['cross'],d['cross'])
            # Two equiprobable ranks, with matched/antimatched couplings.
            value=(1-x)*lo+x*hi
            check(abs(value-float(g[l,k]))<1e-12 and lo<=value<=hi,'mean')
            a.append((lo,hi))
            b.append(value)
        bands[z]=a
        gains[z]=b
    curves={}; merged={}
    max9=max8=max17=0
    for t in range(T,0,-1):
        for l in range(2):
            for part in ('lo','true','hi'):
                curves[t,l,part]=tuple(sum(trans(l,z)*merged[t+1,z,part][j] for z in P)
                    if t<T else 0 for j in range(K))
                seq=curves[t,l,part]
                check(all(a>=b-1e-12 for a,b in zip(seq,seq[1:])),'monotonicity')
            for r in range(1,K+1):
                delta=float(W[t,l,r]-W[t,l,r-1])
                max9=max(max9,abs(delta-curves[t,l,'true'][r-1]))
                check(curves[t,l,'lo'][r-1]-1e-10<=delta<=curves[t,l,'hi'][r-1]+1e-10,'eq10')
        for z in P:
            for part in ('lo','true','hi'):
                v=gains[z] if part=='true' else [p[part=='hi'] for p in bands[z]]
                merged[t,z,part]=merge(v,curves[t,z[0],part],c)
            for b in range(K+1):
                max8=max(max8,abs(sum(merged[t,z,'true'][:b])-float(V[t,group(z),b])))
    records=[];overall={};conditional=[]
    for method in ('STATIC','ROBUST','known'):
        policy={}; evaluation={};cap={}
        for t in range(T,0,-1):
            for z in P:
                l,counts=group(z)
                vv=bands[z] if method!='known' else [(x,x) for x in gains[z]]
                for b in range(K+1):
                    u=min(c,b,n)
                    lo,hi=[prices(curves[t,l,'true' if method=='known' else part],b,u)
                           for part in ('lo','hi')]
                    if method=='STATIC':
                        S=fixed(vv,(0,)*u,t==T)[0]
                        R=max(score(vv,p,S)[0] for p in (lo,hi))
                    else:
                        dec=decide(vv,lo,hi,t==T)
                        S,R=dec['S'],dec['R']
                    r=b-len(S)
                    gain=sum(gains[z][i] for i in S)
                    def future(table):
                        return sum(trans(l,y)*table[t+1,y,r] for y in P) if t<T else 0
                    val=gain+future(evaluation)
                    bound=R+future(cap)
                    evaluation[t,z,b]=val
                    cap[t,z,b]=bound
                    gap=float(V[t,group(z),b])-val
                    adv=float(V[t,group(z),b]-W[t,l,r])-gain
                    violation=max(0,adv-R,gap-bound,-gap,-adv)
                    max17=max(max17,violation)
                    check(violation<1e-9 and (method!='known' or abs(gap)<1e-9),'eq17')
                    policy[t,z,b]=dict(method=method,t=t,load=l,order=z[1],counts=counts,b=b,
                        V_star=float(V[t,group(z),b]),optimal_classes=''.join(sorted(z[1])[i] for i in opt[t,group(z),b]),V_merge=sum(merged[t,z,'true'][:b]),
                        W_true=float(W[t,l,b]),lambda_DP=float(W[t,l,b]-W[t,l,b-1]) if b else None,
                        lambda_merge=curves[t,l,'true'][b-1] if b else None,
                        lambda_lo=curves[t,l,'lo'],lambda_hi=curves[t,l,'hi'],p_low=lo,p_high=hi,
                        S=S,immediate=gain,R=R,advantage=adv,V_pi=val,gap=gap,bound=bound,slack=bound-gap)
        # Each possible initial observation separately. Propagate actual policy budgets forward.
        occupancy=defaultdict(float)
        for z in P:
            mass={(z,K):1.}
            init=m['initial_load'][z[0]]*P[z]
            value=rhs=telescope=0.
            for t in range(1,T+1):
                check(abs(sum(mass.values())-1)<1e-10,'state probability')
                nxt=defaultdict(float)
                for (y,b),pr in mass.items():
                    row=policy[t,y,b]
                    occupancy[t,y,b]+=init*pr
                    value+=pr*row['immediate']
                    rhs+=pr*row['R']
                    telescope+=pr*row['advantage']
                    if t<T:
                        for h in P:
                            nxt[h,b-len(row['S'])]+=pr*trans(y[0],h)
                mass=nxt
            row=policy[1,z,K]
            check(max(abs(row['V_pi']-value),abs(rhs-row['bound']),abs(telescope-row['gap']))<1e-9,'forward')
            conditional.append(dict(method=method,load=z[0],order=z[1],counts=group(z)[1],probability=init,
                    optimum=row['V_star'],value=value,loss=telescope,R_sum=rhs,slack=rhs-telescope))
        for key,row in policy.items():
            records.append(dict(**row,occupancy=occupancy[key]))
        overall[method]={name:sum(r['probability']*r[name] for r in conditional if r['method']==method)
                         for name in ('optimum','value','loss','R_sum','slack')}
    check(max(max8,max9,max17)<1e-9,'identity error')
    return records,conditional,dict(count_states=len(prob)*T*(K+1),states=len(P)*T*(K+1),positive_budget=len(P)*T*K,initial=len(P),
         eq8_error=max8,eq9_error=max9,eq17_violation=max17,policies=overall)
