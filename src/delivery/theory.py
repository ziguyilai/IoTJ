"""S2 deterministic examples and complete predeclared enumeration domains."""
from itertools import combinations_with_replacement as multisets,product
from math import isfinite
from .io import BASE,read,check
from .bounds import identify
from .regret import fixed,score,decide,merge,prices
from .oracle import actions,exhaustive,coupling
from .evaluation import write

TOL=1e-9

def cases():
    return [c for c in read(BASE/'fixtures/acceptance.json')['cases'] if c['stage']=='S2']

def error(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),'keys')
        return max((error(a[k],b[k]) for k in a),default=0)
    if isinstance(a,(tuple,list)):
        return max((error(x,y) for x,y in zip(a,b,strict=True)),default=0)
    if isinstance(a,str):
        check(a==b,'action mismatch')
        return 0
    check(isfinite(b),'not finite')
    return abs(a-b)

def example(case):
    tag,d=case['id'],case['input']
    if tag in ('F10','F11'):
        lo,hi,ind=identify(d['D'],d['B'],d['a'],d['H'])
        out=dict(lower=lo,upper=hi)
        if tag=='F10':
            s,c=coupling(d['D'],d['B'],d['a'])
            out.update(independent=ind,synchronous=s,crossed=c)
        return out
    if tag=='F12':
        x,y=d['current_means'],d['future_marginals']
        top=merge(x,y,d['c'])
        p=prices(y,d['b'],min(d['c'],len(x),d['b']))
        s,_=fixed([(a,a) for a in x],p)
        return dict(top_vector=top,optimal_q=len(s),value=sum(top[:d['b']]))
    if tag=='F16':
        g=d['current_deterministic_gain']
        lam=sum(gain*pr for gain,pr in d['next_gain_distribution'])
        s,_=fixed([(g,g)],(lam,))
        val=g if s else lam
        return dict(lambda_1=lam,V1=val,optimal_first_q=len(s),myopic_value=g,myopic_gap=val-g)
    names=list(d['intervals'])
    v=list(d['intervals'].values())
    lo,hi=d['p_low'],d['p_high']
    ans=decide(v,lo,hi,d['terminal'])
    out=dict(selected=[names[i] for i in ans['S']],R=ans['R'])
    brute=exhaustive(v,[lo,hi])
    check(abs(ans['R']-brute[ans['S']])<=TOL,'reference')
    if 'R_by_set' in case['expect']:
        out['R_by_set']={''.join(names[i] for i in s) or 'empty':
                         max(score(v,p,s)[0] for p in [lo,hi]) for s in brute}
    if tag=='F14':
        out.update(midpoint_optimum=ans['mid'],halfwidth_bound=ans['half'])
    return out

def f17(d,path):
    rows=[];count=0;different=0
    for D,B,a in product(multisets(range(1,5),4),multisets(range(1,5),4),d['a']):
        lo,hi,_=identify(D,B,a,4)
        values=list(coupling(D,B,a))
        count+=len(values)
        different+=min(values)!=max(values)
        rows.append(dict(D=D,B=B,a=a,lower=lo,upper=hi,minimum=min(values),maximum=max(values),
                         by_permutation=values))
        check((lo,hi)==(min(values),max(values)),str(rows[-1]))
    write(path/'F17.csv',rows)
    return dict(groups=len(rows),pairings=count,nontrivial_groups=different)

def f18(d,path):
    rows=[];zero=0
    k=d['exactly_k']
    for v in product(multisets(d['allowed_endpoints'],2),repeat=d['n']):
        ref=exhaustive(v,[()],exact=k)
        opt,r=fixed(v,(),exact=k)
        check(r==min(ref.values())==ref[opt],str(v))
        for s,true in ref.items():
            val,q=score(v,(),s,exact=k)
            separated=min(v[i][0] for i in s)>=max(x[1] for i,x in enumerate(v) if i not in s)
            check(val==true and (val==0)==separated,str((v,s)))
            zero+=true==0
            rows.append(dict(intervals=v,S=s,Q=q,R=val,brute=true,separated=separated,optimal=opt))
    write(path/'F18.csv',rows)
    return dict(interval_set_combinations=len(rows),zero_regret=zero)

def grid(path):
    rows=[];detail=[];maxerr=0
    for n in range(5):
        for c,b,v in product(range(3),range(4),product(((0,0),(0,1),(1,2)),repeat=n)):
            u=min(n,b,c)
            low=(0,)*u
            high=(1,2)[:u]
            mid=tuple(x/2 for x in high)
            curves=[p for p in product(*[tuple(sorted({0,x/2,x})) for x in high])
                    if all(a<=b for a,b in zip(p,p[1:]))]
            # All actions, including reserve-all. Cross prices as well as whole-vector endpoints.
            brute=exhaustive(v,curves)
            ref=[exhaustive(v,[p]) for p in (low,mid,high)]
            sol=decide(v,low,high)
            for j,p in enumerate((low,mid,high)):
                s,val=fixed(v,p)
                check(val==min(ref[j].values())==ref[j][s],str((v,p,s)))
            opts=sol['sets']
            check(brute[sol['S']]==min(brute[s] for s in opts),'three candidate recheck')
            for s,worst in brute.items():
                vals=[score(v,p,s)[0] for p in (low,mid,high)]
                err=max(abs(worst-max(vals[0],vals[-1])),max(abs(x-y[s]) for x,y in zip(vals,ref)))
                maxerr=max(maxerr,err)
                check(err<=TOL,str((v,c,b,s)))
                detail.append(dict(grid_id=len(rows)+1,S=s,R_low=vals[0],R_mid=vals[1],R_high=vals[2],
                                   R_brute=worst,price_cases=len(curves),error=err))
            star=min(brute.values())
            check(sol['mid']<=star<=sol['R']<=sol['mid']+sol['half'],str((v,sol)))
            rows.append(dict(grid_id=len(rows)+1,n=n,c=c,b=b,u=u,v=v,low=low,high=high,
                             **sol,R_star=star,gap=sol['R']-star,slack=sol['mid']+sol['half']-sol['R']))
    write(path/'grid.csv',rows)
    write(path/'grid_actions.csv',detail)
    return dict(configs=len(rows),nonempty=sum(r['u']>0 for r in rows),actions=len(detail),
                fixed_checks=3*len(rows),max_error=maxerr,misses=sum(r['gap']>TOL for r in rows),
                max_gap=max(r['gap'] for r in rows),min_slack=min(r['slack'] for r in rows))

def diagnostics():
    v=[(2,2)]*2
    lo,hi=(0,0),(5,5)
    d=decide(v,lo,hi)
    brute=exhaustive(v,[lo,hi])
    check(d['R']==4 and min(brute.values())==3,'miss')
    result={'two_items':dict(**d,by_count={len(s):val for s,val in brute.items()})}
    for labels,v in [('CAAB',[(2.5,2.5),(0,2),(0,2),(.5,.5)]),('AAAA',[(0,2)]*4)]:
        iid=exhaustive(v,[()],exact=2)
        coupled=exhaustive(v,[()],exact=2,labels=labels)
        pick,r=fixed(v,(),exact=2)
        best=min(coupled,key=coupled.get)
        q=score(v,(),pick,exact=2)[1]
        width=sum(v[i][1]-v[i][0] for i in set(pick)^set(q))
        result[labels]=dict(box_pick=pick,box_R=r,challenger=q,shared_pick=best,shared_R=coupled[best],
                            width=width,values=[[s,iid[s],coupled[s]] for s in iid])
    return result
