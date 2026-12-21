"""Analytical controls. No development or formal root is accessed."""
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product

import numpy as np

from .common import check
from .dynamic import fingerprint, observe, settle, synthesize, uniforms
from .truth import Truth


def view_probe(m,random):
    # Fixed quantiles, not a sampled test set. Two versions differ in hidden fields.
    check(m['q']==.75 and m['beta']==.5,'A11 disclosure probe')
    draws,streams=uniforms(m,random,0,0,'train',1)
    for a in draws.values():
        a.fill(.01)
    draws['classes'][0,1,0]=.55
    first=next(synthesize(m,draws))
    draws['plan_redraw'][0,0,0]=.99
    draws['rank'].fill(.99)
    draws['cross'].fill(.99)
    hidden=next(synthesize(dict(m,q=.25),draws))
    check(first.events[0].published!=hidden.events[0].published,'plan mutation')
    check(first.events[1].requests!=hidden.events[1].requests,'future mutation')
    d=Truth(m,'D')
    f=Truth(m,'F')
    old=observe(first,1,1,'D')
    new=observe(hidden,1,1,'D')
    check(old==new and d.choose(old)==d.choose(new),'hidden fields leaked')
    # Isolate the plan change and verify a visible signal really can change the action.
    swap=replace(first,events=(replace(first.events[0],published=(1,)),first.events[1]))
    check(observe(swap,1,1,'D')==old,'current plan reached D')
    check(observe(swap,2,1,'D').plan==(1,) and observe(first,2,1,'D').plan==(0,),'lag')
    check(f.choose(observe(first,1,1,'F'))==(1,) and f.choose(observe(swap,1,1,'F'))==(),
          'positive control')
    # Keep the true-law table fixed. Only the unobserved paired durations vary.
    draws['plan_redraw'][0,0,0]=.01
    for stream in ('rank','cross'):
        draws[stream].fill(.01)
    qswap=next(synthesize(dict(m,q=.25),dict(draws,cross=np.full((1,2,1),.5))))
    qbase=next(synthesize(m,dict(draws,cross=np.full((1,2,1),.5))))
    check(qswap.events[0].requests!=qbase.events[0].requests,'pair mutation')
    events=[]
    for regime,model in [('F',f),('D',d)]:
        for t in (1,2):
            a=observe(qswap,t,1,regime)
            b=observe(qbase,t,1,regime)
            check(a==b and model.choose(a)==model.choose(b),'hidden q leak')
        for name,trace in [('baseline',first),('mutated',hidden),('plan_only',swap)]:
            balance=m['K']
            for t,e in enumerate(trace.events,1):
                v=observe(trace,t,balance,regime)
                chosen=model.choose(v)
                balance,wait=settle(m,e,balance,chosen)
                events.append(dict(case=name,regime=regime,t=t,trace_hash=fingerprint(trace),
                      view_hash=fingerprint(v),load=v.load,items=v.items,visible_plan_version=v.plan_version,
                      plan=v.plan,b_before=v.b,action=chosen,b_after=balance,wait=wait))
    for a,b in zip(events[:6],events[6:],strict=True):
        check(a['trace_hash']==b['trace_hash'],'paired trace')
    check(events[1]['b_before']==0 and events[7]['b_before']==1,'shared budget')
    return events,streams


def cross_tables(base):
    # Extra small non-degenerate case: two lines, heterogeneous retention,
    # a binding decision, and a deliberately over-capacity fourth unit.
    rows=[]
    for beta in (0,.5,1):
        m=dict(base,T=3,J=2,m=1,c=1,K=4,rho=[.2,.9],beta=beta,q=.75)
        for r in 'FD':
            conv,ordered=Truth(m,r),Truth(m,r,ordered=True)
            for t,l,v in product((1,2,3),(0,1),product((0,1),repeat=2)):
                a=conv.future(t,l,v)
                b=ordered.future(t,l,v)
                check(a==b,'ordered Bellman mismatch')
                rows.append(dict(beta=beta,regime=r,t=t,load=l,plan=v,
                    convolution=list(map(str,a)),ordered=list(map(str,b)),passed=a==b))
    return rows

def bridge(m):
    """Drive every positive A11 event through the generator with interior quantiles.
    Products are exact integration weights, never empirical frequencies.
    """
    from collections import defaultdict
    from .dynamic import dist, crossing, rat

    def marks(l,s):
        lo=Q(0)
        for k,p in zip('ABCD',dist(m,l,s)):
            r=crossing(m,k)
            for rank,flip in product((0,1),repeat=2):
                weight=p*(r if flip else 1-r)/2
                if weight:
                    yield k,rank,flip,float(lo+p/2),float(r/2 if flip else (1+r)/2),weight
            lo+=p

    options={(l,s):tuple(marks(l,s)) for l,s in product(range(2),repeat=2)}
    drivers=[]
    labels=[]
    weights=[]
    def mid(x):
        return .75 if x else .25
    for l,n,s0,s1,s2 in product(range(2),repeat=5):
        change=n!=l
        for a,b in product(options[l,s0],options[n,s1]):
            drivers.append(([mid(l),.95 if change else .1],[mid(s0)],[mid(s1),mid(s2)],
                            [a[3],b[3]],[mid(a[1]),mid(b[1])],[a[4],b[4]]))
            labels.append(((l,n),(s0,s1,s2),[a,b]))
            weights.append((Q(3,20) if change else Q(17,20))*a[5]*b[5]/16)
    check(sum(weights)==1 and len(weights)==8192,'driver mass')
    draws={k:np.array(x) for k,x in zip(('load','plan_initial','plan_redraw','classes','rank','cross'),
                                       zip(*drivers))}
    for k in ('plan_redraw','classes','rank','cross'):
        draws[k]=draws[k][:,:,None]
    draws['plan_keep']=np.zeros((len(weights),2,1))
    laws={r:Truth(m,r) for r in 'FD'}
    totals=defaultdict(Q)
    grouped=defaultdict(lambda:[Q(0)]*4)
    for trace,weight,(loads,signals,pair) in zip(synthesize(m,draws),weights,labels,strict=True):
        check(trace.initial==(signals[0],),'initial')
        passive=0
        for t,e in enumerate(trace.events):
            k,rank,flip=pair[t][:3]
            x=e.requests[0]
            spec=m['classes'][k]
            check(e.load==loads[t] and e.published==(signals[t+1],) and not e.retained[0],
                  'plan timing')
            check((x.kind,x.ready,x.normal)==(k,spec['D'][rank],spec['B'][e.load][rank^flip]),
                  'generated request')
            passive+=settle(m,e,0,())[1]
        key=loads[0],signals[0],pair[0][0],signals[1]
        group=grouped[key]
        group[0]+=weight
        group[1]+=weight*passive
        totals['passive']+=weight*passive
        for j,(r,law) in enumerate(laws.items(),2):
            b=m['K']
            for t,e in enumerate(trace.events,1):
                v=observe(trace,t,b,r)
                b,elapsed=settle(m,e,b,law.choose(v))
                totals[r]+=weight*elapsed
                group[j]+=weight*elapsed
            check(b==0,'terminal balance')
    rows=[dict(load=l,s0=s,kind=k,s1=v,mass=str(a),passive=str(p/a),wait_F=str(f/a),
               wait_D=str(d/a)) for (l,s,k,v),(a,p,f,d) in sorted(grouped.items())]
    return totals,rows
