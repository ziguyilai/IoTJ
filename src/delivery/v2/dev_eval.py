"""Independent per-policy trajectories. Ground truth is used only in the evaluator."""
from collections import Counter
from itertools import product
from time import perf_counter
import numpy as np
from .common import check, table, dump
from .dynamic import observe, settle, fingerprint, dist
from .dev_policy import timed,execute,diagnostics
from .truth import expected_gain
from .planner import build


def true_table(m,regime):
    L=m['stay_probability']
    M=m['m']+1
    P=np.array([np.eye(M)*r+(1-r)/M for r in m['rho']])
    lines=np.array([[[list(map(float,dist(m,l,s/m['m']))) for s in range(M)]
                    for l in (0,1)] for _ in range(m['J'])])
    model=dict(load=np.array([[L,1-L],[1-L,L]]),plan=P,line=lines)
    g=np.array([[[float(expected_gain(m,l,k))]*2 for k in 'ABCD'] for l in (0,1)])
    tab,contexts=build(model,g,regime,m['K'],m['c'],m['T'])
    return {p:tab[:,:,j,0] for j,p in enumerate(contexts)}


def coverage(rule,truth,visits,folder):
    data=[]
    agg=Counter()
    for (t,l,s),balances in sorted(visits.items()):
        class Context:
            pass
        v=Context()
        v.t,v.load,v.plan=t,l,s
        pair=rule.pair(v)
        steps=rule.T-t
        for j,(lo,hi,x) in enumerate(zip(*pair,truth[s][steps,l]),1):
            structural=j>steps*rule.c
            check(not structural or x==lo==hi==0,'structural zero')
            ok=lo-1e-9<=x<=hi+1e-9
            total=sum(balances.values())
            read=sum(n for b,n in balances.items() if b>=j>b-rule.c)
            for key,den in [('all',total),('structural',total if structural else 0),
                            ('positive',total if x>0 else 0),('read',read),
                            ('read_positive',read if x>0 else 0)]:
                agg[key]+=den
                agg[key+'_covered']+=den*int(ok)
            data.append(dict(t=t,l=steps,load=l,plan=s,r=j,endpoint='band',reference_type='true_mean_DP',
                prediction=[float(lo),float(hi)],reference=x,read_flag=int(read>0),read_count=read,
                visits=total,structural_zero=int(structural),covered=int(ok),width=hi-lo,
                full_width=int(lo==0 and hi==10),n_calibration=0,error_bound='NA'))
    table(folder/'coverage.csv',data)
    return dict(agg)


def play(rule,m,regime,mode,validation,test,hashes,folder,truth,limit):
    folder.mkdir(parents=True)
    K,T,c=m['K'],m['T'],m['c']
    for i in range(50):
        timed(rule,observe(validation[i//T],i%T+1,K,regime))
    visits={}
    shifts=[]
    slots=[]
    requests=[]
    decisions=[]
    times=[]
    tol=1e-9
    start=perf_counter()
    for shift,(trace,h) in enumerate(zip(test,hashes,strict=True),1):
        base=wait=calls=late=illegal=0
        b=K
        exhausted='NA'
        for t,event in enumerate(trace.events,1):
            v=observe(trace,t,b,regime)
            ids,details,legal,ms=timed(rule,v)
            times.append(ms)
            executed,timeout=execute(ids,legal,ms,limit if mode=='limited' else None)
            after,elapsed=settle(m,event,b,executed)
            u=min(b,len(v.items),c)
            visits.setdefault((t,v.load,v.plan),Counter())[b]+=1
            if after==0 and b:
                exhausted=t
            late+=timeout
            illegal+=not legal
            calls+=len(executed)
            wait+=elapsed
            slot_total=0
            for x in event.requests:
                D,B=min(m['H'],x.ready),min(m['H'],x.normal)
                w0=max(B-D,0)
                w1=max(min(B,x.a)-D,0)
                sel=x.line in executed
                w=w1 if sel else w0
                base+=w0
                slot_total+=w
                requests.append(dict(shift_id=shift,t=t,request_id=x.line,line=x.line,load=event.load,
                   class_id=x.kind,a=x.a,D=D,B=B,w0=w0,w1=w1,selected=int(sel),wait=w,
                   saving_realized=w0-w,extra_bytes=int(sel)*m['bytes_per_pull']))
            check(slot_total==elapsed and after==b-len(executed),'accounting')
            slots.append(dict(shift_id=shift,t=t,trace_hash=h,visible_plan_version=v.plan_version,
                visible_plan=v.plan,disclosure='before' if regime=='F' else 'after',view_hash=fingerprint(v),
                load=v.load,b_before=b,u=u,proposed_ids=ids,executed_ids=executed,b_after=after,
                elapsed_ms=ms,timeout=timeout,invalid=int(not legal),wait_total=elapsed))
            if details:
                decisions.append(dict(shift_id=shift,t=t,**diagnostics(ids,details)))
            b=after
        check(calls+b==K and base>=wait,'shift')
        shifts.append(dict(shift_id=shift,trace_hash=h,passive_total=base,wait_total=wait,
            saved_total=base-wait,calls=calls,unused=b,exhaustion_t=exhausted,
            timeout_count=late,violation_count=illegal))
    wall=perf_counter()-start
    for name,rows in [('requests',requests),('slots',slots),('shifts',shifts),('decisions',decisions)]:
        if rows:
            table(folder/(name+'.csv'),rows)
    meta={}
    if rule.curve is not None:
        meta=coverage(rule,truth,visits,folder)
        check(meta['read']==sum(s['u'] for s in slots),'read count')
    waits=np.array([s['wait_total'] for s in shifts])
    metrics=dict(n=len(waits),mean=float(waits.mean()),total=int(waits.sum()),
        passive=sum(s['passive_total'] for s in shifts),calls=sum(s['calls'] for s in shifts),
        timeouts=sum(s['timeout'] for s in slots),invalid=sum(s['invalid'] for s in slots),
        n_slots=len(slots),eligible=sum(s['u']>0 for s in slots),seconds=wall,
        decision_ms=sum(times),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
        max_ms=max(times),misses=sum(r['R_chosen']-r['R_star']>tol for r in decisions) if decisions else 'NA')
    dump(folder/'metrics.json',dict(**metrics,coverage=meta))
    return waits,metrics,meta
