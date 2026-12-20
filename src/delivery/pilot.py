"""E02 policy boundary, timers and per-request accounting."""
import time
import numpy as np
import torch as th
from .simulator import observe,Action,legal,step
from .regret import prices,decide,score
from .planning import features,LOAD
from .baselines import now
from .io import check
from .evaluation import write

class Policy:
    def __init__(self,name,H,stats=None,net=None,curves=None,now_table=None):
        self.name,self.H=name,H
        self.net,self.curves,self.now_table=net,curves,now_table
        if name in ('PASS','NOW'):
            self.stats=None
        elif name=='PPO':
            self.stats={k:{f:x[f] for f in ('mean_d','mean_b','missing')} for k,x in stats.items()}
        else:
            self.stats=stats

    def __call__(self,v):
        if self.name=='PASS':
            return (),None
        if self.name=='NOW':
            return now(v,self.now_table),None
        u=min(v.c,v.b,len(v.items))
        if self.net is not None:
            x,z=features(v,self.stats,self.H,self.name!='PPO')
            args=th.tensor([x]),th.tensor([z])
            if self.name.startswith('PPO'):
                seq=self.net(*args,th.tensor([v.b]),v.K)[0][0].tolist()
                return tuple(v.items[j-1].id for j in seq if j>0),None
            pair=self.net(*args)[0].tolist()
        elif self.name=='STATIC':
            pair=[[0]*v.K]*2
        else:
            pair=self.curves[min(v.T-v.t,len(self.curves)-1),LOAD.index(v.load)].tolist()
        intervals=[self.stats[v.load,x.cls]['interval'] for x in v.items]
        low,high=[prices(curve,v.b,u) for curve in pair]
        result=decide(intervals,low,high,v.t==v.T)
        ids=tuple(v.items[i].id for i in result['S'])
        return ids,(intervals,pair,low,high,result)

def timed(policy,s,prof,b):
    view=observe(s,prof['T'],prof['c'],b,prof['K'])
    start=time.perf_counter_ns()
    ids,diag=policy(view)
    a=Action(s.t,ids,shift=s.shift)
    legal(s,b,prof['c'],a)
    return a,diag,(time.perf_counter_ns()-start)/1e6

def enforce(a,ms,limit):
    if limit is not None and ms>limit:
        return Action(a.t,(),shift=a.shift),True
    return a,False

@th.inference_mode()
def evaluate(policy,data,prof,H,cmp,unit,root,run,path,mode,hashes):
    K,c=prof['K'],prof['c']
    limited=mode=='limited'
    limit=cmp['online_time_limit_ms'] if limited else None
    dest=path/mode
    dest.mkdir()
    warm=[s for tr in data['validation'] for s in tr]
    first=timed(policy,warm[0],prof,K)[2]
    for i in range(cmp['warmup_slots']):
        timed(policy,warm[i%len(warm)],prof,K)
    req=[];slots=[];shifts=[];diag=[]
    for tr,trace_hash in zip(data['test'],hashes,strict=True):
        key=dict(run_id=run,root=root,split='test',shift_id=tr[0].shift,timing_mode=mode)
        b=K
        total=base=timeout=0
        for s in tr:
            a,info,ms=timed(policy,s,prof,b)
            chosen,over=enforce(a,ms,limit)
            timeout+=over
            res=step(s,b,c,chosen,H)
            for x,(i,selected,w0,w1,w,saved) in zip(s.items,res.rows,strict=True):
                req.append(dict(**key,t=s.t,request_id=x.id,load=s.load,class_id=x.cls,a=x.a,
                    D_clipped=min(H,x.D),B_clipped=min(H,x.B),selected=int(selected),w0=w0,w1=w1,
                    wait=w,saving_realized=saved,extra_bytes=unit*int(selected)))
                total+=w
                base+=w0
            slots.append(dict(**key,t=s.t,n=len(s.items),c=c,b_before=b,u=res.u,
                proposed_ids=sorted(a.ids),executed_ids=sorted(chosen.ids),b_after=res.balance,
                ordered_proposal=a.ids,wait_total=sum(r[4] for r in res.rows),elapsed_ms=ms,
                timeout=int(over),invalid=0,trace_hash=trace_hash))
            if info:
                v,pair,low,high,d=info
                rr=d['R'] if not over else max(score(v,y,())[0] for y in (low,high))
                diag.append(dict(**key,t=s.t,item_bounds=v,p_low=low,p_high=high,curves=pair,
                    three_sets=[[i+1 for i in ss] for ss in d['sets']],R_low=d['R_low'],R_high=d['R_high'],
                    R_mid_min=d['mid'],halfwidth=d['half'],R_chosen=d['R'],R_executed=rr,
                    challenger_ids=[i+1 for i in d['Q']],R_star=None,load=s.load))
            b=res.balance
        shifts.append(dict(**key,trace_hash=trace_hash,request_count=sum(len(s.items) for s in tr),
            passive_total=base,wait_total=total,saved_total=base-total,calls=K-b,extra_bytes=(K-b)*unit,
            unused=b,timeout_count=timeout,violation_count=0))
    for f,items in [('requests',req),('slots',slots),('shifts',shifts),('decisions',diag)]:
        if items:
            write(dest/(f+'.csv'),items)
    calls=sum(x['calls'] for x in shifts)
    W=[s['wait_total'] for s in shifts]
    median,p95,p99=np.percentile([s['elapsed_ms'] for s in slots],[50,95,99])
    return dict(run_id=run,method=policy.name,root=root,timing_mode=mode,n=len(W),total=sum(W),
        mean=float(np.mean(W)),saving=float(np.mean([s['saved_total'] for s in shifts])),
        p95=int(np.quantile([x['wait'] for x in req],.95,method='inverted_cdf')),
        calls=calls,utilization=calls/(len(W)*K),extra_bytes=calls*unit,violations=0,
        timeouts=sum(s['timeout_count'] for s in shifts),timed_slots=len(slots),
        first_call_ms=first,median_ms=median,p95_ms=p95,p99_ms=p99)
