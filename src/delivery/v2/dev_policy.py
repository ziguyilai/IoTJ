"""Policy inputs: frozen training summaries, immutable public view and fitted tables."""
from time import perf_counter_ns
from delivery.regret import decide
from .common import check
from .exact import Exact


class Rule:
    def __init__(self,method,selector,stats,curve,contexts,T,c):
        self.method=method
        self.selector=selector
        self.stats=stats
        self.curve=curve
        self.lookup={v:i for i,v in enumerate(contexts)}
        self.T,self.c=T,c

    def pair(self,v):
        index=self.lookup[() if self.method=='BASE' else v.plan]
        return self.curve[min(self.T-v.t,len(self.curve)-1),v.load,index]

    def act(self,v):
        ids=[i for i,_,_ in v.items]
        u=min(len(ids),self.c,v.b)
        if self.method=='PASS':
            return (),None
        if self.method=='NOW':
            ranked=sorted((-self.stats[v.load,k]['now'],i) for i,k,_ in v.items)
            return tuple(sorted(i for neg,i in ranked[:u] if neg<0)),None
        bands=[self.stats[v.load,k]['interval'] for _,k,_ in v.items]
        groups=[k for _,k,_ in v.items] if self.selector=='exact_group' else ids
        if self.method=='STATIC':
            lo=hi=[0.]*u
        else:
            lo,hi=self.pair(v)[:,v.b-u:v.b][:,::-1].tolist()
        inputs=ids,groups,bands,v.b,self.c,lo,hi,v.t==self.T
        if self.selector=='legacy_three_item':
            old=decide(bands,lo,hi,v.t==self.T)
            return tuple(ids[j] for j in old['S']),(inputs,None)
        solution=Exact(*inputs)
        return solution.choice,(inputs,solution)


def timed(rule,v):
    start=perf_counter_ns()
    ids,details=rule.act(v)
    legal=(len(ids)==len(set(ids))<=min(v.b,rule.c,len(v.items)) and
           set(ids)<={i for i,_,_ in v.items})
    elapsed=(perf_counter_ns()-start)/1e6
    return ids,details,legal,elapsed


def execute(ids,legal,ms,limit):
    late=limit is not None and ms>limit
    return (() if late or not legal else ids),int(late)


def diagnostics(ids,details):
    if details is None:
        return {}
    args,sol=details
    # For the legacy policy, compute the reference only after the timer stops.
    if sol is None:
        sol=Exact(*args)
    ends,(q,e)=sol.action(ids)
    return dict(item_bounds=args[2],p_low=args[5],p_high=args[6],action_ids=ids,
                challenger_ids=q,R_chosen=max(ends),R_star=sol.minimum,tie_count=len(sol.ties),
                second_gap=sol.gap if sol.gap is not None else 'inf',endpoint=e,
                stability_bound='NA',bound_source='training empirical, no calibration')
