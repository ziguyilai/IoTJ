"""Policies consume only immutable views and a precommitted random ordering."""
import numpy as np
from .model import PublicClass,State
from .risk import width,DECISION_TOLERANCE

METHODS=("E_RANDOM","E_LATE","E_SYM","E_END","A_LATE","A_END","W_LATE")


def _widest(state,available):
    widths=[float(hi-lo) for lo,hi in state.bounds]
    widest=max(widths[c] for c in available)
    tied=[c for c in available if widths[c]>=widest-DECISION_TOLERANCE]
    return min(tied,key=lambda c:(len(state.classes[c].replies),c))


def select_batch(state,method,batch,cursor,pair,permutations=None):
    category,order=method.split('_')
    available=[c for c,x in enumerate(state.classes) if len(x.ids)>=batch]
    if not available:
        raise ValueError("no complete batch available")
    reason=''
    if category=='E':
        c=min(available,key=lambda x:(x-cursor)%len(state.classes))
    elif category=='W':
        c=_widest(state,available)
    elif category=='A':
        diff=set(pair[0])^set(pair[1])
        candidates=[i for i in available if i in diff]
        if not candidates:
            c=_widest(state,available)
            reason='no_open_symmetric_difference'
        elif all(state.bounds[i][1]-state.bounds[i][0]<=DECISION_TOLERANCE for i in candidates):
            c=_widest(state,available)
            reason='symmetric_difference_width_at_most_tolerance'
        else:
            c=_widest(state,candidates)
    else:
        raise ValueError(method)
    x=state.classes[c]
    m=len(x.ids)
    meta={}
    if order=='RANDOM':
        unseen=set(x.ids)
        chosen=tuple(i for i in permutations[c] if i in unseen)[:batch]
    elif order=='LATE':
        chosen=x.ids[m-batch:]
    elif order=='SYM':
        remaining=list(x.ids)
        chosen=tuple(remaining.pop(0 if (len(x.replies)+i)%2==0 else -1) for i in range(batch))
    elif order=='END':
        sizes=[width(np.array(x.d),np.array(x.b[j:m-(batch-j)]),100) for j in range(batch+1)]
        j=next(i for i,v in enumerate(sizes) if v<=min(sizes)+DECISION_TOLERANCE)
        chosen=x.ids[:j]+x.ids[m-(batch-j):]
        meta=dict(candidate_widths=sizes,early_count=j)
    else:
        raise ValueError(method)
    if len(chosen)!=batch:
        raise ValueError("incomplete batch")
    return c,chosen,reason,meta
