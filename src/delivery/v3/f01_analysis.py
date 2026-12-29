"""Frozen F01 paired analysis. One row per scenario and historical repeat."""
from itertools import product
from math import sqrt
from statistics import mean,stdev
import numpy as np
from scipy.stats import t

SCENARIOS=('smooth','delay','separated','reversal')
REPS=250
MODES=('query_at_stop','wait_after_stop','wait_at_120')


def interval(delta):
    if len(delta)<2:
        raise ValueError("at least two paired values required")
    n=len(delta)
    v=mean(delta)
    margin=t.ppf(.975,n-1)*stdev(delta)/sqrt(n)
    return v,v-margin,v+margin


def fail_unless(ok,reason):
    if not ok:
        raise ValueError(reason)


def at_gate(upper,limit):
    return bool(upper < limit)


def index_rows(rows):
    keys=('stage','scenario','rep','method','mode','epsilon_s','budget')
    index={tuple(str(r[k]) for k in keys):r for r in rows}
    fail_unless(len(index)==len(rows)==87000,'missing or duplicate formal results')
    fail_unless(all(r['stage']=='F01' and str(r['seed'])=='28122028' and r['status']=='ok'
                    for r in rows),'mixed run identity or failed outcomes')
    return index


def build(rows):
    index=index_rows(rows)
    deltas=[]
    paired=[]
    examples=[]
    def get(sc,rep,m,stop):
        return index['F01',sc,str(rep),m,'stop' if stop else 'fixed','0.1' if stop else '',
                     '' if stop else '120']
    def d(x,y,k):
        return float(x[k])-float(y[k])
    for sc in SCENARIOS:
        examples_by_case=[]
        start=len(paired)
        for rep in range(REPS):
            cand,base=[get(sc,rep,m,True) for m in ('A_LATE','E_LATE')]
            cf,bf=[get(sc,rep,m,False) for m in ('A_LATE','E_LATE')]
            n,m=int(cand['queries']),int(base['queries'])
            fail_unless(all(float(z['bound_s'])<=.1 and int(z['queries'])%30==0 and
                            0<=int(z['queries'])<=600 for z in (cand,base)),
                        'exception to frozen stop certificate')
            fail_unless(int(cf['queries'])==int(bf['queries'])==120,'incorrect fixed budget')
            paired.append(dict(scenario=sc,rep=rep,candidate_queries=n,reference_queries=m,
                query_at_stop=n-m,wait_after_stop=d(cand,base,'future_wait_s'),
                wait_at_120=d(cf,bf,'future_wait_s'),
                candidate_stop_wait_s=float(cand['future_wait_s']),reference_stop_wait_s=float(base['future_wait_s']),
                candidate_stop_bound_s=float(cand['bound_s']),reference_stop_bound_s=float(base['bound_s']),
                candidate_stop_choice=cand['choice'],reference_stop_choice=base['choice'],
                candidate_hist_loss_s=float(cand['historical_loss_s']),reference_hist_loss_s=float(base['historical_loss_s']),
                candidate_future_oracle_gap_s=float(cand['future_loss_s']),reference_future_oracle_gap_s=float(base['future_loss_s'])))
        rec=paired[start:]
        for metric in MODES:
            vals=[p[metric] for p in rec]
            avg,lo,hi=interval(vals)
            primary=sc in ('smooth','delay') and metric!='wait_at_120'
            limit=-30. if metric=='query_at_stop' else .01
            deltas.append(dict(scenario=sc,metric=metric,n=REPS,mean=avg,lo=lo,hi=hi,
                    pass_limit=limit if primary else '',passes=at_gate(hi,limit) if primary else '',
                    below_zero=sum(v<0 for v in vals),equal_zero=sum(v==0 for v in vals),
                    above_zero=sum(v>0 for v in vals),
                    query_saves_at_least_30=sum(v<=-30 for v in vals) if metric=='query_at_stop' else '',
                    wait_increase_above_0p010=sum(v>.01 for v in vals) if metric!='query_at_stop' else '',
                    p95=float(np.percentile(vals,95)),max=max(vals),min=min(vals)))
        for kind,sort_key in (
                ('largest_query_saving',lambda z:(z['query_at_stop'],z['rep'])),
                ('largest_query_increase',lambda z:(-z['query_at_stop'],z['rep'])),
                ('largest_wait_increase_at_stop',lambda z:(-z['wait_after_stop'],z['rep'])),
                ('largest_wait_increase_at_120',lambda z:(-z['wait_at_120'],z['rep']))):
            examples.append(dict(kind=kind,**min(rec,key=sort_key)))
    principal=[p for p in deltas if p['passes']!='']
    fail_unless(len(principal)==4,'four prespecified criteria')
    verdict=dict(passed_all_four=all(p['passes'] for p in principal),passed=sum(p['passes'] for p in principal),total=4)
    return deltas,paired,examples,verdict


def side_comparisons(rows):
    z=index_rows(rows)
    fields=[]
    alternatives=(('A_END','A_LATE'),('E_END','E_LATE'),('A_END','E_LATE'),('R_CV','E_LATE'))
    for sc,(a,b),metric in product(SCENARIOS,alternatives,MODES):
        if a=='R_CV' and metric!='wait_at_120':
            continue
        e,q=('','120') if metric=='wait_at_120' else ('0.1','')
        mode='fixed' if q else 'stop'
        column='queries' if metric=='query_at_stop' else 'future_wait_s'
        values=[float(z['F01',sc,str(i),a,mode,e,q][column])-float(z['F01',sc,str(i),b,mode,e,q][column])
                for i in range(REPS)]
        avg,lo,hi=interval(values)
        fields.append(dict(scenario=sc,method=a,reference=b,metric=metric,n=REPS,mean=avg,lo=lo,hi=hi))
    return fields
