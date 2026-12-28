"""V31 development-only replay. An evaluator consumes completed histories."""
from dataclasses import dataclass
from pathlib import Path
from itertools import product
from time import perf_counter_ns
import csv,gzip,hashlib,io,json,platform,subprocess
import numpy as np
import scipy
from scipy.stats import t
from .model import SCENARIOS,generate,prepare,truth,fingerprint
from .policy import METHODS,select_batch
from .risk import w,score,risk_of,stop,DECISION_TOLERANCE

SEED=28122026
REPS=5
POINTS=(0,30,60,120,240,360,480,600)
LEVELS=(.05,.1,.2)
BATCH=5
CONTROL=("R_CV","NONE","FULL")


def validate(config):
    if (config['id']!='V3.0-dev-01' or config['stages']['V31']!={'seed':SEED,'reps':REPS,'check':'smoke'}):
        raise ValueError("V31 development seed and repetitions required")
    expected=dict(classes=6,priority_slots=2,history_per_class=100,future_rounds=10000,active_seconds=2,
                  log_sd_D=.38,log_sd_B=.42,median_D=3,median_B=3,rho=[.90,.75,.60,.45,.30,.15],
                  scenarios=list(SCENARIOS),delay_probability=.1,delay_multiplier=2.2,
                  separated_medians_B=[2.1,2.5,2.8,3.2,4.1,4.7],
                  index={'smooth':0,'delay':1,'separated':2,'reversal':0},
                  stream='numpy.random.SeedSequence([seed,index,rep]).spawn(3)',
                  reversal='only reverse rho in future; reuse smooth history')
    if config['generator']!=expected:
        raise ValueError("generator configuration drift")
    v=config['V31_V32']
    needed=dict(methods=list(METHODS),fixed_only_extra=list(CONTROL),batch=5,check_every=30,max_queries=600,
                fixed_budgets=list(POINTS),epsilon_seconds=list(LEVELS),unit_cost=1,compare_tol=1e-10,
                ci='paired_t_95',formal_evaluation=False)
    needed['primary']=dict(methods=['A_END','E_LATE'],scenarios=['smooth','delay'],epsilon_seconds=.1,
                           fixed_queries=120,outcomes=['queries_at_stop','future_wait_at_budget'])
    if v!=needed:
        raise ValueError("V31 protocol drift")
    if (platform.python_version(),np.__version__,scipy.__version__)!=('3.13.9','2.3.5','1.16.3'):
        raise ValueError("incorrect frozen runtime")


def top(values):
    return tuple(sorted(sorted(range(len(values)),key=lambda i:(-values[i],i))[:2]))


@dataclass
class Replay:
    rows: tuple
    cv: tuple
    actions: tuple
    times: tuple


def _cv(initial,view):
    preds=[]
    for raw,seen,(lo,hi) in zip(initial.classes,view.classes,view.bounds,strict=True):
        d=np.array(raw.d); b=np.array(raw.b)
        table=w(d[:,None],b)
        mean=table.mean()
        label={rid:j for j,rid in enumerate(raw.ids)}
        if seen.replies:
            i=np.searchsorted(d,[v for _,v in seen.replies])
            j=np.array([label[r] for r,_ in seen.replies])
            correction=(w(d[i],b[j])-table.mean(1)[i]-table.mean(0)[j]+mean).mean()
        else:
            correction=0.
        preds.append(float(np.clip(mean+correction,lo,hi)))
    return top(preds)


def _scores(h,f,sc):
    hist=w(*h).mean(1); gain=w(*f).mean(1)
    baseline=np.maximum(f[1]-f[0],0).mean(1).sum()
    known=truth(sc)
    target_hist=hist[list(top(hist))].sum()
    target_future=sum(known[i] for i in top(known))
    def evaluate(choice):
        i=list(choice)
        return dict(historical_loss_s=float(target_hist-hist[i].sum()),
                    future_wait_s=float(baseline-gain[i].sum()),
                    future_loss_s=target_future-sum(known[j] for j in choice))
    return hist,evaluate


def execute_policy(h,f,sc,seed,rep,method,trace=True):
    query,perms=prepare(h,seed,rep,sc)
    pending=set(LEVELS)
    decisions=[]
    primary=[]
    extra=[]
    clock=[]
    cursor=0
    prior=None
    initial=query.snapshot()
    after=None
    # Entire policy path is generated without looking at the evaluator or the future sample.
    for total in range(0,601,5):
        start=perf_counter_ns()
        view=query.snapshot()
        choice,q,r_min,r_actual,r_challenge=score(view.bounds)
        if prior is not None:
            check(view.bounds,prior[0],r_min,prior[1])
        hit=[]
        proposal=None
        if total%30==0:
            hit=[v for v in sorted(pending) if stop(r_actual,v)]
            pending.difference_update(hit)
        if total<600:
            c,ids,reason,detail=select_batch(view,method,BATCH,cursor,(choice,q),perms)
            proposal=(c,ids,reason,detail)
            cursor=(c+1)%6
        if total in POINTS:
            primary.append((total,'fixed',total,choice,r_min,r_actual))
            if method=='E_RANDOM':
                cv=_cv(initial,view)
                extra.append((total,'fixed',total,cv,r_min,risk_of(view.bounds,cv)))
        for epsilon in hit:primary.append((total,'stop',epsilon,choice,r_min,r_actual))
        replies=None
        if proposal is not None:
            replies=query.query(c,ids)
        clock.append((perf_counter_ns()-start)/1e6)
        decisions.append(dict(total=total,batches=total//5,bounds=view.bounds,choice=choice,challenger=q,
                              r_star=r_min,actual_risk=r_actual,challenger_score=r_challenge,
                              reached=hit,incoming=after,query=proposal,reply=replies))
        after=None if proposal is None else (c,ids,replies)
        prior=view.bounds,r_min
    if pending or len(primary)!=11 or r_min>DECISION_TOLERANCE:
        raise ValueError("full information must meet all stopping thresholds")
    if len({(step['query'][0],i) for step in decisions if step['query'] for i in step['query'][1]})!=600:
        raise ValueError("queries repeated")
    hist,evaluate=_scores(h,f,sc)
    for item in decisions:
        b=np.array(item['bounds'])
        if np.any(hist<b[:,0]-DECISION_TOLERANCE) or np.any(hist>b[:,1]+DECISION_TOLERANCE):
            raise ValueError("reference history outside interval")
        verify_loss(evaluate(item['choice'])['historical_loss_s'],item['actual_risk'])
    def rows(cases,name):
        items=[]
        for total,mode,parameter,choice,r_min,r_actual in cases:
            m=evaluate(choice)
            verify_loss(m['historical_loss_s'],r_actual)
            items.append(dict(method=name,mode=mode,epsilon_s=parameter if mode=='stop' else '',
                budget=parameter if mode=='fixed' else '',queries=total,batches=total//5,
                choice='-'.join(str(i+1) for i in choice),r_star_s=r_min,bound_s=r_actual,**m,status='ok'))
        return tuple(items)
    return Replay(rows(primary,method),rows(extra,'R_CV'),tuple(decisions) if trace else (),tuple(clock))


def check(new,old,r_new,r_old):
    old=np.asarray(old); new=np.asarray(new)
    if (np.any(new[:,0]<old[:,0]-DECISION_TOLERANCE) or
        np.any(new[:,1]>old[:,1]+DECISION_TOLERANCE) or
        r_new>r_old+DECISION_TOLERANCE):
        raise ValueError("history risk or interval grows after query")


def verify_loss(actual,bound):
    if actual < -DECISION_TOLERANCE or actual>bound+DECISION_TOLERANCE:
        raise ValueError(f"loss exceeds certificate: {actual}, {bound}")


def endpoints(h,f,sc,seed,rep):
    q,_=prepare(h,seed,rep,sc)
    b=q.snapshot().bounds
    hist,eval_=_scores(h,f,sc)
    data=[]
    for name,n,choice,bnd in (('NONE',0,top(np.mean(b,axis=1)),b),
                              ('FULL',600,top(hist),tuple((v,v) for v in hist))):
        risk=risk_of(bnd,choice)
        result=eval_(choice)
        verify_loss(result['historical_loss_s'],risk)
        data.append(dict(method=name,mode='fixed',epsilon_s='',budget=n,queries=n,
                  batches=0 if n==0 else '',choice='-'.join(str(i+1) for i in choice),r_star_s='',bound_s=risk,
                  **result,status='ok'))
    return data


def table(path,rows):
    rows=list(rows)
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def summarize_rows(rows,reps=REPS):
    metrics=('queries','future_wait_s','future_loss_s','historical_loss_s','bound_s')
    groups={}
    for r in rows:
        k=(r['scenario'],r['method'],r['mode'],str(r['epsilon_s']),str(r['budget']))
        groups.setdefault(k,[]).append(r)
    output=[]
    for k,values in sorted(groups.items()):
        assert len(values)==reps
        assert sorted(int(z['rep']) for z in values)==list(range(reps))
        output.append(dict(zip(('scenario','method','mode','epsilon_s','budget'),k)) |
                      dict(n=len(values),**{q:float(np.mean([float(x[q]) for x in values])) for q in metrics}))
    return output


def contrasts(rows,reps=REPS,interpretation='V31 smoke diagnostic'):
    bykey={(x['scenario'],int(x['rep']),x['method'],x['mode'],str(x['epsilon_s']),str(x['budget'])):x for x in rows}
    output=[]
    for sc in SCENARIOS:
        for method,ref in (('A_END','E_LATE'),('A_LATE','E_LATE'),('E_END','E_LATE'),
                           ('A_END','A_LATE'),('A_END','E_END'),('R_CV','E_LATE')):
            for mode,e,b,metric in [('stop','0.1','','queries'),('fixed','','120','future_wait_s')]:
                if method=='R_CV' and mode=='stop': continue
                differences=[float(bykey[sc,i,method,mode,e,b][metric])-float(bykey[sc,i,ref,mode,e,b][metric]) for i in range(reps)]
                m=float(np.mean(differences))
                margin=float(t.ppf(.975,reps-1)*np.std(differences,ddof=1)/np.sqrt(reps))
                output.append(dict(scenario=sc,method=method,reference=ref,mode=mode,metric=metric,
                    n=reps,differences=json.dumps(differences),difference=m,lo=m-margin,hi=m+margin,
                    interpretation=interpretation))
    return output


def run(config,config_bytes,out):
    validate(config)
    out.mkdir()
    rows=[]; times=[]; input_hashes=[]; paths={}
    source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],text=True).strip():
        raise ValueError("git must be clean")
    digest=hashlib.sha256(config_bytes).hexdigest()
    (out/'config.json').write_bytes(config_bytes)
    with gzip.GzipFile(filename='',fileobj=(out/'trace.jsonl.gz').open('xb'),mode='wb',mtime=0) as raw:
        with io.TextIOWrapper(raw,encoding='utf-8',newline='\n') as trace:
            for sc,rep in product(SCENARIOS,range(REPS)):
                h,f=generate(SEED,rep,sc)
                input_hashes.append(dict(scenario=sc,rep=rep,seed=SEED,history=fingerprint(h),future=fingerprint(f)))
                for method in METHODS:
                    obj=execute_policy(h,f,sc,SEED,rep,method)
                    if sc=='smooth':paths[rep,method]=obj.actions
                    if sc=='reversal' and paths[rep,method]!=obj.actions:
                        raise ValueError("trace depends on future data")
                    for z in obj.actions:
                        trace.write(json.dumps(dict(scenario=sc,rep=rep,method=method,**z),allow_nan=False)+'\n')
                    times.append(dict(scenario=sc,rep=rep,method=method,steps=len(obj.times),
                        median_ms=float(np.median(obj.times)),p95_ms=float(np.percentile(obj.times,95)),
                        sum_decision_section_ms=sum(obj.times)))
                    rows.extend(dict(stage='V31',scenario=sc,rep=rep,seed=SEED,**x)
                                for x in obj.rows+obj.cv)
                rows.extend(dict(stage='V31',scenario=sc,rep=rep,seed=SEED,**x)
                            for x in endpoints(h,f,sc,SEED,rep))
                print(sc,rep,'complete',flush=True)
    keys=('stage','scenario','rep','method','mode','epsilon_s','budget')
    if len(rows)!=1740 or len({tuple(x[k] for k in keys) for x in rows})!=1740:
        raise ValueError('row inventory or uniqueness failure')
    table(out/'runs.csv',rows)
    table(out/'summary.csv',summarize_rows(rows))
    table(out/'contrasts.csv',contrasts(rows))
    table(out/'timing.csv',times)
    manifest=dict(stage='V31',source=source,scenario_count=4,reps=5,rows=len(rows),config_sha256=digest,
                  python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,generator_seed=SEED,
                  history_inputs=input_hashes,trace_lines=4*5*7*121,byte_count_measured=False,
                  query_violations=0,failed_runs=0,formal_evaluation=False,
                  timing_scope='snapshot, score, batch choice and simulator query update; excludes outcome evaluation and disk I/O')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print("V31 OK",len(rows),"rows, trace lines",manifest['trace_lines'],flush=True)
