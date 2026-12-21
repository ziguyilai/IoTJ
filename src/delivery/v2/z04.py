"""Z04 only, fixed dev profile, fresh output directory; train and check before replay."""
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from time import perf_counter
import json
import resource
import numpy as np
from .common import check, dump, table, sha, finish
from .dynamic import uniforms, synthesize, fingerprint
from .planner import fit, summaries, checked
from .dev_policy import Rule
from .dev_eval import play, true_table
from .contrasts import comparisons

SPLITS=('train','validation','calibration','evaluation')
PLANNERS=('BASE','ROLL4','TAB_LINE')


def pool(cfg,m,root,dest):
    prof=cfg['profiles']['dev']
    check(root in prof['roots'] and root not in cfg['profiles']['main']['roots'],'dev only')
    traces={}
    streams={}
    trace_ids={}
    source_keys=set()
    records=[]
    for split in SPLITS:
        arrays,meta=uniforms(m,cfg['random'],prof['code'],root,split,prof[split])
        for entry in meta.values():
            key=tuple(entry['key'])
            check(key not in source_keys,'seed collision')
            source_keys.add(key)
        streams[split]=meta
        data=list(synthesize(m,arrays))
        traces[split]=data
        trace_ids[split]=[fingerprint(tr) for tr in data]
        with (dest/(split+'.jsonl')).open('x') as f:
            for i,(tr,h) in enumerate(zip(data,trace_ids[split]),1):
                records.append(dict(split=split,shift_id=i,trace_hash=h))
                f.write(json.dumps(asdict(tr),sort_keys=True,separators=(',',':'))+'\n')
    check(len(set((r['split'],r['shift_id']) for r in records))==len(records),'duplicate input key')
    table(dest/'traces.csv',records)
    dump(dest/'streams.json',streams)
    dump(dest/'isolation.json',dict(role='dev',profile_code=prof['code'],root=root,unique_streams=len(source_keys),
        splits={s:len(traces[s]) for s in SPLITS},fit='train',warmup='validation first 50 slots',
        calibration_used=False,evaluation_read_by_fit=False,ID='(profile, scenario, root, split, shift)',
        serialization='UTF-8 sorted compact JSON, SHA256 per trace excluding newline'))
    return traces,trace_ids['evaluation'],sha(dest/'streams.json')


def train_tables(cfg,m,traces,reg,dest):
    tick=perf_counter()
    train=traces['train']
    stats=summaries(train,m['H'],cfg['intervals'])
    model=fit(train,reg,m['J'],m['m']+1,cfg['training']['transition_pseudocount'])
    elapsed=perf_counter()-tick
    iv=np.array([[stats[l,k]['interval'] for k in 'ABCD'] for l in (0,1)])
    dump(dest/'fitted.json',dict(regime=reg,transition_pairs=len(train)*(m['T']-1),
         training_pool=sha(dest.parent/'train.jsonl'),full_pairs=sum(s['n'] for s in stats.values()),
         stats=[dict(load=l,kind=k,**s) for (l,k),s in stats.items()],
         model={k:v.tolist() for k,v in model.items()}))
    tables={}
    logs=[]
    for method in PLANNERS:
        horizon=cfg['evaluation']['roll_horizon'] if method=='ROLL4' else m['T']
        a,ctx,log=checked(model,iv,reg,m['K'],m['c'],horizon,method=='BASE',cfg['evaluation']['atol_analytic'])
        dump(dest/(method+'.json'),dict(contexts=ctx,layout='future_steps,load,plan,endpoint,position',values=a.tolist()))
        tables[method]=a,ctx
        logs.append(dict(method=method,fit_shared_seconds=elapsed,**log))
    return stats,tables,logs


def run(args,state):
    cfg,job,_=state
    prof=cfg['profiles']['dev']
    check(job['profile']=='dev' and job['id']=='Z04' and prof['roots']==[7013,7043],'development only')
    check(job['regimes']==['F','D'] and job['beta']==[.5,0] and cfg['model']['m']==1,'matrix')
    out=args.out
    dump(out/'resolved.json',dict(job=job,protocol=cfg,profile=prof,fit_split='train',
         warmup=50,calibration='unused',selector_defaults=dict(PASS='none',NOW='none',STATIC='exact_group'),
         pair_budget='paired_all',trial=1,model='empirical; no network; unexpanded costs',
         timing='from feature conversion and lookup through legality, diagnostic and settlement excluded'))
    metrics=[]
    plans=[]
    data={}
    pools=[]
    costs=[]
    streams={}
    schedule=[]
    hashes={}
    start=perf_counter()
    # Finish all recurrence checks before evaluating the first policy.
    for beta,root in product(job['beta'],prof['roots']):
        m=dict(cfg['model'],beta=beta)
        scenario='beta05' if beta==.5 else 'beta00'
        dest=out/scenario/str(root)
        dest.mkdir(parents=True)
        traces,ids,stream=pool(cfg,m,root,dest)
        check(stream==streams.setdefault(root,stream),'not common random numbers')
        hashes[scenario+'/'+str(root)]={s:sha(dest/(s+'.jsonl')) for s in SPLITS}
        for reg in job['regimes']:
            sub=dest/reg
            sub.mkdir()
            stats,tables,logs=train_tables(cfg,m,traces,reg,sub)
            for l in logs:
                plans.append(dict(beta=beta,root=root,regime=reg,**l))
            for (l,k),s in stats.items():
                pools.append(dict(beta=beta,root=root,regime=reg,load=l,kind=k,**s))
            schedule.append((beta,scenario,root,m,reg,sub,traces,ids,stats,tables))
        print('verified count and ordered planning',scenario,root,flush=True)
    table(out/'plans.csv',plans)
    table(out/'training.csv',pools)
    dump(out/'input_hashes.json',hashes)
    check(len(plans)==24 and len(set(streams.values()))==2,'inputs or checks incomplete')
    for beta,scenario,root,m,reg,sub,traces,ids,stats,tables in schedule:
        oracle=true_table(m,reg)
        for method in job['methods']:
            selectors=job['selectors'] if method in PLANNERS else ['none' if method in ('PASS','NOW') else 'exact_group']
            curve,contexts=tables.get(method,(None,[]))
            for selector,mode in product(selectors,('limited','unlimited')):
                folder=sub/method/selector/mode
                keys=dict(run_id=out.name,profile='dev',beta=beta,scenario_id=scenario,root=root,split='evaluation',
                          regime=reg,method=method,selector=selector,pair_budget='paired_all',trial=1,timing_mode=mode)
                rule=Rule(method,selector,stats,curve,contexts,m['T'],m['c'])
                waits,row,cov=play(rule,m,reg,mode,traces['validation'],traces['evaluation'],ids,
                                   folder,oracle,cfg['evaluation']['online_time_limit_ms'])
                key=beta,root,mode,reg,method,selector
                check(key not in data,'duplicate condition')
                data[key]=waits
                metrics.append(dict(**keys,path=folder.relative_to(out).as_posix(),**row))
                if cov:
                    costs.append(dict(**keys,**cov))
        print('completed',scenario,root,reg,len(metrics),flush=True)
    table(out/'metrics.csv',metrics)
    table(out/'coverage_summary.csv',costs)
    contrasts=comparisons(out,job,cfg,data)
    counts={s:prof[s] for s in SPLITS}
    passed=(len(metrics)==192 and all(r['invalid']==0 for r in metrics) and len(costs)==144)
    summary=dict(passed=passed,roots=prof['roots'],split_counts=counts,conditions=len(metrics),
        unit='tick/shift',profile='dev',independent_roots=2,shift_replays=sum(r['n'] for r in metrics),
        slot_replays=sum(r['n_slots'] for r in metrics),timeouts=sum(r['timeouts'] for r in metrics),
        invalid=sum(r['invalid'] for r in metrics),ordered_checks=len(plans),
        max_error=max(r['max_error'] for r in plans),max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        wall_seconds=perf_counter()-start,bootstrap_root=cfg['random']['bootstrap_root'],
        primary_effect='NA: dev only',contrasts='contrasts.csv',timing='metrics.csv',failure_rate=0 if passed else 'check',
        observed_fields=['t','load','plan_version','plan','b','line','class','a','training summaries'])
    finish(args,state,summary,dict(selector=job['selectors'],root=prof['roots'],refs=hashes,
             disclosure_cutoff=dict(F='s_t',D='s_(t-1)'),first_divergence='none' if passed else 'metrics.csv'))
