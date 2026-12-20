"""E00 evaluator. All output paths are exclusive; retries require fresh IDs."""
import csv, hashlib, json, os, platform, subprocess, time, sys, shlex
from collections import Counter
from dataclasses import asdict,fields
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from . import baselines
from .io import check,sha,read,PROTO,MATRIX,BASE
from .simulator import make_trace,Action,observe,step,legal,View,Visible
from .acceptance import fixtures,execute

def stamp():
    return datetime.now(timezone.utc).isoformat()

def canonical(a):
    return json.dumps(a,sort_keys=True,ensure_ascii=False,separators=(',',':'))

def digest(a):
    return hashlib.sha256(canonical(a).encode()).hexdigest()

def dump(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write('\n')

def write(path,records):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,list(records[0]))
        w.writeheader()
        for row in records:
            w.writerow({k:canonical(v) if isinstance(v,(list,tuple,dict)) else v
                        for k,v in row.items()})

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()

def replay(traces,method,table,p,root,mode,run):
    profile=p['profiles']['tiny']
    K,c,H=profile['K'],profile['c'],p['model']['H']
    unit=p['model']['bytes_per_pull']
    limit=p['comparison']['online_time_limit_ms']
    decide={'PASS':baselines.passive,'NOW':baselines.now}[method]
    requests,slots,shifts=[],[],[]
    def choose(s,b):
        view=observe(s,profile['T'],c,b,K)
        start=time.perf_counter_ns()
        a=Action(s.t,decide(view,table),shift=s.shift)
        legal(s,b,c,a)
        return a,(time.perf_counter_ns()-start)/1e6
    warm=[s for trace in traces['validation'] for s in trace]
    _,cold=choose(warm[0],K)
    for i in range(p['comparison']['warmup_slots']):
        choose(warm[i%len(warm)],K)
    for trace in traces['test']:
        b=K
        key=dict(run_id=run,root=root,split='test',shift_id=trace[0].shift)
        hash_=digest([asdict(s) for s in trace])
        passive=actual=saved=timeouts=0
        for s in trace:
            a,elapsed=choose(s,b)
            timeout=mode=='limited' and elapsed>limit
            chosen=Action(s.t,(),shift=s.shift) if timeout else a
            out=step(s,b,c,chosen,H)
            timeouts+=timeout
            for x,(i,selected,w0,w1,w,g) in zip(s.items,out.rows,strict=True):
                check(0<=g<=w0<=H and w+g==w0,'conservation')
                requests.append(dict(**key,t=s.t,request_id=i,load=s.load,class_id=x.cls,
                    a=x.a,D_clipped=min(H,x.D),B_clipped=min(H,x.B),selected=int(selected),
                    w0=w0,w1=w1,wait=w,saving_realized=g,extra_bytes=selected*unit))
                passive+=w0
                actual+=w
                saved+=g
            slots.append(dict(**key,t=s.t,n=len(s.items),c=c,b_before=b,u=out.u,
                proposed_ids=sorted(a.ids),executed_ids=sorted(chosen.ids),b_after=out.balance,
                wait_total=sum(x[4] for x in out.rows),elapsed_ms=elapsed,timeout=int(timeout),
                invalid=0,trace_hash=hash_,timing_mode=mode))
            b=out.balance
        shifts.append(dict(**key,trace_hash=hash_,request_count=sum(len(s.items) for s in trace),
            passive_total=passive,wait_total=actual,saved_total=saved,calls=K-b,
            extra_bytes=(K-b)*unit,unused=b,timeout_count=timeouts,violation_count=0))
    return requests,slots,shifts,cold

def run(p,e,root,folder):
    check(root==p['rng']['roots'][0],'E00 uses tiny first root only')
    check(not git('status','--porcelain'),'dirty repository')
    folder.mkdir(parents=True,exist_ok=False)
    start=stamp()
    rev=git('rev-parse','HEAD')
    rid=folder.name
    checks=[]
    for case in fixtures():
        actual=execute(case)
        ok=actual==case['expect']
        checks.append(dict(run_id=rid,case_id=case['id'],stage='S1',
            input_ref='fixtures/acceptance.json#'+case['id'],expected=case['expect'],actual=actual,
            abs_error=0 if ok else None,tolerance=0,passed=ok,failure_detail='' if ok else 'mismatch'))
    write(folder/'checks.csv',checks)
    check(len(checks)==9 and all(c['passed'] for c in checks),'acceptance failed')
    prof=p['profiles']['tiny']
    splits=p['rng']['split']
    data={k:[tuple(make_trace(p,'tiny',root,k,j)) for j in range(1,prof[k]+1)] for k in splits}
    raw={k:[[asdict(s) for s in trace] for trace in v] for k,v in data.items()}
    hashes={k:digest(v) for k,v in raw.items()}
    dump(folder/'truth.json',raw)
    seeds=[[root,code,j,stream,1] for k,code in splits.items() for j in range(1,prof[k]+1)
           for stream in range(1,5)]
    check(len(set(map(tuple,seeds)))==len(seeds),'stream reuse')
    dump(folder/'streams.json',seeds)
    visible=[k.name for k in fields(View)]+['items.'+k.name for k in fields(Visible)]
    table=baselines.fit(data['train'],p['model']['H'])
    counts=Counter((s.load,x.cls,x.a) for trace in data['train'] for s in trace for x in s.items)
    dump(folder/'visibility.json',dict(view=visible,fit='train',distinct_streams=len(seeds),
        scores=[[*k,v,counts[k]] for k,v in table.items() if k[0]],missing=8-len(counts)))
    dump(folder/'resolved.json',dict(protocol=p,experiment=e['runs'][0],root=root,profile=prof))
    command=shlex.join(['python','-m','delivery.cli','run','--id','E00','--root',str(root),'--out',str(folder)])
    reports=[]
    for mode in ('limited','unlimited'):
        pairs={}
        for method in e['runs'][0]['methods']:
            name=rid+'-'+method+'-'+mode
            dest=folder/(method+'-'+mode)
            dest.mkdir()
            started=stamp()
            req,slots,shifts,cold=replay(data,method,table,p,root,mode,name)
            pairs[method]=shifts
            for file,rows in [('requests',req),('slots',slots),('shifts',shifts)]:
                write(dest/(file+'.csv'),rows)
            W=[row['wait_total'] for row in shifts]
            times=[s['elapsed_ms'] for s in slots]
            calls=sum(row['calls'] for row in shifts)
            metrics=dict(run_id=name,method=method,timing_mode=mode,n=len(W),total=sum(W),
                mean=float(np.mean(W)),p95=int(np.quantile([x['wait'] for x in req],.95,method='inverted_cdf')),
                calls=calls,bytes=sum(row['extra_bytes'] for row in shifts),
                timeouts=sum(s['timeout'] for s in slots),violations=0,
                first_validation_call_ms=cold,latency_ms=np.percentile(times,[50,95,99,100]).tolist())
            reports.append(metrics)
            dump(dest/'metrics.json',metrics)
            man=read(BASE/'templates/run_manifest.json')
            man.update(template_only=False,run_id=name,round=1,stage='S1',experiment='E00',
                profile='tiny',method=method,root=root,information='train_B' if method=='NOW' else 'none',
                mode=mode,started_at_utc=started,finished_at_utc=stamp(),status='completed',
                source_commit=rev,git_branch=git('branch','--show-current'),clean_before_run=True,
                entry_command=command,replay_command=command.replace(str(folder),'runs/'+rid+'-new'),
                working_directory_relative='.',protocol_sha256=sha(PROTO),matrix_sha256=sha(MATRIX),
                resolved_config_path='../resolved.json',resolved_config_sha256=sha(folder/'resolved.json'),
                lockfile_sha256=sha(BASE/'requirements.lock'),review_notes='CPU. No training, calibration, or acquisition. Same disk copy only.')
            man['host'].update(os=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().split('model name')[1].splitlines()[0].strip(),
                threads=1,python=platform.python_version(),libraries_path='requirements.lock',
                deterministic_settings={k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','PYTHONHASHSEED')})
            man['data'].update(source='synthetic',authorization='E00',observed_fields=visible,
                feature_fit_split='train' if method=='NOW' else None,split_counts={k:len(v) for k,v in data.items()},
                trajectory_sha256=hashes,seed_streams_path='../streams.json',split_leakage_check_path='../visibility.json')
            man['evaluation'].update(timing_mode=mode,time_limit_ms=50 if mode=='limited' else None,
                violations=0,timeouts=metrics['timeouts'],failed_shifts=0,metrics_path='metrics.json',comparison_group=rid+'-'+mode)
            man['files']=[dict(relative_path=os.path.relpath(f,dest),role=f.stem,byte_count=f.stat().st_size,
                sha256=sha(f),backup_id=None) for f in sorted([*dest.iterdir(),*folder.glob('*.json'),folder/'checks.csv'])]
            dump(dest/'run_manifest.json',man)
        rows=[]
        for a,b in zip(pairs['PASS'],pairs['NOW'],strict=True):
            check((a['shift_id'],a['trace_hash'])==(b['shift_id'],b['trace_hash']),'pair')
            rows.append(dict(run_id=rid,experiment='E00',scenario='tiny',timing_mode=mode,
              reference='PASS',tested='NOW',root=root,shift_id=a['shift_id'],trace_hash=a['trace_hash'],
              W_ref=a['wait_total'],W_test=b['wait_total'],diff_ref_minus_test=a['wait_total']-b['wait_total']))
        write(folder/('paired-'+mode+'.csv'),rows)
    dump(folder/'summary.json',dict(start=start,end=stamp(),commit=rev,hashes=hashes,results=reports))
    print(canonical(reports))
