"""V32 runner. V31 policy, information interface, and certifier are imported unchanged."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter
import numpy as np
import scipy
from .model import generate,fingerprint,SCENARIOS
from .policy import METHODS
from .run import execute_policy,endpoints,validate as validate_common,table,summarize_rows,contrasts

STAGE="V32"
SEED=28122027
REPS=100
EXPECTED_CONFIG="45bef78e3dcb5e1bf12b0591a8d846712a4085f05989083519aec7edc10e30de"
EXPECTED_ROWS=34800
FROZEN="707a38e2ef85f5b5fa49f7e74d75ac55a39bc880"


def require(condition,message):
    if not condition:
        raise ValueError(message)


def validate(config_bytes):
    require(hashlib.sha256(config_bytes).hexdigest()==EXPECTED_CONFIG,"frozen input digest differs")
    cfg=json.loads(config_bytes)
    validate_common(cfg)
    require(cfg['stages'][STAGE]=={'seed':SEED,'reps':REPS,'check':'development_only'},
            'unexpected V32 profile')
    require(cfg['V31_V32']['formal_evaluation'] is False,'formal evaluation disabled')


def path_hash(path):
    payload=json.dumps(path,ensure_ascii=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def replay_scenario(sc,dest,seed,reps,stage):
    out=Path(dest)
    rows=[]; timing=[]; provenance=[]; path_digests={}; n=0
    stamp=perf_counter()
    # Text output is preserved on Stella. ZIP compression applies once to the final archive.
    with (out/'trace'/f'{sc}.jsonl').open('x',encoding='utf-8',newline='\n') as f:
        for rep in range(reps):
            history,future=generate(seed,rep,sc)
            provenance.append(dict(scenario=sc,rep=rep,seed=seed,history=fingerprint(history),future=fingerprint(future)))
            for method in METHODS:
                obj=execute_policy(history,future,sc,seed,rep,method)
                path_digests[rep,method]=path_hash(obj.actions)
                for z in obj.actions:
                    # Incoming repeats the previous step's query and reply verbatim.
                    row=dict(scenario=sc,rep=rep,method=method,**{k:v for k,v in z.items() if k!='incoming'})
                    f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                    n+=1
                ticks=np.asarray(obj.times)
                timing.append(dict(scenario=sc,rep=rep,method=method,steps=ticks.size,
                                   median_ms=float(np.median(ticks)),p95_ms=float(np.percentile(ticks,95)),
                                   sum_decision_section_ms=float(ticks.sum())))
                rows.extend(dict(stage=stage,scenario=sc,rep=rep,seed=seed,**z) for z in obj.rows+obj.cv)
            rows.extend(dict(stage=stage,scenario=sc,rep=rep,seed=seed,**z)
                        for z in endpoints(history,future,sc,seed,rep))
            if (rep+1)%25==0:
                print(sc,rep+1,'/',reps,flush=True)
    print(sc,'complete',flush=True)
    return rows,timing,provenance,path_digests,n,perf_counter()-stamp


def scenario(args):
    return replay_scenario(*args,SEED,REPS,STAGE)


def read_git():
    def g(*a):
        return subprocess.check_output(['git',*a],text=True).strip()
    require(not g('status','--porcelain'),'start from a clean revision')
    g('diff','--exit-code',FROZEN,'--','configs/v3/dev.json','src/delivery/v3/model.py',
      'src/delivery/v3/policy.py','src/delivery/v3/risk.py','tests/v3/test_v31.py')
    return g('rev-parse','HEAD')


def run(config_bytes,out,workers):
    validate(config_bytes)
    rev=read_git()
    require(workers in range(1,5),'use one to four scenario workers')
    out.mkdir()
    (out/'trace').mkdir()
    (out/'config.json').write_bytes(config_bytes)
    jobs=[(sc,str(out)) for sc in SCENARIOS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(scenario,jobs))
    rows=[row for answer in results for row in answer[0]]
    times=[row for answer in results for row in answer[1]]
    hashes=[row for answer in results for row in answer[2]]
    keys=('stage','scenario','rep','method','mode','epsilon_s','budget')
    require(len(rows)==len({tuple(r[k] for k in keys) for r in rows})==EXPECTED_ROWS,
            'missing or duplicate result rows')
    require(results[0][3]==results[3][3],'smooth and reversal used different history decisions')
    require(all(a['history']==b['history'] for a,b in zip(results[0][2],results[3][2],strict=True)),
            'smooth and reversal historical samples differ')
    trace_rows=sum(answer[4] for answer in results)
    require(trace_rows==338800,'missing trace rows')
    manifest=dict(stage=STAGE,source=rev,freeze_base=FROZEN,scenarios=list(SCENARIOS),reps=REPS,
                  generator_seed=SEED,formal_evaluation=False,rows=len(rows),trace_rows=trace_rows,
                  config_sha256=EXPECTED_CONFIG,python=platform.python_version(),numpy=np.__version__,
                  scipy=scipy.__version__,same_history_trace_smooth_reversal=True,history_inputs=hashes,
                  bytes_measured=False,
                  timing_scope='decision and local query-state update; scenario workers run in parallel; excludes generation, outcome evaluation, disk and network')
    table(out/'runs.csv',rows)
    table(out/'summary.csv',summarize_rows(rows,reps=REPS))
    table(out/'contrasts.csv',contrasts(rows,reps=REPS,interpretation='V32 development diagnostic'))
    table(out/'timing.csv',times)
    table(out/'scenario_wall.csv',[dict(scenario=sc,workers=workers,wall_seconds=a[5]) for sc,a in zip(SCENARIOS,results)])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('V32 OK',len(rows),'results and',trace_rows,'trace rows',flush=True)


def verify_summary(path):
    with (path/'runs.csv').open(encoding='utf-8') as f:
        data=list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        a,b=d/'summary.csv',d/'contrasts.csv'
        table(a,summarize_rows(data,reps=REPS))
        table(b,contrasts(data,reps=REPS,interpretation='V32 development diagnostic'))
        require(a.read_bytes()==(path/a.name).read_bytes() and b.read_bytes()==(path/b.name).read_bytes(),
                'summary or contrast not reproducible')
    print('V32 SUMMARY OK')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    for cmd in ('run','validate'):
        p=commands.add_parser(cmd)
        p.add_argument('--config',required=True,type=Path)
        if cmd=='run':
            p.add_argument('--stage',required=True,choices=[STAGE])
            p.add_argument('--out',required=True,type=Path)
            p.add_argument('--workers',type=int,default=4)
    commands.add_parser('summarize').add_argument('--run',required=True,type=Path)
    a=parser.parse_args()
    if a.command=='summarize':
        verify_summary(a.run)
    elif a.command=='validate':
        validate(a.config.read_bytes())
        print('VALIDATE OK V32')
    else:
        run(a.config.read_bytes(),a.out,a.workers)


if __name__=='__main__':
    main()
