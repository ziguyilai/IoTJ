"""Pilot only. Separate worker per method, sequential CPU timing."""
import json,os,sys,time,traceback,subprocess,resource,platform,shlex
from dataclasses import asdict,fields
from pathlib import Path
import numpy as np
from .io import read,sha,BASE,MATRIX,PROTO,check
from .evaluation import dump,write,digest,stamp,git
from .simulator import make_trace,View,Visible
from .planning import training_stats,fit_model,table
from .baselines import fit

def pool(p,root):
    prof=p['profiles']['pilot']
    return {k:[tuple(make_trace(p,'pilot',root,k,i+1)) for i in range(prof[k])]
            for k in p['rng']['split']}

def worker(p,root,path,name):
    import torch as th
    from .learning import train
    from .pilot import evaluate,Policy
    th.set_num_threads(1)
    th.set_num_interop_threads(1)
    th.use_deterministic_algorithms(True)
    data=pool(p,root)
    shared=read(path/'data.json')
    hashes={k:digest([[asdict(s) for s in tr] for tr in v]) for k,v in data.items()}
    check(hashes==shared['hashes'],'different input')
    test_hashes=[digest([asdict(s) for s in tr]) for tr in data['test']]
    rid=path.name+'-'+name
    dest=path/name
    dest.mkdir()
    H=p['model']['H']
    prof=p['profiles']['pilot']
    cmp=p['comparison']
    cfg=p['rng']
    streams={k:[root,11,0,cfg['stream'][k],2,cfg['method_order'].index(name)+1,1]
             for k in ('network','policy','shuffle')}
    seeds={k:int(np.random.SeedSequence(v).generate_state(1)[0]) for k,v in streams.items()}
    dump(dest/'streams.json',dict(streams=streams,seeds=seeds))
    start=stamp()
    tic=time.perf_counter()
    net=curves=stats=now_table=None
    learn={}
    if name=='NOW':
        now_table=fit(data['train'],H)
    if name not in ('PASS','NOW'):
        stats={(x['load'],x['cls']):x for x in shared['stats']}
    if name in ('TAB','ROLL'):
        trans,w=fit_model(data['train'])
        horizon=prof['T'] if name=='TAB' else cmp['roll_horizon']
        curves=table(trans,w,{k:x['interval'] for k,x in stats.items()},prof['c'],prof['n'],prof['K'],horizon)
        dump(dest/'plan.json',dict(transition=trans.tolist(),weights=w.tolist(),curves=curves.tolist(),bytes=curves.nbytes))
    if name in ('PPO','PPO_I','GUIDED'):
        net,hist,learn=train(name,data['train'],data['validation'],stats,prof,H,
                            p['value' if name=='GUIDED' else 'ppo'],seeds,dest)
        write(dest/'learning.csv',[dict(run_id=rid,root=root,**r) for r in hist])
    policy=Policy(name,H,stats,net,curves,now_table)
    setup=time.perf_counter()-tic
    results=[]
    for mode in ('limited','unlimited'):
        res=evaluate(policy,data,prof,H,cmp,p['model']['bytes_per_pull'],root,rid,dest,mode,test_hashes)
        res.update(setup_seconds=setup,table_bytes=curves.nbytes if curves is not None else 0,
                   parameters=learn.get('parameters',0),updates=learn.get('updates',0),
                   interactions=learn.get('interactions',0),checkpoint=learn.get('selected'),
                   val_calls=learn.get('validation_calls',0))
        results.append(res)
    for r in results:
        r.update(peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 worker_seconds=time.perf_counter()-tic)
    dump(dest/'metrics.json',results)
    visible=[x.name for x in fields(View)]+['items.'+x.name for x in fields(Visible)]
    if name=='NOW':
        visible+=['training_score']
    if stats:
        visible+=['mean_d','mean_b','missing']
        if name!='PPO':
            visible+=['L','U']
    if name=='GUIDED':
        visible.remove('b')
        visible.append('b only in selector')
    check(not set(visible).intersection(p['prohibited_inputs']),'input leak')
    man=read(BASE/'templates/run_manifest.json')
    cmd=shlex.join(['python','-m','delivery.cli','run','--id','E02','--root',str(root),'--out',str(path)])
    man.update(template_only=False,run_id=rid,round=1,stage='S3',experiment='E02',profile='pilot',
        method=name,root=root,trial=1,information='paired_all',mode='empirical',started_at_utc=start,
        finished_at_utc=stamp(),status='completed',source_commit=git('rev-parse','HEAD'),
        git_branch=git('branch','--show-current'),clean_before_run=True,entry_command=cmd,
        replay_command=cmd.replace(str(path),'runs/'+path.name+'-new'),working_directory_relative='.',
        protocol_sha256=sha(PROTO),matrix_sha256=sha(MATRIX),resolved_config_path='../resolved.json',
        resolved_config_sha256=sha(path/'resolved.json'),lockfile_sha256=sha(BASE/'requirements.lock'),
        review_notes='Pilot only. No refit on validation. Shared full training pool. No main samples.')
    man['host'].update(os=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().split('model name')[1].splitlines()[0].strip(),
        gpu='unused',threads=1,python=platform.python_version(),libraries_path='requirements.lock',
        deterministic_settings=dict(torch=th.__version__,threads=th.get_num_threads(),deterministic=True))
    man['data'].update(source='synthetic',authorization='E02',observed_fields=visible,
        feature_fit_split='train' if name!='PASS' else None,split_counts={k:len(v) for k,v in data.items()},
        trajectory_sha256=hashes,seed_streams_path='streams.json',split_leakage_check_path='../data.json')
    if learn:
        man['learning'].update(selected_checkpoint_sha256=learn['checkpoint_sha256'],selection_criterion=learn['criterion'],
             selection_split='validation',training_steps=len(hist),interactions=learn['interactions'],
             updates=learn['updates'],tuning_trials=1)
    man['evaluation'].update(timing_mode='limited and unlimited from initial state',
        time_limit_ms=cmp['online_time_limit_ms'],violations=0,timeouts=results[0]['timeouts'],
        failed_shifts=0,metrics_path='metrics.json',comparison_group=path.name)
    man['files']=[dict(relative_path=os.path.relpath(f,dest),role=f.stem,byte_count=f.stat().st_size,
              sha256=sha(f),backup_id=None) for f in sorted([*dest.rglob('*'),path/'data.json',path/'resolved.json']) if f.is_file()]
    dump(dest/'run_manifest.json',man)
    print(root,name,results[0]['mean'],results[0]['timeouts'],learn,flush=True)

def run(p,e,root,folder):
    prof=p['profiles']['pilot']
    check(root in p['rng']['roots'][:prof['repeats']],'pilot roots only')
    check(not git('status','--porcelain'),'dirty git repository')
    spec=next(x for x in e['runs'] if x['id']=='E02')
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/'resolved.json',dict(protocol=p,experiment=spec,profile=prof,root=root,commit=git('rev-parse','HEAD')))
    try:
        data=pool(p,root)
        raw={k:[[asdict(s) for s in tr] for tr in v] for k,v in data.items()}
        dump(folder/'truth.json',raw)
        streams=[[root,p['rng']['split'][k],i+1,j,2] for k,v in data.items() for i in range(len(v)) for j in range(1,5)]
        check(len(streams)==len(set(map(tuple,streams))),'stream collision')
        dump(folder/'external_streams.json',streams)
        stats=training_stats(data['train'],p['model']['H'],p['bounds'])
        dump(folder/'data.json',dict(hashes={k:digest(v) for k,v in raw.items()},
             stats=[dict(load=l,cls=k,**v) for (l,k),v in stats.items()],
             fit_split='train',unique_streams=len(streams),calibration_used=False))
        rows=[]
        for name in spec['methods']:
            subprocess.run([sys.executable,'-m','delivery.e02',str(root),str(folder),name],check=True)
            rows.extend(read(folder/name/'metrics.json'))
        dump(folder/'summary.json',rows)
    except BaseException:
        (folder/'failure.log').write_text(traceback.format_exc())
        raise

if __name__=='__main__':
    worker(read(PROTO),int(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
