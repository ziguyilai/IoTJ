"""E01: theory verification only. Tolerance fixed by protocol; no tuning or samples."""
from pathlib import Path
import os,sys,platform,shlex,traceback
import numpy as np
from .io import check,read,BASE,PROTO,MATRIX,sha
from .evaluation import git,stamp,dump,write
from .theory import cases,example,f17,f18,grid,error,diagnostics
from .dpcheck import verify

def run(p,e,root,folder):
    check(root==p['rng']['roots'][0],'E01 first root')
    check(not git('status','--porcelain'),'dirty working copy')
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    rid=folder.name
    profile=p['profiles']['tiny']
    spec=next(x for x in e['runs'] if x['id']=='E01')
    tol=p['comparison']['atol_analytic']
    dump(folder/'resolved.json',dict(protocol=p,experiment=spec,root=root,profile=profile,
        grid=dict(n='0..4',c='0..2',b='0..3',support=[[0,0],[0,1],[1,2]],p_low=[0,0],p_high=[1,2]),
        notes='Exact expectations. No sampled trajectories or real-time constraints. Indices are zero-based.'))
    man=read(BASE/'templates/run_manifest.json')
    cmd=shlex.join(['python','-m','delivery.cli','run','--id','E01','--root',str(root),'--out',str(folder)])
    man.update(template_only=False,run_id=rid,round=2,stage='S2',experiment='E01',profile='tiny',
        method='joint verification',information='known discrete marginals and evaluation-only truth',
        root=root,mode='exact',started_at_utc=stamp(),status='interrupted',source_commit=git('rev-parse','HEAD'),
        git_branch=git('branch','--show-current'),clean_before_run=True,entry_command=cmd,
        replay_command=cmd.replace(str(folder),'runs/'+rid+'-new'),working_directory_relative='.',
        protocol_sha256=sha(PROTO),matrix_sha256=sha(MATRIX),resolved_config_path='resolved.json',
        resolved_config_sha256=sha(folder/'resolved.json'),lockfile_sha256=sha(BASE/'requirements.lock'),
        review_notes='Deterministic joint checks only. No split draws, learning or acquisition. Additional diagnostics separate.')
    man['data'].update(source='synthetic finite support and fixtures',authorization='E01',
                       observed_fields=['load','class counts','t','b','a','known marginals'])
    man['host'].update(os=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().split('model name')[1].splitlines()[0].strip(),
         threads=1,python=platform.python_version(),libraries_path='requirements.lock',
         deterministic_settings=dict(numpy=np.__version__,thread_limit=os.getenv('OPENBLAS_NUM_THREADS')))
    man['evaluation'].update(timing_mode='no limit',metrics_path='summary.json',comparison_group=rid)
    result=dict(run_id=rid,source_commit=man['source_commit'],tolerance=tol)
    try:
        checks=[]
        for case in cases():
            tag=case['id']
            if tag in ('F17','F18'):
                actual=(f17 if tag=='F17' else f18)(case['input'],folder)
                result[tag]=actual
            else:
                actual=example(case)
            err=error(case['expect'],actual)
            checks.append(dict(run_id=rid,case_id=tag,stage='S2',input_ref='fixtures/acceptance.json#'+tag,
                expected=case['expect'],actual=actual,abs_error=err,tolerance=tol,passed=err<=tol,
                failure_detail='' if err<=tol else 'discrepancy'))
            print(tag,actual,flush=True)
        write(folder/'checks.csv',checks)
        result['passed']=sum(c['passed'] for c in checks)
        check(result['passed']==len(checks)==11,'fixture mismatch')
        result['grid']=grid(folder)
        rows,initial,result['dp']=verify(p['model'],profile)
        write(folder/'states.csv',rows)
        write(folder/'conditional.csv',initial)
        dump(folder/'diagnostics.json',diagnostics())
        dump(folder/'summary.json',result)
        print(result,flush=True)
        man['retry_of']='IoTJ_E01_20261220_01'
        man['status']='completed'
        man['evaluation']['violations']=0
    except BaseException as exc:
        man['status']='failed'
        man['exceptions']=[str(exc)]
        (folder/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        man['finished_at_utc']=stamp()
        man['files']=[dict(relative_path=f.name,role=f.stem,byte_count=f.stat().st_size,
                     sha256=sha(f),backup_id=None) for f in sorted(folder.iterdir()) if f.is_file()]
        dump(folder/'run_manifest.json',man)
        for method,files in {'BRUTE':['F17','F18','grid_actions'],'DP_TRUE':['states','conditional'],
                             'STATIC':['states','conditional'],'ROBUST':['grid','grid_actions','states','conditional']}.items():
            dest=folder/method
            dest.mkdir()
            part=dict(man,method=method,run_id=rid+'-'+method,resolved_config_path='../resolved.json',
                      evaluation=dict(man['evaluation'],metrics_path='../summary.json'))
            part['files']=[dict(f,relative_path='../'+f['relative_path']) for f in man['files']
                          if f['role'] in files+['checks','summary','resolved','failure']]
            dump(dest/'run_manifest.json',part)
