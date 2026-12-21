"""Small, immutable run directories. Run at the root of the checked-out source."""
import csv
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

NA = 'N/A: offline verification only, no training or new split'
BASE = Path('configs/v2')
CFG = BASE/'protocol_v2.json'
MATRIX = BASE/'experiments_v2.json'


def check(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                   indent=2)+'\n', encoding='utf8')


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(path, data, columns=None):
    with Path(path).open('x', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns or list(data[0]))
        w.writeheader()
        for row in data:
            w.writerow({k: json.dumps(v, separators=(',', ':')) if isinstance(v, (tuple,list,dict)) else v
                        for k,v in row.items()})


def cmd(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat()


def start(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), 'nonempty output directory')
    check(not cmd('git','status','--porcelain'), 'dirty worktree')
    cfg = read(args.config)
    matrix = read(args.matrix)
    check(cfg['protocol'] == matrix['protocol'] == 'IoTJ-delivery-v2.0', 'protocol')
    check(not cfg['evaluation']['protocol_frozen'], 'wrong development configuration')
    job = next(t for t in matrix['jobs'] if t['id']==args.id)
    dump(out/'resolved.json', dict(job=job, protocol=cfg, matrix_digest=sha(args.matrix)))
    (out/'dependencies.txt').write_text(cmd(sys.executable,'-c',
        'import importlib.metadata as m; print("\\n".join(sorted(d.name.lower()+"=="+d.version for d in m.distributions())))')+'\n')
    def pinned(path):
        from packaging.utils import canonicalize_name
        pairs = [line.split('==') for line in Path(path).read_text().splitlines()]
        return sorted((canonicalize_name(name), version) for name, version in pairs)
    check(pinned(out/'dependencies.txt') == pinned('requirements.lock'), 'lock mismatch')
    return cfg, job, now()


def finish(args, state, summary, extra):
    cfg, job, started = state
    out = args.out
    dump(out/'summary.json', summary)
    def fill(v):
        return {k:fill(t) for k,t in v.items()} if isinstance(v,dict) else NA if v is None else v
    m = fill(read('templates/v2/run_manifest.json'))
    code = cmd('git','rev-parse','HEAD')
    check(not cmd('git','status','--porcelain'), 'changes during run')
    refs = extra.pop('refs',{})
    module='restore' if args.id=='Z00' else 'cli'
    def portable(token):
        # Quote each path as a shell variable plus a literal suffix.
        paths=[('OLD',getattr(args,'archive',None)),
               ('K',args.expected.parent.parent if getattr(args,'expected',None) else None),
               ('DEST',out.parent)]
        for key,folder in paths:
            if folder is not None and Path(token).is_absolute() and Path(token).is_relative_to(folder):
                tail=Path(token).relative_to(folder)
                return '"$'+key+'"'+('' if str(tail)=='.' else '/'+shlex.quote(str(tail)))
        return shlex.quote(token)
    command = '"$PY" -m delivery.v2.'+module+' '+' '.join(map(portable,sys.argv[1:]))
    tag = 'iotj-v2-'+job['stage'].lower()+'-'+out.name.split('-')[-1]
    m.update(template_only=False, run_id=out.name, round=out.name.split('-')[-1],
             task_id=args.id, experiment=args.id, stage=job['stage'], profile=job['profile'],
             method=job['methods'], started_at_utc=started, finished_at_utc=now(),
             status='passed' if summary['passed'] else 'failed', source_commit=code,
             clean_before_run=True, git_branch=cmd('git','rev-parse','--abbrev-ref','HEAD'),
             entry_command=command, replay_command=command, working_directory_relative='.',
             protocol_sha256=sha(args.config), matrix_sha256=sha(args.matrix),
             resolved_config_path='resolved.json',resolved_config_sha256=sha(out/'resolved.json'),
             lockfile_sha256=sha('requirements.lock'), implementation_version=code,
             regime='legacy' if args.id not in ('Z01','Z03') else 'analytic', scenario_id=job['description'],
             branch_state='clean', split_role=job['profile'], variant=job['check'] if 'check' in job else job['methods'],
             reference_hashes=refs, review_notes='Developer checks only. Pending human review.',
             information='Archived inputs or synthetic analytic examples only', mode='offline', **extra)
    if args.id=='Z00' and out.name=='Z00-r02':
        m['retry_of']='Z00-r01'
        m['exceptions'].append('r01 stopped on distribution spelling. r02 canonicalizes names, exact versions unchanged.')
    if (args.id=='Z00' and out.name=='Z00-r03') or (args.id in ('Z01','Z02') and out.name.endswith('-r02')):
        m['retry_of']=args.id+('-r02' if args.id=='Z00' else '-r01')
        m['exceptions'].append('Regenerated portable entry_command. Prior numerical outputs retained unchanged.')
    m['host'].update(os=platform.platform(),cpu=next(x.split(':')[1].strip() for x in
        Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in x),
        gpu='disabled',threads=1,python=platform.python_version(),libraries_path='dependencies.txt',
        deterministic_settings={k:os.getenv(k,'unset') for k in
         ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONHASHSEED')})
    m['data'].update(source=job['profile'],authorization='project v2 first round',
                     observed_fields=summary.get('observed_fields',[]))
    m['evaluation'].update(metrics_path='summary.json', comparison_group=job['methods'],
                           timing_mode='archived limited' if args.id=='Z02' else 'offline')
    if args.id=='Z04':
        m.update(regime=job['regimes'],scenario_id=['beta05','beta00'],mode='dev',
                 information='train summaries and regime-limited views',scenario_overrides=dict(beta=job['beta']),
                 variant='paired_all, empirical prices',trial=1,resource_limits='CPU 1 thread, batch 1')
        m['data'].update(authorization='Z04 development only',seed_streams_path='beta*/<root>/streams.json',
                         split_leakage_check_path='beta*/<root>/isolation.json',feature_fit_split='train',
                         split_counts=summary['split_counts'],trajectory_sha256=refs)
        m['evaluation'].update(timing_mode=['limited','unlimited'],time_limit_ms=50,
             violations=summary['invalid'],timeouts=summary['timeouts'],metrics_path='metrics.csv',
             failed_shifts=0 if not summary['invalid'] else 'see shifts')
        m['acquisition'].update(limit='all',actual=16384,stop_reason='all paired records per training pool')
        m['learning'].update(training_steps=0,interactions=0,updates=0,tuning_trials=0)
    if args.id=='Z03':
        m.update(regime=job['regimes'],scenario_id='A11 + beta_zero',mode='analytic',
                 information='Known law only. No future realization or settlement.',
                 scenario_overrides=dict(q=summary['q'],beta=[summary['beta'],0]),
                 variant=['A11','beta_zero','multi-line control','fixed quantile probe'])
        m['data'].update(authorization='Z03 analytic only',seed_streams_path='probe_streams.json',
                         split_leakage_check_path='views.csv')
    if args.id=='Z02':
        m['learning'].update(selected_checkpoint_sha256=summary['hashes'],selection_split='legacy validation',
                             selection_criterion='frozen archive index')
        m['data']['trajectory_sha256']['test']=summary['test_hashes']
        m['data']['split_counts']['test']=summary['test_counts']
    m['files']=[dict(relative_path=str(p.relative_to(out)), role=p.stem, byte_count=p.stat().st_size,
                    sha256=sha(p),backup_id=tag) for p in sorted(out.rglob('*')) if p.is_file()]
    table(out/'files.csv',m['files'])
    m['evidence_index_sha256']=sha(out/'files.csv')
    dump(out/'run_manifest.json',m)
    print(json.dumps(summary, ensure_ascii=False))
    check(summary['passed'], 'acceptance failure, see summary')
