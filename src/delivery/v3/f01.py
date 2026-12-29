"""F01 execution using the unchanged V31 policies and V32 scenario driver."""
import argparse,csv,hashlib,json,platform,subprocess,tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scipy
from .run import table,summarize_rows,contrasts
from .v32 import replay_scenario, validate as validate_dev, EXPECTED_CONFIG
from .f01_analysis import SCENARIOS,REPS,build,side_comparisons,fail_unless

FROZEN_TAG='iotj-v3-f01-frozen'
REPLAY_TAG='iotj-v3-f01-replay-r02'
SEED=28122028
METHOD_BASE='0187bf68aa80d5e44b667f210957487c362390fb'
EXPECTED={'id':'IoTJ-V3-F01-r01','stage':'F01','formal_evaluation':True,'seed':SEED,
    'history_repetitions_per_scenario':REPS,'scenarios':list(SCENARIOS),'primary_scenarios':['smooth','delay'],
    'candidate':'A_LATE','reference':'E_LATE','historical_regret_threshold_s_per_round':.1,
    'minimum_saved_queries':30,'maximum_wait_increase_s_per_round':.01,
    'interval':'paired_t_95_two_sided','decision':'all_four_upper_endpoints_strictly_below_margins',
    'fixed_budget_diagnostic':120,'dev_configuration_sha256':EXPECTED_CONFIG,
    'frozen_method_commit':METHOD_BASE,'development_evidence_tag':'iotj-v3-v32-r01',
    'frozen_input_label':FROZEN_TAG,'worker_count':4}


def git(*a):
    return subprocess.check_output(['git',*a])


def validate(dev,settings):
    validate_dev(dev)
    fail_unless(json.loads(settings)==EXPECTED,'formal configuration drift')
    fail_unless(git('show',FROZEN_TAG+':configs/v3/f01.json')==settings,'settings differ from frozen tag')
    fail_unless(not git('status','--porcelain').strip(),'clean source required')
    head=git('rev-parse','HEAD').decode().strip()
    fail_unless(head==git('rev-parse',REPLAY_TAG+'^{commit}').decode().strip(),'use frozen execution commit')
    git('diff','--exit-code',METHOD_BASE,'--','src/delivery/v3/model.py','src/delivery/v3/policy.py',
        'src/delivery/v3/risk.py','src/delivery/v3/run.py','configs/v3/dev.json')
    return head


def analysis(out,data,all_summaries=True):
    gates,rows,examples,verdict=build(data)
    table(out/'primary_gates.csv',gates)
    table(out/'paired.csv',rows)
    table(out/'examples.csv',examples)
    table(out/'side_comparisons.csv',side_comparisons(data))
    (out/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n',encoding='utf-8')
    if all_summaries:
        table(out/'summary.csv',summarize_rows(data,reps=REPS))
        table(out/'contrasts.csv',contrasts(data,reps=REPS,interpretation='F01 secondary diagnostic'))


def execute(dev,settings,out):
    head=validate(dev,settings)
    cfg=json.loads(settings)
    out.mkdir()
    (out/'trace').mkdir()
    (out/'f01.json').write_bytes(settings)
    (out/'dev.json').write_bytes(dev)
    with ProcessPoolExecutor(max_workers=cfg['worker_count']) as pool:
        jobs=[(s,str(out),SEED,REPS,'F01') for s in SCENARIOS]
        tasks=[pool.submit(replay_scenario,*a) for a in jobs]
        batch=[x.result() for x in tasks]
    data=[r for x in batch for r in x[0]]
    stat=[r for x in batch for r in x[1]]
    provenance=[r for x in batch for r in x[2]]
    fail_unless(batch[0][3]==batch[3][3],'reversal policy saw different inputs')
    fail_unless(all(a['history']==b['history'] for a,b in zip(batch[0][2],batch[3][2],strict=True)),
                'reversal does not share smooth history')
    ntrace=sum(x[4] for x in batch)
    fail_unless(ntrace==847000 and len(data)==87000 and len(provenance)==1000,'formal inventory differs')
    table(out/'runs.csv',data)
    table(out/'timing.csv',stat)
    table(out/'scenario_wall.csv',[dict(scenario=s,workers=cfg['worker_count'],wall_seconds=b[5])
                                   for s,b in zip(SCENARIOS,batch,strict=True)])
    analysis(out,data)
    manifest=dict(stage='F01',formal_evaluation=True,source=head,frozen_tag=FROZEN_TAG,replay_tag=REPLAY_TAG,
                  seed=SEED,repetitions_per_scenario=REPS,rows=len(data),trace_rows=ntrace,
                  independent_histories=750,history_inputs=provenance,
                  reversal_shares_smooth_history=True,runtime=[platform.python_version(),np.__version__,scipy.__version__],
                  settings_sha256=hashlib.sha256(settings).hexdigest(),dev_sha256=hashlib.sha256(dev).hexdigest(),
                  measured_wire_bytes=False)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('F01 OK',len(data),'results and',ntrace,'trace rows',flush=True)
    print((out/'verdict.json').read_text(),flush=True)


def summarize(out):
    with (out/'runs.csv').open(encoding='utf-8') as f:
        data=list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as d:
        scratch=Path(d)
        analysis(scratch,data)
        for x in scratch.iterdir():
            fail_unless(x.read_bytes()==(out/x.name).read_bytes(),'analysis changed for '+x.name)
    print('F01 SUMMARY OK')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='cmd',required=True)
    run=subs.add_parser('run')
    run.add_argument('--config',type=Path,required=True)
    run.add_argument('--dev-config',type=Path,required=True)
    run.add_argument('--out',type=Path,required=True)
    subs.add_parser('summarize').add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='run':
        execute(a.dev_config.read_bytes(),a.config.read_bytes(),a.out)
    else:
        summarize(a.run)


if __name__=='__main__':
    main()
