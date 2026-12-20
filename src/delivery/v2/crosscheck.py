"""Independent cross-check of tabular exports, after Z01 and Z02 have both closed."""
import csv
import json
import os
import shlex
from pathlib import Path
from collections import Counter
from .common import rows, read, check, sha


def main():
    base=Path(os.environ['DEST'])
    archive=Path(os.environ['OLD'])
    for task in ('Z01-r02','Z02-r02'):
        p=base/task
        m=read(p/'run_manifest.json')
        check(m['status']=='passed' and m['clean_before_run'],'manifest')
        check(sha(p/'files.csv')==m['evidence_index_sha256'],'index')
        for f in m['files']:
            check(sha(p/f['relative_path'])==f['sha256'],'file')
        argv=shlex.split(os.path.expandvars(m['entry_command']))
        check(Path(argv[-1])==p and '+key+' not in m['entry_command'],'entry path')
        if task.startswith('Z02'):
            check(Path(argv[argv.index('--archive')+1])==archive,'archive arg')
            check(Path(argv[argv.index('--expected')+1]).is_file(),'audit arg')
    old=rows(archive/'04_experiments/IoTJ_E01_20261220_02/grid.csv')
    new=[r for r in rows(base/'Z01-r02/ITEM/cases.csv') if r['case_id'].startswith('G')]
    check(len(old)==len(new)==1452,'grid')
    for i,(a,b) in enumerate(zip(old,new,strict=True),1):
        check(int(a['grid_id'])==i and b['case_id']==f'G{i:04}','ID')
        check([x+1 for x in json.loads(a['S'])]==json.loads(b['old_item']),'legacy IDs')
        for x,y in [('R','old_item_R'),('R_star','R_star'),('gap','gap')]:
            check(abs(float(a[x])-float(b[y]))<=1e-9,'legacy values')
    print('legacy grid 1452 IDs, old actions, R, R_star, gaps agree')
    p=base/'Z02-r02'
    n=0
    for file in sorted(p.glob('*/*/slot_audit.csv')):
        data=rows(file)
        check(len(data)==2048 and all(json.loads(r['strict_optimal'])==json.loads(r['optimal']) for r in data),'all optimal sets')
        n+=len(data)
    check(n==12288,'slot count')
    print('strict and tolerance-based optimal sets agree for',n,'slots')
    misses=rows(p/'misses.csv')
    check(len(misses)==436,'misses')
    print('largest GUIDED gap',max((r for r in misses if r['method']=='GUIDED'),key=lambda r:float(r['gap'])))
    print('verified output hashes, commands and archive references')


if __name__=='__main__':
    main()
