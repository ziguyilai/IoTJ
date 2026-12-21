import csv,sys,json,hashlib
from pathlib import Path
old,new=map(Path,sys.argv[1:])
files=lambda p:{x.relative_to(p) for x in p.rglob('*') if x.is_file()}
assert files(old)==files(new)
byte=slot=metrics=0
def strip(x):
    return {k:v for k,v in x.items() if k not in {'elapsed_ms','seconds','decision_ms','p50_ms','p95_ms','max_ms','fit_shared_seconds','verify_seconds','wall_seconds','max_rss_KiB'}}
for f in sorted(files(old)):
    a,b=old/f,new/f
    if f.name in ('run_manifest.json','files.csv'):continue
    if f.name in ['slots.csv','metrics.csv','plans.csv']:
        with a.open() as x,b.open() as y:
            for u,v in zip(csv.DictReader(x),csv.DictReader(y),strict=True):
                assert strip(u)==strip(v),(f,u,v)
                slot+=f.name=='slots.csv'
    elif f.name in ['metrics.json','summary.json']:
        x,y=map(lambda p:strip(json.loads(p.read_text())),(a,b))
        assert x==y,(f,x,y)
        metrics+=1
    else:
        assert a.read_bytes()==b.read_bytes(),f
        byte+=1
print('byte-identical',byte,'slot rows checked',slot,'metric/summary JSON checked',metrics,'other checked tables: metrics.csv plans.csv')
print('Excluded variable timing fields, peak RSS and regenerated hash indexes. No other differences.')
