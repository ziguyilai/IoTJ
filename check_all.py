from pathlib import Path
import sys
from delivery.acceptance import fixtures,execute
from delivery.theory import cases,example,f17,f18,error
from delivery.value import checks
from delivery.evaluation import write
from delivery.io import check
path=Path(sys.argv[1])
path.mkdir(parents=True,exist_ok=False)
rows=[]
def record(tag,stage,expected,actual,tol):
    err=error(expected,actual)
    rows.append(dict(run_id=path.parent.name,case_id=tag,stage=stage,input_ref='fixtures/acceptance.json#'+tag,
        expected=expected,actual=actual,abs_error=err,tolerance=tol,passed=err<=tol,failure_detail='' if err<=tol else 'failed'))
for case in fixtures()+cases():
    tag=case['id']
    if tag in ('F17','F18'):
        actual=(f17 if tag=='F17' else f18)(case['input'],path)
    else:
        actual=(execute if case['stage']=='S1' else example)(case)
    record(tag,case['stage'],case['expect'],actual,1e-9)
for row in checks():
    record(row['case_id'],'S3',row['expected'],row['actual'],1e-5)
write(path/'checks.csv',sorted(rows,key=lambda r:r['case_id']))
check(len(rows)==23 and all(r['passed'] for r in rows),'fixture mismatch')
print('23/23 passed')
