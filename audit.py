"""Recalculate each action and cost from raw trace. No import from delivery."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction

root=Path(sys.argv[1])
def load(f):
    return json.loads(f.read_text())
def rows(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

truth=load(root/'truth.json')
assert [len(truth[k]) for k in ('train','validation','calibration','test')]==[32,8,16,16]
cases=rows(root/'checks.csv')
assert len(cases)==9 and all(json.loads(c['expected'])==json.loads(c['actual']) for c in cases)
scores=defaultdict(list)
for trace in truth['train']:
    for slot in trace:
        for x in slot['items']:
            scores[slot['load'],x['cls']].append(max(0,x['B']-x['a']))
assert len(scores)==8
rates={k:Fraction(sum(v),len(v)) for k,v in scores.items()}
summary=load(root/'summary.json')
assert {k:digest(v) for k,v in truth.items()}==summary['hashes']
for m in summary['results']:
    name=m['method']+'-'+m['timing_mode']
    directory=root/name
    man=load(directory/'run_manifest.json')
    for row in man['files']:
        f=directory/row['relative_path']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
    shifts,slots,requests=[rows(directory/(k+'.csv')) for k in ('shifts','slots','requests')]
    assert (len(shifts),len(slots),len(requests))==(16,32,64)
    total=calls=0
    for i,(tr,shift) in enumerate(zip(truth['test'],shifts)):
        assert digest(tr)==shift['trace_hash'] and int(shift['shift_id'])==i+1
        used=cost=base=0
        for j,slot in enumerate(tr):
            idx=2*i+j
            v=slots[idx]
            assert int(v['b_before'])==1-used
            rank=[rates[slot['load'],x['cls']] for x in slot['items']]
            want=[] if used or m['method']=='PASS' or max(rank)==0 else [rank.index(max(rank))+1]
            assert json.loads(v['proposed_ids'])==want
            over=m['timing_mode']=='limited' and float(v['elapsed_ms'])>50
            assert int(v['timeout'])==over
            if over:
                want=[]
            assert json.loads(v['executed_ids'])==want
            used+=len(want)
            assert used<=1 and int(v['b_after'])==1-used
            for pos,x in enumerate(slot['items']):
                rec=requests[2*idx+pos]
                chosen=pos+1 in want
                saved=max(0,x['B']-max(x['D'],x['a'])) if chosen else 0
                passive=max(x['B']-x['D'],0)
                assert int(rec['selected'])==chosen and int(rec['wait'])==passive-saved
                assert int(rec['extra_bytes'])==1024*chosen
                base+=passive
                cost+=passive-saved
        assert [int(shift[k]) for k in ('calls','passive_total','wait_total','saved_total','extra_bytes')]==[used,base,cost,base-cost,used*1024]
        calls+=used
        total+=cost
    assert (total,calls)==(m['total'],m['calls'])
    print(name,'verified 64 requests, 16 shifts, W',total,'calls',calls)
for mode in ('limited','unlimited'):
    pairs=rows(root/('paired-'+mode+'.csv'))
    assert [int(x['shift_id']) for x in pairs]==list(range(1,17))
    print(mode,'diff', [int(x['diff_ref_minus_test']) for x in pairs])
