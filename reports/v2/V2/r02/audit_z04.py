"""Standalone post-run audit from CSV and archived event records. No policy imports."""
from pathlib import Path
import csv,hashlib,json,sys
from collections import Counter
from itertools import product
import numpy as np

root=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir()
def need(ok,why):
    if not ok:raise ValueError(why)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with path.open() as f: return list(csv.DictReader(f))
def dump(name,data):
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader();w.writerows(data)
def read(p):return json.loads(p.read_bytes())
manifest=read(root/'run_manifest.json')
need(sha(root/'files.csv')==manifest['evidence_index_sha256'],'file index')
for item in manifest['files']:
    f=root/item['relative_path']
    need(sha(f)==item['sha256'] and f.stat().st_size==item['byte_count'],str(f))
metrics=rows(root/'metrics.csv')
need(len(set(x['path'] for x in metrics))==len(metrics)==192,'conditions')
seen={}
totals=Counter()
results=[]
deltas=[]
for scenario,r in product(['beta05','beta00'],['7013','7043']):
    home=root/scenario/r
    traces={}
    for split,num in zip(('train','validation','calibration','evaluation'),(512,128,256,256)):
        raw=(home/(split+'.jsonl')).read_bytes().splitlines()
        hashes=[hashlib.sha256(line).hexdigest() for line in raw]
        need(len(hashes)==num and hashes==[a['trace_hash'] for a in rows(home/'traces.csv') if a['split']==split],'data hash')
    stream=read(home/'streams.json')
    keys=[tuple(a['key']) for group in stream.values() for a in group.values()]
    need(len(set(keys))==28 and all(k[1]==21 and k[2]==int(r) for k in keys),'seed keys')
    need(keys==seen.setdefault(r,keys),'common streams')
    test=[json.loads(s) for s in raw]
    for row in [x for x in metrics if x['scenario_id']==scenario and x['root']==r]:
        path=root/row['path']
        slots=rows(path/'slots.csv')
        shifts=rows(path/'shifts.csv')
        requests=rows(path/'requests.csv')
        need((len(requests),len(slots),len(shifts))==(8192,2048,256),'length')
        latency=[]
        for i,(trace,shift) in enumerate(zip(test,shifts)):
            b=6;total=passive=0
            need(int(shift['shift_id'])==i+1 and shift['trace_hash']==hashes[i],'trace')
            for j,e in enumerate(trace['events']):
                k=8*i+j
                s=slots[k]
                v=j+int(row['regime']=='F')
                plan=trace['initial'] if not v else trace['events'][v-1]['published']
                need(json.loads(s['visible_plan'])==plan and int(s['visible_plan_version'])==v,'disclosure')
                need(int(s['shift_id'])==i+1 and int(s['t'])==j+1 and s['trace_hash']==hashes[i],'join')
                ids=json.loads(s['executed_ids'])
                proposal=json.loads(s['proposed_ids'])
                late=row['timing_mode']=='limited' and float(s['elapsed_ms'])>50
                need(ids==([] if late else proposal) and int(late)==int(s['timeout']),'timeout')
                need(len(ids)==len(set(ids))<=min(2,b) and set(ids)<={1,2,3,4},'legal')
                need(b==int(s['b_before']) and b-len(ids)==int(s['b_after']),'balance')
                b-=len(ids)
                w=0
                for line,x in enumerate(e['requests'],1):
                    q=requests[4*k+line-1]
                    w0=max(0,x['normal']-x['ready'])
                    wt=w0-(max(0,x['normal']-max(x['ready'],x['a'])) if line in ids else 0)
                    need((int(q['shift_id']),int(q['t']),int(q['request_id']),int(q['selected']),int(q['wait']))==
                         (i+1,j+1,line,int(line in ids),wt),'settlement')
                    w+=wt;passive+=w0
                need(w==int(s['wait_total']),'slot total')
                total+=w
                latency.append(float(s['elapsed_ms']))
            need(total==int(shift['wait_total']) and b==int(shift['unused']) and passive==int(shift['passive_total']),'shift total')
        traces[row['regime'],row['method'],row['selector'],row['timing_mode']]=shifts
        totals.update(requests=len(requests),slots=len(slots),shifts=len(shifts))
        need(sum(int(x['wait_total']) for x in shifts)==int(row['total']),'overall')
        need(np.percentile(latency,95)==float(row['p95_ms']),'P95')
    for (reg,method,sel,mode),a in traces.items():
        if mode=='limited':
            b=traces[reg,method,sel,'unlimited']
            mismatch=sum(s!=t for s,t in zip(a,b))
            deltas.append(dict(scenario=scenario,root=r,regime=reg,method=method,selector=sel,
                               shift_discrepancies=mismatch))
        if method in ('PASS','NOW','STATIC','BASE'):
            need(a==traces['F',method,sel,mode] or any(int(x['timeout_count']) for x in a+traces['F',method,sel,mode]),'signal-free control')
    print('audited',scenario,r,flush=True)
dump('mode_differences.csv',deltas)
for group in sorted(set((r['beta'],r['regime'],r['method'],r['selector'],r['timing_mode']) for r in metrics)):
    sub=[r for r in metrics if (r['beta'],r['regime'],r['method'],r['selector'],r['timing_mode'])==group]
    need(len(sub)==2,'root pair')
    sub.sort(key=lambda x:x['root'])
    a,b=sub
    total=lambda key:sum(int(row[key]) for row in sub)
    results.append(dict(zip(('beta','regime','method','selector','mode'),group),r7013=a['mean'],r7043=b['mean'],
                        mean=total('total')/512,calls=total('calls')/512,misses=total('misses') if a['misses']!='NA' else 'NA',
                        eligible=total('eligible'),timeouts=total('timeouts'),invalid=total('invalid'),
                        max_root_p95=max(float(z['p95_ms']) for z in sub)))
dump('aggregate.csv',results)
report=dict(**totals,mode_discrepancies=sum(x['shift_discrepancies'] for x in deltas),
            verified_files=len(manifest['files']),status='passed')
(out/'audit.json').write_text(json.dumps(report,indent=2))
print(report)
