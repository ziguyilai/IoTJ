"""E02 output audit and descriptive summaries. No training or model choice here."""
import csv,json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch as th
from delivery.oracle import means
from delivery.planning import table,LOAD,CLS
from delivery.evaluation import write,dump,digest
from delivery.io import sha,read
from delivery.ppo import Actor
from delivery.value import Value

th.set_num_threads(1)
D,J,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=False)
methods=read('configs/experiments.json')['runs'][2]['methods']
p=read('configs/protocol.json')
def csvrows(f):
    with f.open() as handle:
        return list(csv.DictReader(handle))
def numeric(x,y):
    assert abs(x-y)<1e-8,(x,y)
def check_raw(f):
    with f.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()
m=p['model']
assert m['q']==.75 and m['stay_probability']==.85
actual={(LOAD[l],k):float(g) for (l,k),g in means(m).items()}
truth=table(np.array([[.85,.15],[.15,.85]]),m['class_weights'],{k:(v,v) for k,v in actual.items()},2,4,6,8)
def compare_files(x,y):
    for file in x.rglob('*'):
        if file.is_file() and file.suffix=='.pt':
            target=y/file.relative_to(x)
            a,b=[th.load(k,weights_only=True) for k in [file,target]]
            assert all(th.equal(a['net'][key],b['net'][key]) for key in a['net'])
            weights.append(sha(file)==sha(target))
def keys(rows):
    return [(x['root'],x['shift_id'],x['trace_hash']) for x in rows]
def verify_learn(path,name,stats,raw,slots,meta):
    logs=csvrows(path/'learning.csv')
    val=[r for r in logs if r['val_metric']]
    row=min(val,key=lambda x:float(x['val_metric']))
    assert len(val)==8 and row['checkpoint_id']==meta['checkpoint']
    for r in val:
        validation.append(dict(method=name,**r))
    guided=name=='GUIDED'
    model=Value(6,10) if guided else Actor(8 if name=='PPO' else 10,2)
    model.load_state_dict(th.load(path/meta['checkpoint'],weights_only=True)['net'])
    model.eval()
    encoded=[]; context=[];bud=[]
    for tr in raw:
        for s in tr:
            ix=len(encoded)
            bud.append(int(slots[ix]['b_before']))
            tensor=[]
            for item in s['items']:
                k=item['cls']
                st=stats[s['load'],k]
                feat=[float(k==c) for c in 'ABCD']+[item['a']/10,st['mean_d']/10,st['mean_b']/10]
                if name!='PPO':
                    feat+=[v/10 for v in st['interval']]
                tensor.append(feat+[0.])
            encoded.append(tensor)
            context.append([float(s['load']=='calm'),float(s['load']=='busy'),s['t']/8,.5,4.])
    x,z,b=th.tensor(encoded),th.tensor(context),th.tensor(bud)
    enc=model.encoder(x)
    if guided:
        saved=csvrows(path/'unlimited/decisions.csv')
        diff=float(np.max(np.abs(model(x,z).numpy()-np.array([json.loads(r['curves']) for r in saved]))))
        assert diff<=1e-5,diff
        return dict(max_curve_difference=diff)
    # Explicit reconstruction without calling Actor.forward, matching prior selected prefix.
    states=model.trunk(th.cat((enc.sum(1),z,(b/6)[:,None]),1))
    mask=th.zeros(len(x),4,dtype=th.bool)
    running=b>0
    decisions=[[] for _ in range(len(x))]
    for j in range(2):
        active=running & (b>j)
        ctx=th.cat([states,(enc*mask.unsqueeze(-1)).sum(1)],1)
        logits=th.stack([model.score(th.cat((enc[:,i],ctx),1))[:,0] for i in range(4)],1)
        logits[mask]=-th.inf
        stop=model.stop(ctx).flatten()
        best,idx=logits.max(1)
        choose=active & (best>stop)
        if j==0:
            diff=stop[active]-best[active]
            info=dict(eligible=int(active.sum()),stop_first=int((diff>=0).sum()),min_stop_gap=float(diff.min()),
                      max_stop_gap=float(diff.max()),mean_stop_probability=float(th.softmax(th.cat((stop[:,None],logits),1),1)[active,0].mean()),
                      max_joint_error=max(float(r['max_logprob_error']) for r in logs))
        for i in choose.nonzero().flatten().tolist():
            decisions[i].append(int(idx[i])+1)
        mask[choose,idx[choose]]=True
        running=choose
    assert decisions==[json.loads(z['ordered_proposal']) for z in slots]
    return info

metrics=[];validation=[];coverage=[];intervals=[];weights=[];checks=[];timings={}; allW={};paired=[]
with th.no_grad():
 for root in (1103,2207):
    x=D/(D.name+'-r'+str(root))
    y=J/(J.name+'-r'+str(root))
    assert sha(x/'truth.json')==sha(y/'truth.json')
    raw=read(x/'truth.json')
    data=read(x/'data.json')
    stats={(d['load'],d['cls']):d for d in data['stats']}
    assert all(data['hashes'][k]==digest(tr) for k,tr in raw.items())
    assert len(raw['test'])==256 and len(raw['train'])==512
    assert len(set(map(tuple,read(x/'external_streams.json'))))==4608
    for k,d in stats.items():
        rows=[i for tr in raw['train'] for s in tr for i in s['items'] if (s['load'],i['cls'])==k]
        assert len(rows)==d['n']==d['checkpoints'][-1]
        for col in ['D','B']:
            numeric(sum(i[col] for i in rows)/len(rows),d['mean_'+col.lower()])
        lo,hi=d['interval']
        intervals.append(dict(root=root,**d,true_mean=actual[k],covered=int(lo<=actual[k]<=hi),width=hi-lo))
    expected=[(str(root),str(i+1),digest(tr)) for i,tr in enumerate(raw['test'])]
    assert len(set(expected))==256
    for name in methods:
        path=x/name
        man=read(path/'run_manifest.json')
        assert man['status']=='completed' and man['data']['trajectory_sha256']==data['hashes']
        for f in man['files']:
            assert check_raw(path/f['relative_path'])==f['sha256']
        compare_files(path,y/name)
        for meta in read(path/'metrics.json'):
            mode=meta['timing_mode']
            sub=path/mode
            req,slots,shifts=[csvrows(sub/(f+'.csv')) for f in ('requests','slots','shifts')]
            assert (len(req),len(slots),len(shifts))==(8192,2048,256)
            assert keys(shifts)==expected
            cold=0;zero_calls=0
            for i,(tr,sh) in enumerate(zip(raw['test'],shifts)):
                b=6;W=base=0
                for t,s in enumerate(tr):
                    idx=8*i+t
                    slot=slots[idx]
                    assert int(slot['b_before'])==b and int(slot['t'])==t+1
                    acts=json.loads(slot['executed_ids'])
                    overtime=mode=='limited' and float(slot['elapsed_ms'])>50
                    assert int(slot['timeout'])==overtime and acts==([] if overtime else json.loads(slot['proposed_ids']))
                    assert len(acts)==len(set(acts))<=min(b,2) and set(acts)<={1,2,3,4}
                    b-=len(acts)
                    assert int(slot['b_after'])==b
                    one=0
                    for j,a in enumerate(s['items']):
                        r=req[4*idx+j]
                        used=j+1 in acts
                        w0=max(0,a['B']-a['D'])
                        delta=max(0,a['B']-max(a['a'],a['D'])) if used else 0
                        assert int(r['wait'])==w0-delta and int(r['saving_realized'])==delta
                        assert int(r['extra_bytes'])==1024*used and int(r['selected'])==used
                        one+=w0-delta; base+=w0
                        zero_calls+=int(used and not delta)
                    assert one==int(slot['wait_total'])
                    W+=one
                assert [int(sh[q]) for q in ('wait_total','passive_total','saved_total','calls','extra_bytes')]==[W,base,base-W,6-b,1024*(6-b)]
                cold+=b==6
            # Full clean retraining, compare all executed actions including original order.
            rerun=csvrows(y/name/mode/'slots.csv')
            assert len(rerun)==len(slots) and all(all(a[k]==b[k] for k in ('trace_hash','b_before','ordered_proposal','executed_ids','wait_total','b_after')) for a,b in zip(slots,rerun))
            allW[mode,root,name]=np.array([int(r['wait_total']) for r in shifts])
            timings[mode,root,name]=[float(r['elapsed_ms']) for r in slots]
            numeric(meta['mean'],np.mean(allW[mode,root,name]))
            metrics.append(dict(**meta,zero_call_shifts=cold,zero_gain_calls=zero_calls))
            if mode=='unlimited' and name in ('PPO','PPO_I','GUIDED'):
                checks.append(dict(root=root,method=name,**verify_learn(path,name,stats,raw['test'],slots,meta)))
            if mode=='limited' and name in ('TAB','GUIDED','ROLL'):
                for row in csvrows(sub/'decisions.csv'):
                    t=int(row['t'])
                    lo,hi=np.array(json.loads(row['curves']))
                    assert (lo<=hi).all() and (np.diff(lo)<=0).all() and (np.diff(hi)<=0).all()
                    target=truth[8-t,LOAD.index(row['load']),0]
                    if t==8:
                        assert not hi.any()
                        continue
                    coverage.append(dict(root=root,method=name,shift=int(row['shift_id']),t=t,
                      positions=6,covered=int(((lo<=target+1e-9)&(target<=hi+1e-9)).sum()),
                      width=float(np.mean(hi-lo)),lower=lo.tolist(),upper=hi.tolist(),truth=target.tolist()))
    for mode in ('limited','unlimited'):
        for i,q in enumerate(expected):
            paired.append(dict(root=root,shift_id=i+1,trace_hash=q[2],timing_mode=mode,
                **{name:int(allW[mode,root,name][i]) for name in methods}))
assert len(weights)==48
report=[]
for name in methods:
    z=[r for r in metrics if r['method']==name and r['timing_mode']=='limited']
    ms=sum((timings['limited',root,name] for root in [1103,2207]),[])
    report.append(dict(method=name,r1103=z[0]['mean'],r2207=z[1]['mean'],W=np.mean([r['mean'] for r in z]),
        tail95=np.mean([r['p95'] for r in z]),mean_calls=sum(r['calls'] for r in z)/512,
        calls=sum(r['calls'] for r in z),no_saving=sum(r['zero_gain_calls'] for r in z),
        zero_call_shifts=sum(r['zero_call_shifts'] for r in z),p50_ms=np.median(ms),p95_ms=np.percentile(ms,95),
        p99_ms=np.percentile(ms,99),max_ms=max(ms),timeouts=sum(r['timeouts'] for r in z)))
diffs=[]
rng=np.random.default_rng(np.random.SeedSequence([78011,9]))
roots=rng.integers(2,size=(2000,2,1))
ids=rng.integers(256,size=(2000,2,256))
for ref in ('ROLL','TAB','PPO_I'):
    delta=np.array([allW['limited',r,ref]-allW['limited',r,'GUIDED'] for r in (1103,2207)])
    lo,hi=np.percentile(delta[roots,ids].mean((1,2)),[2.5,97.5])
    diffs.append(dict(reference=ref,tested='GUIDED',r1103=delta[0].mean(),r2207=delta[1].mean(),
        mean=delta.mean(),lo95=lo,hi95=hi,better=int((delta>0).sum()),equal=int((delta==0).sum()),worse=int((delta<0).sum())))
cv=[]
for name in ('ROLL','TAB','GUIDED'):
    for root in (1103,2207):
        rows=[r for r in coverage if r['method']==name and r['root']==root]
        cv.append(dict(method=name,root=root,covered=sum(r['covered'] for r in rows),total=6*len(rows),
            fraction=sum(r['covered'] for r in rows)/(6*len(rows)),mean_width=np.mean([r['width'] for r in rows])))
for f,items in [('per_root',metrics),('validation',validation),('coverage',coverage),('bounds',intervals),
                ('summary',report),('paired',paired),('differences',diffs),('coverage_summary',cv)]:
    write(out/(f+'.csv'),items)
dump(out/'checks.json',dict(action_checks=checks,checkpoints_equal=48,identical_checkpoint_files=sum(weights),
    paired_shifts=512,verified_request_rows=262144,verified_slot_rows=65536))
print('AUDIT OK')

