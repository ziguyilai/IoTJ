"""Read-only replay at recorded states. No rollout, tuning or evaluation on new trajectories."""
import json
from collections import Counter
from itertools import combinations, product
from functools import lru_cache
import numpy as np
import torch
from delivery.evaluation import digest
from delivery.planning import features
from delivery.simulator import View, Visible
from delivery.ppo import Actor
from delivery.value import Value
from .common import check, dump, finish, read, rows, sha, table
from .exact import Exact

FIELDS='root method shift t b_before classes selected optimal R_exec R_star gap'.split()
DIFF=FIELDS[:4]+['field','observed','expected','abs_error']
ROOTDIR='IoTJ_E02_20261220_01'


@lru_cache(None)
def subsets(n,u):
    actions=[s for i in range(u+1) for s in combinations(range(1,n+1),i)]
    indicator=np.array([[j in s for j in range(1,n+1)] for s in actions],float)
    bits=np.array(list(product(range(2),repeat=n)),int)
    return actions,indicator,bits


def verify_slot(view,slot,decision,tol):
    b=view.b
    u=min(view.c,b,len(view.items))
    ids=[i.id for i in view.items]
    check(ids==list(range(1,len(ids)+1)), 'unexpected request ordering')
    bands,low,high=[json.loads(decision[f]) for f in ('item_bounds','p_low','p_high')]
    check([low,high]==[x[b-u:b][::-1] for x in json.loads(decision['curves'])], 'price slice')
    old=tuple(json.loads(slot['executed_ids']))
    # Independent all-vertex check on the original, per-item objective.
    actions,mask,bits=subsets(len(ids),u)
    vals=np.asarray(bands)[np.arange(len(ids)),bits]
    pay=mask@vals.T
    regret=np.zeros(len(actions))
    for price in (low,high):
        net=pay-np.array([sum(price[:len(a)]) for a in actions])[:,None]
        regret=np.maximum(regret,(net.max(0)-net).max(1))
    star=float(regret.min())
    opt=sorted(a for a,r in zip(actions,regret) if r-star<=tol)
    sol=Exact(ids,ids,bands,b,view.c,low,high,view.t==view.T)
    err=max(abs(max(sol.action(a)[0])-r) for a,r in zip(actions,regret))
    check(err<=tol and abs(star-sol.minimum)<=tol and sol.choice in opt,'all-action mismatch')
    r=float(regret[actions.index(old)])
    check(abs(r-float(decision['R_executed']))<=tol, 'executed score')
    gap=r-star
    return dict(root=int(slot['root']), method=slot['run_id'].rsplit('-',1)[1],
                shift=int(slot['shift_id']),t=view.t,b_before=b,classes=''.join(i.cls for i in view.items),
                selected=old,optimal=opt,R_exec=r,R_star=star,gap=gap),dict(
                exact_choice=sol.choice,strict_optimal=sol.optimal(),error=float(err),actions=len(actions))


def load_model(index,archive,root,method,p,prof,H):
    row=index[root,method]
    file=(archive/row['file']).resolve()
    check(file.parent==(p/method).resolve(),'checkpoint path')
    h=sha(file)
    meta=read(p/method/'run_manifest.json')
    check(h==row['sha256']==meta['learning']['selected_checkpoint_sha256'],'checkpoint digest')
    check(all(m['checkpoint']==file.name for m in read(p/method/'metrics.json')),'selection')
    net=Value(prof['K'],H) if method=='GUIDED' else Actor(8 if method=='PPO' else 10,prof['c'])
    state=torch.load(file,map_location='cpu',weights_only=True)
    net.load_state_dict(state['net'],strict=True)
    return net.eval().requires_grad_(False),h


def infer(model,method,view,stats,H,decision,slot):
    x,z=features(view,stats,H,method!='PPO')
    args=torch.tensor([x]),torch.tensor([z])
    if method=='GUIDED':
        actual=model(*args)[0].tolist()
        expected=json.loads(decision['curves'])
        check(np.shape(actual)==np.shape(expected)==(2,view.K),'heads')
        err=float(np.max(np.abs(np.subtract(actual,expected))))
        mismatch=False
    else:
        seq=model(*args,torch.tensor([view.b]),view.K)[0][0].tolist()
        actual=[view.items[j-1].id for j in seq if j>0]
        expected=json.loads(slot['ordered_proposal'])
        err=0.0
        mismatch=actual!=expected
    return err,mismatch,dict(x=x,z=z,b=view.b,K=view.K,actual=actual,reference=expected)


def keyed(rows_in):
    out={}
    for r in rows_in:
        k=int(r['root']),r['method'],int(r['shift']),int(r['t'])
        check(k not in out, f'duplicate {k}')
        out[k]=r
    return out


def compare_files(observed,expected,out,tol):
    # Both files are opened after independent calculations have been written and closed.
    a,b=keyed(rows(observed)),keyed(rows(expected))
    diffs=[]
    max_error=0.
    for key in sorted(a.keys()&b.keys()):
        for field in FIELDS[4:]:
            x,y=a[key][field],b[key][field]
            error=None
            if field in ('R_exec','R_star','gap'):
                error=abs(float(x)-float(y))
                ok=error<=tol
                max_error=max(max_error,error)
            elif field=='optimal':
                normalize=lambda s: sorted(tuple(sorted(ids)) for ids in json.loads(s))
                ok=normalize(x)==normalize(y)
            elif field=='selected':
                ok=json.loads(x)==json.loads(y)
            else:
                ok=x==y
            if not ok:
                diffs.append(dict(zip(DIFF,(*key,field,x,y,error))))
    missing=[b[k] for k in sorted(b.keys()-a.keys())]
    unexpected=[a[k] for k in sorted(a.keys()-b.keys())]
    table(out/'missing.csv',missing,FIELDS)
    table(out/'unexpected.csv',unexpected,FIELDS)
    table(out/'value_diff.csv',diffs,DIFF)
    return dict(missing=len(missing),unexpected=len(unexpected),value_diff=len(diffs),
                max_audit_error=max_error),next(iter(missing+unexpected+diffs),None)

@torch.inference_mode()
def run(args,state):
    cfg,job,_=state
    tol=cfg['evaluation']['atol_analytic']
    network=cfg['evaluation']['atol_network']
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out,archive=args.out,args.archive
    home=archive/'04_experiments'/ROOTDIR
    selected=archive/'index/selected_weights.csv'
    refs={}
    ledger={archive/name:h for h,name in (s.split('  ',1) for s in
            (archive/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines())}
    def verify(path):
        h=sha(path)
        check(h==ledger[path],str(path))
        refs[str(path.relative_to(archive))]=h
        return path
    weights=[r for r in rows(verify(selected)) if r['role']=='pilot' and int(r['selected'])==1]
    index={(int(r['root']),r['method']):r for r in weights}
    roots=cfg['legacy']['roots']
    check(len(index)==len(weights)==job['selected_checkpoints'] and
          set(index)==set(product(roots,['PPO','PPO_I','GUIDED'])),'different checkpoint inventory')
    misses=[]
    counts=[]
    replays=[]
    test_hashes={}
    test_counts={}
    failures=[]
    total_actions=0
    max_error=0.
    for root in roots:
        p=home/f'{ROOTDIR}-r{root}'
        resolved=read(verify(p/'resolved.json'))
        check(resolved['commit']==cfg['legacy']['E02'] and resolved['root']==root,'archive version')
        prof=resolved['profile']
        H=resolved['protocol']['model']['H']
        data=read(verify(p/'data.json'))
        check(data['fit_split']=='train','statistics source')
        stats={(r['load'],r['cls']):r for r in data['stats']}
        test=read(verify(p/'truth.json'))['test']
        check(digest(test)==data['hashes']['test'],'test digest')
        test_hashes[root]=digest(test)
        test_counts[root]=len(test)
        keys=set(product(range(1,prof['test']+1),range(1,prof['T']+1)))
        trajectories={i+1:digest(tr) for i,tr in enumerate(test)}
        for method in job['methods']:
            dest=out/method/str(root)
            dest.mkdir(parents=True)
            score=method in ('ROLL','TAB','GUIDED')
            loaded=(root,method) in index
            if loaded:
                for name in ('metrics.json','run_manifest.json',index[root,method]['file'].split('/')[-1]):
                    verify(p/method/name)
                net,checkpoint=load_model(index,archive,root,method,p,prof,H)
            def read_slots(name):
                records=rows(verify(p/method/'limited'/name))
                slots={(int(r['shift_id']),int(r['t'])):r for r in records}
                check(len(records)==len(keys) and set(slots)==keys and all(
                    int(r['root'])==root and r['run_id']==f'{p.name}-{method}' and
                    r['timing_mode']=='limited' and r['split']=='test' for r in records),'slot keys')
                return slots
            slots=read_slots('slots.csv')
            decisions=read_slots('decisions.csv') if score else {}
            nmismatch=eligible=nmiss=timeouts=0
            error=0.
            first=None
            diagnostics=[]
            predictions=[]
            for shift,t in sorted(keys):
                slot=slots[shift,t]
                decision=decisions.get((shift,t))
                record=test[shift-1][t-1]
                check((record['shift'],record['t'])==(shift,t) and
                      slot['trace_hash']==trajectories[shift], 'trajectory join')
                # Build a new whitelist. Hidden fields never cross this boundary.
                items=tuple(Visible(x['id'],x['cls'],x['a']) for x in record['items'])
                b=int(slot['b_before'])
                view=View(t,prof['T'],record['load'],prof['c'],b,prof['K'],items)
                u=int(slot['u'])
                check(u==min(b,view.c,len(items)) and not int(slot['invalid']),'invalid slot')
                check(b==(view.K if t==1 else int(slots[shift,t-1]['b_after'])),'balance')
                eligible+=u>0
                timeouts+=int(slot['timeout'])
                if score:
                    check(decision['load']==view.load and json.loads(decision['item_bounds'])==
                          [stats[view.load,i.cls]['interval'] for i in items],'item bounds')
                    row,info=verify_slot(view,slot,decision,tol)
                    total_actions+=info['actions']
                    max_error=max(max_error,info['error'])
                    diagnostics.append(dict(**row,**info,u=u))
                    if u>0 and row['gap']>tol:
                        misses.append(row)
                        nmiss+=1
                if loaded:
                    err,diff,obs=infer(net,method,view,stats,H,decision,slot)
                    error=max(error,err)
                    nmismatch+=diff
                    predictions.append(dict(shift=shift,t=t,b_before=b,output=obs['actual'],
                                       expected=obs['reference'],abs_error=err if score else 'N/A',ordered_mismatch=int(diff)))
                    if first is None and (diff or err>network):
                        first=dict(root=root,method=method,shift=shift,t=t,**obs)
                        failures.append(first)
                        dump(dest/'first_difference.json',first)
            if score:
                table(dest/'slot_audit.csv',diagnostics)
                counts.append(dict(root=root,method=method,total=len(slots),eligible=eligible,
                              misses=nmiss,rate=nmiss/eligible,timeouts=timeouts))
            if loaded:
                table(dest/'predictions.csv',predictions)
                replays.append(dict(root=root,method=method,checkpoint_hash=checkpoint,n_slots=len(keys),
                               max_abs_error=error if score else 'N/A',ordered_mismatch=nmismatch if not score else 'N/A',
                               first_difference=first or 'none',passed=first is None))
    table(out/'misses.csv',misses,FIELDS)
    table(out/'denominators.csv',counts)
    table(out/'replay.csv',replays)
    # The expected audit file is not touched before this point.
    comparison,first=compare_files(out/'misses.csv',args.expected,out,tol)
    refs['audit_csv']=sha(args.expected)
    hist=dict(Counter(r['method'] for r in misses))
    guided=[r for r in misses if r['method']=='GUIDED']
    sizes=Counter(len(r['selected']) for r in guided)
    one=all(all(len(s)==1 for s in r['optimal']) for r in guided)
    passed=(hist==job['misses'] and not failures and first is None and sizes=={0:61,2:20}
            and one and all(r['total']==2048 for r in counts))
    summary=dict(passed=passed,**comparison,misses=hist,denominators=counts,
             guided_action_sizes=dict(sizes),guided_always_one=one,score_error=max_error,
             max_head_error=max(r['max_abs_error'] for r in replays if r['method']=='GUIDED'),
             ordered_mismatch=sum(r['ordered_mismatch'] for r in replays if r['method']!='GUIDED'),
             hashes=[r['checkpoint_hash'] for r in replays],test_hashes=test_hashes,
             test_counts=test_counts,actions=total_actions,replayed=sum(r['n_slots'] for r in replays),
             observed_fields=['t','T','load','c','b_before','K','item.id','item.cls','item.a','train statistics'])
    finish(args,state,summary,dict(selector='exact_item',root=roots,refs=refs,
        reused_from_run_id=ROOTDIR,first_divergence=(failures or [first or 'none'])[0]))
