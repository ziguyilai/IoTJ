"""Z01 grid, compatible partitions, fixtures and full per-action diagnostics."""
from itertools import product
from collections import Counter
from .common import read, check, table, finish, sha
from .brute import enumerate_scores
from .exact import Exact, partitions, shared_q
from delivery.regret import decide


def run(args,state):
    cfg,job,_=state
    tol=cfg['evaluation']['atol_analytic']
    grid=job['grid']
    counts=Counter()
    output=args.out
    detail=[]
    cases=[]
    examples=[]
    brute=[]
    max_error=0.0

    def compare(cid,mode,labels,bands,b,c,low,high,terminal):
        nonlocal max_error
        ids=list(range(1,len(labels)+1))
        u=min(b,c,len(ids))
        inputs=(ids,labels,bands,b,c,low,high,terminal)
        ends,witness,star,opts,pick=enumerate_scores(*inputs)
        sol=Exact(*inputs)
        optimal=sol.optimal()
        same=abs(sol.minimum-star)<=tol and optimal==opts and sol.choice==pick
        prev=decide(bands,low,high,terminal)
        old=tuple(i+1 for i in prev['S'])
        old_gap=max(ends[old])-star
        miss=old_gap>tol
        key='grid' if cid.startswith('G') else 'fixture'
        counts[key+'_'+mode]+=1
        if mode=='ITEM' and key=='grid':
            counts['u2']+=u==2
            counts['old_misses']+=miss
            counts['misses_u2']+=miss and u==2
            counts['exact_misses']+=max(ends[sol.choice])-star>tol
        for s,pair in ends.items():
            (rl,rh),(q,e)=sol.action(s)
            err=max(abs(pair[0]-rl),abs(pair[1]-rh),abs(max(pair)-max(rl,rh)))
            max_error=max(max_error,err)
            valid=(len(sol.choice)<=u and set(sol.choice)<=set(ids) and len(set(sol.choice))==len(sol.choice)
                   and len(q)<=u and set(q)<=set(ids) and len(set(q))==len(q))
            ok=same and valid and err<=tol and (q,e)==witness[s][2:]
            counts['illegal']+=not valid
            counts['failures']+=not ok
            counts[key+'_'+mode+'_actions']+=1
            detail.append(dict(case_id=cid,mode=mode,groups=labels,bounds=bands,p_low=low,p_high=high,
                          b=b,c=c,u=u,terminal=terminal,action_ids=s,challenger_ids=q,endpoint=e,
                          R_low=rl,R_high=rh,R_ref=max(pair),R_impl=max(rl,rh),abs_error=err,
                          all_optimal_id_sets=optimal,tie_choice=sol.choice,passed=ok))
            brute.append(dict(case_id=cid,mode=mode,action=s,R_low=pair[0],R_high=pair[1],
                              challenger=witness[s][2],endpoint=witness[s][3],optimal=opts,chosen=pick))
        cases.append(dict(case_id=cid,mode=mode,old_item=old,old_item_R=prev['R'],
                          old_action_under_mode=max(ends[old]),R_star=star,gap=old_gap,
                          best=sol.choice,ties=optimal,vectors=len(sol.ties),second_gap=sol.gap,passed=same))
        return sol,ends,old,old_gap

    index=0
    for n in grid['n']:
        for c,b,bands in product(grid['c'],grid['b'],product(grid['interval_options'], repeat=n)):
            index+=1
            u=min(c,b,n)
            lo=grid['price_low'][:u]
            hi=grid['price_high'][:u]
            compare(f'G{index:04}','ITEM',list(range(n)),bands,b,c,lo,hi,False)
            for j,part in enumerate(partitions(bands)):
                compare(f'G{index:04}-P{j}','GROUP',part,bands,b,c,lo,hi,False)
    fixtures={x['id']:x for x in read(args.fixtures)['cases']}
    for cid in job['fixtures']:
        f=fixtures[cid]
        d=f['input']
        expect=f['expect']
        if f['kind']=='shared_q_support':
            ends,support=shared_q(d['v'],d['g_intercept'],d['g_slope'],d['q_range'])
            actual=dict(dot_at_endpoints=ends,support=support)
            if 'independent_box_support' in expect:
                actual['independent_box_support']=sum(max(w*(a+m*q) for q in d['q_range'])
                  for w,a,m in zip(d['v'],d['g_intercept'],d['g_slope']))
        else:
            bands=[d['LU'][g] for g in d['groups']]
            params=(bands,d['b'],d['c'],d['p_low'],d['p_high'],d['terminal'])
            item=compare(cid,'ITEM',list(range(len(bands))),*params)[0]
            sol,ref,old,gap=compare(cid,'GROUP',d['groups'],*params)
            for j,part in enumerate(partitions(bands)):
                compare(f'{cid}-P{j}','GROUP',part,*params)
            actual={'chosen':list(sol.choice)}
            if 'rows' in expect:
                actual['rows']=[[list(s),*sol.action(s)[0],max(sol.action(s)[0])] for s in ref]
            if 'all_R' in expect:
                actual['all_R']=max(max(sol.action(s)[0]) for s in ref)
            if cid=='A01':
                actual.update(optimal_ID_sets=list(map(list,sol.optimal())),
                     unique_optimal_group_vector=len(sol.ties)==1,second_group_gap=sol.gap,
                     old_three_chosen=list(old),old_three_gap=gap)
            if cid=='A02':
                actual['independent_item_R_for_id1']=max(item.action((1,))[0])
        def equal(a,b):
            if isinstance(b,dict):
                return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in b)
            if isinstance(b,list):
                return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
            return abs(a-b)<=tol
        examples.append(dict(case_id=cid,expected=expect,actual=actual,passed=equal(actual,expect)))
    for method in job['methods']:
        (output/method).mkdir()
    table(output/'scores.csv',detail)
    table(output/'BRUTE/scores.csv',brute)
    for mode in ['ITEM','GROUP']:
        table(output/mode/'cases.csv',[r for r in cases if r['mode']==mode])
    table(output/'fixtures.csv',examples)
    passed=(index==1452 and counts['u2']==234 and counts['old_misses']==counts['misses_u2']==20
            and not counts['exact_misses'] and not counts['failures'] and not counts['illegal']
            and all(r['passed'] for r in examples) and len(examples)==8)
    finish(args,state,dict(passed=passed,**counts,max_error=max_error,actions=len(detail),
           fixtures_passed=sum(r['passed'] for r in examples),tolerance=tol),
           dict(selector=['legacy_three_item','exact_item','exact_group','independent_brute'],
                refs={'fixtures':sha(args.fixtures)}))
