"""Z03. Two independent implementations, compared before checking A11 targets."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from .common import check, dump, finish, read, sha, table
from .dynamic import View, dist, rat
from .path_reference import enumerate_two
from .truth import Truth, plans
from .z03_controls import view_probe, cross_tables, bridge


def instance(cfg,inputs,q,beta):
    m=dict(cfg['model'])
    for name in ('J','T','K','c','rho','initial_load','m'):
        m[name]=inputs[name]
    m.update(stay_probability=inputs['load_stay'],q=q,beta=beta)
    return m


def panel(m):
    paths,states,delayed,ref=enumerate_two(m)
    laws={r:Truth(m,r) for r in 'FD'}
    direct={r:Truth(m,r,ordered=True) for r in 'FD'}
    first=[]
    sums=defaultdict(Q)
    spend=defaultdict(Q)
    for l,s0 in product((0,1),repeat=2):
        prior=rat(m['initial_load'][l])/2
        for (s1,),p in plans(m,(s0,)):
            for k,freq in zip(m['class_order'],dist(m,l,s0)):
                if not freq:
                    continue
                mass=prior*p*freq
                raw=states[l,s0,k,s1]
                pooled=delayed[l,s0,k]
                check(raw[0]==mass and pooled[0]==prior*freq,'mass')
                gain=raw[1]/mass
                check(gain==pooled[1]/pooled[0],'signal changes current gain')
                row=dict(q=m['q'],beta=m['beta'],load=m['load_order'][l],s0=s0,
                         kind=k,s1=s1,mass=str(mass),gain=str(gain))
                for r,obs,version,group in [('F',s1,1,raw),('D',s0,0,pooled)]:
                    law=laws[r]
                    signal=(obs,)
                    curve=law.future(1,l,signal)
                    price=group[2]/group[0]
                    check(curve==(price,)==direct[r].future(1,l,signal),'reserve price')
                    check(gain==law.gain[l,k],'mean gain')
                    view=View(1,l,1,version,signal,((1,k,m['classes'][k]['a']),))
                    ids=law.choose(view)
                    check(ids==((1,) if group[1]>group[2] else ()),'decision')
                    sums[r]+=mass*max(gain,price)
                    spend[r]+=raw[1] if ids else raw[2]
                    row.update({r+'_price':str(price),r+'_action':ids,
                                r+'_value':str(max(gain,price))})
                first.append(row)
    check(len(first)==len(states)==32 and paths==8192,'event count')
    check(all(sums[r]==ref[r]==spend[r] for r in 'FD'),'whole shift optimal value')
    gap=sums['F']-sums['D']
    check(gap>=0 and (m['beta']!=0 or gap==0),'information monotonicity')
    prices=[laws['F'].future(1,l,(s,))[0] for l,s in product(range(2),repeat=2)]
    return dict(q=m['q'],beta=m['beta'],paths=paths,first_states=len(first),
                passive=float(ref['passive']),J_F=float(sums['F']),J_D=float(sums['D']),
                wait_F=float(ref['passive']-sums['F']),wait_D=float(ref['passive']-sums['D']),
                G=float(gap),G_fraction=str(gap),rule_C=str(ref['rule_C']),
                J_F_exact=str(sums['F']),J_D_exact=str(sums['D']),
                reference_F=str(ref['F']),reference_D=str(ref['D'])),first,prices


def run(args,state):
    cfg,job,_=state
    check(job['profile']=='analytic' and job['methods']==['DP_TRUE'] and
          job['fixtures']==['A11'] and job['extra_negative_control']=='beta_zero','job')
    fixture=next(s for s in read(args.fixtures)['cases'] if s['id']=='A11')
    d=fixture['input']
    out=args.out
    folder=out/'DP_TRUE'
    folder.mkdir()
    tol=cfg['evaluation']['atol_analytic']
    scenarios=[]
    events=[]
    prices=[]
    keys={}
    for beta in (d['beta'],0):
        for q in d['q']:
            m=instance(cfg,d,q,beta)
            result,states,p=panel(m)
            keys[beta,q]=(result,p)
            scenarios.append(result)
            events.extend(states)
            prices.append(dict(q=q,beta=beta,calm_low=float(p[0]),calm_high=float(p[1]),
                         busy_low=float(p[2]),busy_high=float(p[3]),all_exact=list(map(str,p))))
    table(folder/'first_events.csv',events)
    table(folder/'whole_shift.csv',scenarios)
    table(folder/'prices.csv',prices)
    controls=cross_tables(cfg['model'])
    table(out/'convolution.csv',controls)
    probes,streams=view_probe(instance(cfg,d,.75,d['beta']),cfg['random'])
    table(out/'views.csv',probes)
    replay,groups=bridge(instance(cfg,d,.75,d['beta']))
    table(out/'generator.csv',groups)
    reference=keys[d['beta'],.75][0]
    for r in 'FD':
        check(replay['passive']-replay[r]==Q(reference['J_'+r+'_exact']), 'generated savings')
    check(float(replay['passive'])==reference['passive'],'generated passive wait')
    dump(out/'probe_streams.json',dict(purpose='shape and seed smoke only; fixed quantiles replace draws',
                                     profile_code=0,root=0,streams=streams))
    # Only now take the numerical targets from the handoff.
    target=fixture['expect']
    checks=[]
    def compare(name,val,expected):
        error=abs(val-rat(expected))
        checks.append(dict(test=name,computed=float(val),exact=str(val),expected=expected,
                           abs_error=float(error),passed=error<=rat(tol)))
    beta=d['beta']
    for q,expected in zip(d['q'],target['G_in_q_order'],strict=True):
        r,p=keys[beta,q]
        compare(f'G_{q}',Q(r['G_fraction']),expected)
        compare(f'beta0_{q}',Q(keys[0,q][0]['G_fraction']),0)
        for i,expected_p in enumerate(target['price_calm']+target['price_busy']):
            compare(f'price_{q}_{i}',p[i],expected_p)
    # For a fixed policy the endpoint average equals its value at q=.5 (A11).
    # The policy "take C only, then spend remaining credit" attains this upper bound.
    upper={}
    guarantee={}
    for r in 'FD':
        upper[r]=Q(keys[beta,.5][0]['J_'+r+'_exact'])
        guarantee[r]=min(Q(keys[beta,q][0]['rule_C']) for q in (.25,.75))
        check(guarantee[r]==upper[r],'robust policy certificate')
    compare('B_F_minus_B_D',guarantee['F']-guarantee['D'],target['B_F_minus_B_D_if_only_q025_or_q075'])
    table(out/'acceptance.csv',checks)
    dump(out/'resolved.json',dict(job=job,protocol=cfg,fixture_input=d,negative_beta=0,
         analytic_only=True,control=dict(J=2,m=1,T=3,K=4,c=1,rho=[.2,.9],q=.75,beta=[0,.5,1]),
         fixed_probe='profile 0, root 0, no training or dev draws; see z03_controls.py'))
    failures=[x for x in checks if not x['passed']]
    summary=dict(passed=not failures,fixture='A11',q=d['q'],beta=beta,
        G=[keys[beta,q][0]['G'] for q in d['q']],negative=[keys[0,q][0]['G'] for q in d['q']],
        reserve_prices=list(map(float,keys[beta,d['q'][0]][1])),
        guaranteed={r:str(v) for r,v in guarantee.items()},paths_each=8192,panels=len(scenarios),
        generated_paths=8192,generated_q=.75,generated_wait={k:str(v) for k,v in replay.items()},
        first_events=len(events),view_rows=len(probes),convolution_states=len(controls),
        max_target_error=max(x['abs_error'] for x in checks),tolerance=tol,
        numeric_checks=len(checks),failures=failures,observed_fields=['t','load','balance',
        'visible_plan_version','visible_plan_grid_indices','line','class','a'])
    finish(args,state,summary,dict(selector='DP_TRUE',refs={'fixtures':sha(args.fixtures)},
           disclosure_cutoff={'F':'s_t','D':'s_(t-1)'},first_divergence=failures[0] if failures else 'none'))
