"""Predefined descriptive contrasts. Same resampled shifts on both sides."""
import numpy as np
from .common import table, dump, check


def comparisons(out,job,config,observed):
    roots=config['profiles']['dev']['roots']
    random=config['random']
    key=[random['namespace'],config['profiles']['main']['code'],random['bootstrap_root'],
         config['model']['J'],config['model']['m'],random['split']['bootstrap'],
         random['stream']['bootstrap'],0,0,0,0]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
    n=config['profiles']['dev']['evaluation']
    draws=config['evaluation']['bootstrap_draws']
    ix=rng.integers(0,len(roots),(draws,len(roots)))
    jx=rng.integers(0,n,(draws,len(roots),n))
    pairs=[]
    stats=[]
    def compare(beta,mode,kind,left,right):
        diffs=[]
        meta=dict(beta=beta,timing_mode=mode,comparison=kind,left='/'.join(left),right='/'.join(right))
        for root in roots:
            x=observed[beta,root,mode,*left]
            y=observed[beta,root,mode,*right]
            check(x.shape==y.shape==(n,),'incomplete pairs')
            diffs.append(x-y)
            pairs.append(dict(**meta,root=root,mean_left=x.mean(),mean_right=y.mean(),difference=(x-y).mean(),
                       complete=n,missing=0,duplicates=0,changed=int((x!=y).sum())))
        a=np.stack(diffs)
        boot=a[ix[:,:,None],jx].mean((1,2))
        lo,hi=np.quantile(boot,[.025,.975],method='linear')
        stats.append(dict(**meta,difference=a.mean(),low=lo,high=hi,roots=len(roots),pairs=a.size))
    for beta in job['beta']:
        for mode in ('limited','unlimited'):
            for reg in job['regimes']:
                for method in ('BASE','ROLL4','TAB_LINE'):
                    for kind,a,b in [('solver','legacy_three_item','exact_item'),
                                     ('group','exact_item','exact_group')]:
                        compare(beta,mode,kind,(reg,method,a),(reg,method,b))
                for method in ('PASS','NOW','STATIC','BASE','ROLL4'):
                    compare(beta,mode,'vs_tab',(reg,method,'none' if method in ('PASS','NOW') else 'exact_group'),
                            (reg,'TAB_LINE','exact_group'))
            for method in ('BASE','ROLL4','TAB_LINE'):
                for selector in job['selectors']:
                    compare(beta,mode,'D_minus_F',('D',method,selector),('F',method,selector))
    table(out/'paired.csv',pairs)
    table(out/'contrasts.csv',stats)
    dump(out/'resampling.json',dict(key=key,replicates=draws,algorithm='PCG64: uniform root index (B,R), then shift (B,R,N)',
                method='percentile linear, paired, reuse identical indices across contrasts',
                unit='tick/shift',role='exploratory dev only; no primary test',n=n,roots=roots))
    return stats
