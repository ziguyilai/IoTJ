"""Independent exact backup. Manual transcription of model v2 pp.2-5.
Units of immediate rewards: eighths of one tick. No project imports.
"""
from itertools import product
from pathlib import Path
from fractions import Fraction as F
from math import prod
import sys,json,csv
import numpy as np

S=list(product(range(2),repeat=4))
X=list(product(range(4),repeat=4))
# Probability numerators. Each line has type denominator 40, plan denominator 20.
W=40**4
U=20**4
T=np.array([[17,3],[3,17]],object)
P=np.array([[prod(10+d if i==j else 10-d for i,j,d in zip(a,b,(2,4,7,9)))
             for b in S] for a in S],object)
A=np.array([[[prod((w[k]+(0,0,8+8*i,12-8*i)[k]) for k,i in zip(x,s)) for x in X]
             for s in S] for w in [(7,7,2,4),(5,5,8,2)]],object)
assert (A.sum(2)==W).all() and (P.sum(1)==U).all()
passive=[]; gain=[]
for busy in (0,1):
    p=[]; g=[]
    for D,B,a,cross in [((1,5),(1+2*busy,5+2*busy),1,3),
                        ((1,5),(1+2*busy,5+2*busy),1,1),
                        ((0,2),(3+2*busy,6+3*busy),2,2),
                        ((5,9),(2+2*busy,5+3*busy),2,2)]:
        vals=[(D[i],B[j],cross if i!=j else 4-cross) for i,j in product(range(2),repeat=2)]
        p.append(sum(n*max(0,b-d) for d,b,n in vals))
        g.append(sum(n*max(0,b-max(d,a)) for d,b,n in vals))
    passive.append(p);gain.append(g)
# Uniform plans and equiprobable load are stationary.
base=F(8*sum(A[l,i,j]*sum(passive[l][k] for k in x)
             for l,i,j in np.ndindex(A.shape) for x in [X[j]]),8*32*W)
out=Path(sys.argv[1])
def backup(r,root):
    # Channels: optimal, fixed policy, sum of count regrets, sum of selection regrets.
    action=np.load(out/f'actions_{r}_{root}.npy')
    v=np.zeros((2,16,7,4),object)
    den=8
    saved=[]
    for t in reversed(range(8)):
        # After observing s_t but before next load. Same denominator in F and D.
        future=(T@v.reshape(2,-1)).reshape(v.shape)
        for l in range(2):
            future[l]=(P@future[l].reshape(16,-1)).reshape(16,7,4) if r=='D' else future[l]*U
        den*=20*U
        for l in range(2):
            top=[sorted((gain[l][k] for k in x),reverse=True) for x in X]
            bymask=np.array([[sum(gain[l][k] for j,k in enumerate(x) if m>>j&1)
                            for m in range(16)] for x in X],dtype=np.int64)
            inc=np.array([[sum(g[:n])*(den//8) for n in range(3)] for g in top],object)
            for b in range(7):
                # One row per visible plan, one column per ordered request batch.
                mask=action[t,l,:,b].astype(int)
                n=np.array([i.bit_count() for i in range(16)])[mask]
                z=np.arange(256)[None,:]
                paid=bymask[z,mask].astype(object)*(den//8)
                Q=np.stack([inc[None,:,i]+future[l,:,None,b-i,0] for i in range(min(2,b)+1)],2)
                opt=Q.max(2)
                same=inc[z,n]
                rest=future[l,np.arange(16)[:,None],b-n]
                qty=opt-same-rest[:,:,0]; which=same-paid
                assert qty.min()>=0 and which.min()>=0
                cols=[opt,paid+rest[:,:,1],qty+rest[:,:,2],which+rest[:,:,3]]
                for h,mat in enumerate(cols):
                    if r=='F':
                        # conditional on old plan: average over observed new plan AND batch
                        v[l,:,b,h]=(P*(A[l]@mat.T)).sum(1)
                    else:
                        v[l,:,b,h]=(A[l]*mat).sum(1)*U
        den*=W*U
        assert (v[...,0]-v[...,1]==v[...,2]+v[...,3]).all()
        for l,i,b in np.ndindex((2,16,7)):
            saved.append((t+1,l,i,b,den,*v[l,i,b]))
    with (out/f'exact_{r}_{root}.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['t','load','previous_plan_index','balance','denominator','opt_savings','tab_savings','qty_loss','item_loss'])
        w.writerows(saved)
    a,p,q,i=[F(h,den*32) for h in v[:,:,6].sum((0,1))]
    return dict(passive=base,opt=base-a,tab=base-p,gap=a-p,count=q,item=i)

results={}
for r in 'FD':
    pairs=[backup(r,k) for k in (7013,7043)]
    assert pairs[0]['opt']==pairs[1]['opt']
    pairs.append({k:(pairs[0][k]+pairs[1][k])/2 for k in pairs[0]})
    for key,d in zip(('7013','7043','mean'),pairs):
        d.update(gap_pct=100*d['gap']/d['tab'],vs_opt_pct=100*d['gap']/d['opt'],
                 count_pct=100*d['count']/d['gap'])
        results[r+'_'+key]=d
print('passive/8, gain/8',passive,gain)
with (out/'moments.csv').open('x') as f:
    w=csv.writer(f);w.writerow(['regime_root',*d.keys()])
    for k,z in results.items():
        w.writerow([k,*map(float,z.values())]);print(k,*map(float,z.values()))
info=results['D_mean']['opt']-results['F_mean']['opt']
print('info',float(info))
with (out/'fractions.json').open('x') as f:
    json.dump(dict(result=results,information=info,passive_eighths=passive,gain_eighths=gain),f,default=str,indent=2)
