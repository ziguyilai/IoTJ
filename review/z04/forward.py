"""Second calculation: order statistics then forward probability flow."""
import csv,sys,json
from pathlib import Path
from itertools import product
import numpy as np

Z,out=map(Path,sys.argv[1:])
m=json.loads((Z/'resolved.json').read_text())['protocol']['model']
S=np.array(list(product([0,1],repeat=4)))
X=np.array(list(product(range(4),repeat=4)))
L=np.array([[.85,.15],[.15,.85]])
P=np.prod(np.where(S[:,None]==S[None,:],m['rho'],0)+(1-np.array(m['rho']))/2,axis=2)
w0=np.zeros((2,4));w1=w0.copy()
for l,k in np.ndindex(w0.shape):
    c=m['classes']['ABCD'[k]]
    p={'q':m['q'],'1-q':1-m['q']}.get(c['cross'],c['cross'])
    for i,j in np.ndindex(2,2):
        mass=.5*(p if i!=j else 1-p)
        b,d=c['B'][l][j],c['D'][i]
        w0[l,k]+=mass*max(b-d,0)
        w1[l,k]+=mass*max(min(b,c['a'])-d,0)
g=(w0-w1)[:,X]
rank=np.sort(g,axis=2)[:,:,::-1][:,:,:2]
M=np.array([[(mask>>j)&1 for j in range(4)] for mask in range(16)])
batch_wait=w0[:,X].sum(2)
best=np.pad(rank.cumsum(2),((0,0),(0,0),(1,0)))
def law(beta):
    prob=np.ones((2,16,256))
    for j in range(4):
        mix=np.array([[0,0,.4+.4*s,.6-.4*s] for s in S[:,j]])
        prob*=((1-beta)*np.array(m['class_weights'])[:,None,:]+beta*mix)[:,:,X[:,j]]
    assert np.max(abs(prob.sum(2)-1))<1e-12
    return prob
def prices(r,A):
    p=np.zeros((8,2,16,6))
    for t in range(6,-1,-1):
        for l in range(2):
            shape=(16,256)
            vals=np.concatenate((np.broadcast_to(rank[l],shape+(2,)),
                                 np.broadcast_to(p[t+1,l,:,None,:],shape+(6,))),axis=-1)
            vals=np.sort(vals,axis=2)[:,:,::-1][:,:,:6]
            if r=='F':
                nxt=np.einsum('ij,ix,jxb->ib',P,A[l],vals)
            else:
                nxt=P@np.einsum('ix,ixb->ib',A[l],vals)
            p[t]+=L[:,l,None,None]*nxt
    return np.pad(p.cumsum(3),((0,0),(0,0),(0,0),(1,0)))
def forward(r,A,V,root,detail):
    # State mass prior to current requests: load, previous plan, remaining budget.
    mass=np.zeros((2,16,7));mass[:,:,6]=1/32
    mask=None if root==0 else np.load(out/f'actions_{r}_{root}.npy')
    total=np.zeros(6)
    raw=np.zeros((8,2,16,7,256,3))
    for t in range(8):
        assert abs(mass.sum()-1)<1e-12
        after=np.zeros_like(mass)
        stage=np.zeros(6)
        for l,b in np.ndindex(2,7):
            old=mass[l,:,b,None]*A[l]
            prob=P.T@old if r=='F' else old
            B=best[l,:,:min(b,2)+1]
            q=B[None,:,:]+V[r][t,l,:,None,b::-1][:,:,:B.shape[1]]
            nopt=q.argmax(2)
            x=np.arange(256)
            if root==0:
                n=nopt
                gain=B[x,n]
            else:
                a=mask[t,l,:,b]
                n=M.sum(1)[a]
                gain=(g[l]*M[a]).sum(2)
            qn=q[np.arange(16)[:,None],x,n]
            count=q.max(2)-qn
            select=B[x,n]-gain
            raw[t,l,:,b,:,0]=prob
            raw[t,l,:,b,:,1]=count
            raw[t,l,:,b,:,2]=select
            assert min(count.min(),select.min())>=-1e-12
            stage[:5]+=[np.sum(prob*z) for z in (batch_wait[l]-gain,count,select,n,select>1e-12)]
            for h in range(B.shape[1]):
                post=(prob*(n==h)).sum(1)
                after[l,:,b-h]+=post if r=='F' else post@P
            if r=='D' and not root:
                # Evaluate the delayed optimal decision against F after revealing the new plan.
                qf=B[None,:,:]+V['F'][t,l,:,None,b::-1][:,:,:B.shape[1]]
                for h in range(B.shape[1]):
                    stage[5]+=np.sum((P.T@(old*(n==h)))*(qf.max(2)-qf[:,:,h]))
        mass=np.einsum('lm,lsb->msb',L,after)
        assert abs(mass.sum()-1)<1e-12
        detail.writerow([r,root,t+1,*stage])
        total+=stage
    if root:
        np.savez_compressed(out/f'flow_{r}_{root}.npz',state=raw)
    return total
with (out/'rounds.csv').open('x') as file:
    detail=csv.writer(file)
    detail.writerow(['regime','root_or_0_opt','t','wait','qty_loss','item_loss','calls','p_positive_item_loss','information_loss'])
    A=law(m['beta'])
    V={r:prices(r,A) for r in 'FD'}
    np.savez(out/'continuation.npz',**V)
    result={(r,k):forward(r,A,V,k,detail) for r,k in product('FD',[0,7013,7043])}
    # Negative control only, same declared beta=0; no data or network fitting.
    null=law(0)
    nv={r:prices(r,null) for r in 'FD'}
    assert np.max(abs(nv['F']-nv['D']))<1e-11
    assert all(not v[-1].any() for v in V.values())
z={x['regime_root']:x for x in csv.DictReader((out/'moments.csv').open())}
checks={}
for r,k in product('FD',[7013,7043]):
    a=result[r,k]; o=result[r,0][0]; d=z[f'{r}_{k}']
    diffs=[o-float(d['opt']),a[0]-float(d['tab']),a[1]-float(d['count']),a[2]-float(d['item']),a[0]-o-a[1]-a[2]]
    checks[f'{r}_{k}']=dict(opt=o,tab=a[0],qty=a[1],item=a[2],calls=a[3],residuals=diffs)
    assert max(map(abs,diffs))<1e-10
info=result['D',0][5]
assert abs(info-(result['D',0][0]-result['F',0][0]))<1e-10
checks.update(info_telescoping=info,zero_control_max=float(np.max(abs(nv['F']-nv['D']))))
print(json.dumps(checks,indent=1))
(out/'crosscheck.json').write_text(json.dumps(checks,indent=2))
