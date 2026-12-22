"""Reconstruct exogenous traces, training bands, transitions and all fitted prices."""
from pathlib import Path
import itertools,json,sys,math,csv,hashlib
import numpy as np
Z,out=map(Path,sys.argv[1:])
cfg=json.loads((Z/'resolved.json').read_text())['protocol']
assert cfg['profiles']['dev']['roots']==[7013,7043]
S=np.array(list(itertools.product(range(2),repeat=4)))
X=np.array(list(itertools.product(range(4),repeat=4)))
def inputs(src,root,beta):
    streams=json.loads((src/'streams.json').read_bytes())
    for code,(role,n) in enumerate(zip(['train','validation','calibration','evaluation'],[512,128,256,256]),1):
        u={}
        for name,ix in zip(['load','classes','rank','cross','plan_initial','plan_keep','plan_redraw'],[1,2,3,4,11,12,13]):
            key=[202612202,21,root,4,1,11*code,ix,0,0,0,0]
            row=streams[role][name]
            assert row['key']==key
            rng=np.random.default_rng(np.random.PCG64(key))
            assert rng.bit_generator.state==row['before']
            shape={1:(n,8),11:(n,4)}.get(ix,(n,8,4))
            u[name]=rng.random(shape)
            assert rng.bit_generator.state==row['after']
        load=np.logical_xor.accumulate(u['load']>=np.array([.5]+[.85]*7),axis=1)
        keep=u['plan_keep']<[.2,.4,.7,.9]
        plan=np.zeros((n,9,4),int)
        plan[:,0]=u['plan_initial']>=.5
        for j in range(8):plan[:,j+1]=np.where(keep[:,j],plan[:,j],u['plan_redraw'][:,j]>=.5)
        left=plan[:,:8]
        prob=np.array([[.35,.35,.10,.20],[.25,.25,.40,.10]])[load.astype(int)]
        mix=np.array([[0.,0.,.4,.6],[0.,0.,.8,.2]])[left]
        cd=np.cumsum((1-beta)*prob[:,:,None,:]+beta*mix,axis=-1)
        k=(u['classes'][...,None]>=cd[...,:3]).sum(3)
        d=(u['rank']>=.5).astype(int)
        j=d^(u['cross']<np.array([.75,.25,.5,.5])[k])
        ready=np.array([[1,5],[1,5],[0,2],[5,9]])[k,d]
        normal=np.array([[[1,5],[3,7]],[[1,5],[3,7]],[[3,6],[5,9]],[[2,5],[4,8]]])[k,load.astype(int)[...,None],j]
        records=list(map(json.loads,(src/(role+'.jsonl')).read_bytes().splitlines()))
        assert len(records)==n
        for h,tr in enumerate(records):
            assert tr['initial']==plan[h,0].tolist() and len(tr['events'])==8
            for t,e in enumerate(tr['events']):
                assert e['t']==t+1 and e['load']==load[h,t] and e['published']==plan[h,t+1].tolist()
                assert e['retained']==keep[h,t].tolist() and len(e['requests'])==4
                for i,v in enumerate(e['requests']):
                    z=k[h,t,i]
                    assert (v['line'],v['kind'],v['normal'],v['ready'],v['a'])==(i+1,'ABCD'[z],normal[h,t,i],ready[h,t,i],1+int(z>=2))
        if role=='train':train=(load.astype(int),plan,k,normal,ready)
    return train

def build(data,src,r):
    l,s,k,B,D=data
    f=json.loads((src/'fitted.json').read_bytes())
    assert f['training_pool']==hashlib.sha256((src.parent/'train.jsonl').read_bytes()).hexdigest()
    assert f['transition_pairs']==3584
    L=np.ones((2,2)); np.add.at(L,(l[:,:-1],l[:,1:]),1)
    counts=np.ones((2,4)); line=np.ones((4,2,2,4)); P=np.ones((4,2,2))
    a=int(r=='F')
    for j in range(4):
        np.add.at(counts,(l,k[:,:,j]),1)
        np.add.at(line[j],(l[:,1:],s[:,1:8,j],k[:,1:,j]),1)
        np.add.at(P[j],(s[:,a:a+7,j],s[:,a+1:a+8,j]),1)
    for name,t in zip(['load','base','line','plan'],[L,counts,line,P]):
        t/=t.sum(-1,keepdims=True)
        np.testing.assert_array_equal(f['model'][name],t)
    iv=np.zeros((2,4,2));mx=0
    for row in f['stats']:
        i=row['load'];j='ABCD'.index(row['kind']);a=1+int(j>=2)
        pick=(l[...,None]==i)&(k==j)
        b,d=B[pick],D[pick]
        assert len(d)==row['n'] and not row['missing'] and not row['conflict']
        assert abs(np.maximum(0,b-a).mean()-row['now'])<1e-13
        eps=math.sqrt(math.log(6*8*16/.025)/(2*len(b)))
        x=np.arange(a,10)
        h=(d[:,None]<=x).mean(0);v=(b[:,None]>x).mean(0)
        avg=np.maximum(b-np.maximum(a,d),0).mean()
        lo=max(np.maximum(0,h+v-2*eps-1).sum(),avg-10*eps)
        hi=min(np.minimum(1,np.minimum(h,v)+eps).sum(),avg+10*eps)
        mx=max(mx,np.max(abs(np.array(row['interval'])-[lo,hi])))
        iv[i,j]=row['interval']
    assert mx<1e-11
    # Explicit sum over 256 batches. Maximize cumulative savings at each possible split.
    for name in ('BASE','ROLL4','TAB_LINE'):
        fil=json.loads((src/(name+'.json')).read_bytes())
        saved=np.array(fil['values'])
        n=saved.shape[2]
        assert fil['contexts']==([[]] if n==1 else S.tolist())
        transition=np.ones((n,n));pr=np.ones((2,n,256))
        for j in range(4):
            if n==1:pr*=counts[:,None,X[:,j]]
            else:
                transition*=P[j][S[:,None,j],S[None,:,j]]
                pr*=line[j][:,S[:,j]][:,:,X[:,j]]
        value=np.zeros((2,n,2,7))
        result=np.zeros_like(saved)
        for h in range(1,len(saved)):
            updated=np.zeros_like(value)
            for load in range(2):
                gains=np.sort(iv[load,X],axis=1)[:,::-1][:,:2].cumsum(1).transpose(0,2,1)
                v=np.broadcast_to(value[load,:,None,:,:],(n,256,2,7)).copy()
                for q in (1,2):
                    v[:,:,:,q:]=np.maximum(v[:,:,:,q:],value[load,:,None,:,:7-q]+gains[None,:,:,q-1,None])
                if r=='F':
                    y=np.einsum('ij,ix,jxeb->ieb',transition,pr[load],v,optimize=True)
                else:
                    y=np.einsum('ij,jx,jxeb->ieb',transition,pr[load],v,optimize=True)
                updated+=L[:,load,None,None,None]*y
            value=updated
            result[h]=np.diff(value,axis=-1)
        err=float(abs(result-saved).max());assert err<1e-10
        yield name,saved.size,mx,err
with (out/'fit_check.csv').open('x') as file:
    w=csv.writer(file);w.writerow(['scenario','root','regime','method','entries','band_error','price_error'])
    for beta,root in itertools.product([.5,0],[7013,7043]):
        src=Z/('beta05' if beta else 'beta00')/str(root)
        data=inputs(src,root,beta)
        for r in 'FD':
            for values in build(data,src/r,r):w.writerow([beta,root,r,*values])
        print('all four pools, fits & price tables verified',beta,root)
