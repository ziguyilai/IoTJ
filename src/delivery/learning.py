"""Pilot learners. Model forward passes receive only per-slot features and PPO balance."""
import copy,time
import numpy as np
import torch as th
from .io import check,sha
from .planning import features
from .regret import prices,decide
from .simulator import observe,step,Action
from .value import Value,targets
from .ppo import Actor,objective,gae

def batch(traces,prof,stats,H,intervals):
    data=[[features(observe(s,prof['T'],prof['c'],prof['K'],prof['K']),stats,H,intervals)
           for s in tr] for tr in traces]
    return tuple(th.tensor([[row[i] for row in tr] for tr in data],dtype=th.float32) for i in (0,1))

def settle(slots,orders,balances,c,H):
    """Only one whole-slot reward and next budget per environment."""
    ws=[];bs=[]
    for s,ids,b in zip(slots,orders,balances.tolist(),strict=True):
        out=step(s,b,c,Action(s.t,tuple(i for i in ids if i>0),shift=s.shift),H)
        ws.append(sum(r[4] for r in out.rows))
        bs.append(out.balance)
    return th.tensor(ws,dtype=th.float32),th.tensor(bs)

@th.no_grad()
def rollout(net,traces,x,z,prof,H,generator=None):
    B,T=x.shape[:2]
    K=prof['K']
    b=th.full((B,),K)
    records=[]
    for t in range(T):
        a,lp,_,v=net(x[:,t],z[:,t],b,K,generator=generator)
        w,b_next=settle([tr[t] for tr in traces],a.tolist(),b,prof['c'],H)
        records.append((b,a,lp,v,-w))
        b=b_next
    return tuple(th.stack(items,1) for items in zip(*records))

@th.no_grad()
def validate_value(net,traces,x,z,prof,H,stats):
    K,c=prof['K'],prof['c']
    pred=net(x.flatten(0,1),z.flatten(0,1)).view(len(traces),prof['T'],2,K)
    bounds=x[:,:,:,7:9].transpose(-2,-1)*H
    y=targets(bounds[:,1:],pred[:,1:],c)
    mse=(pred[:,:-1]-y).square().mean().item()
    costs=[]
    for tr,ys,intervals in zip(traces,pred.tolist(),bounds.tolist()):
        b=K
        total=0
        for s,q,(lo,hi) in zip(tr,ys,intervals):
            u=min(c,len(s.items),b)
            p=[prices(h,b,u) for h in q]
            d=decide([stats[s.load,item.cls]['interval'] for item in s.items],*p,s.t==prof['T'])
            act=Action(s.t,tuple(i+1 for i in d['S']),shift=s.shift)
            row=step(s,b,c,act,H)
            b=row.balance
            total+=sum(r[4] for r in row.rows)
        costs.append(total)
    return mse,float(np.mean(costs))

def train(name,train_traces,val_traces,stats,prof,H,cfg,seeds,dest):
    start=time.perf_counter()
    guided=name=='GUIDED'
    K,c=prof['K'],prof['c']
    th.manual_seed(seeds['network'])
    gen=th.Generator().manual_seed(seeds['policy'])
    rng=np.random.default_rng(seeds['shuffle'])
    net=Value(K,H) if guided else Actor(8 if name=='PPO' else 10,c)
    opt=th.optim.Adam(net.parameters(),lr=cfg['lr'])
    x,z=batch(train_traces,prof,stats,H,name!='PPO')
    vx,vz=batch(val_traces,prof,stats,H,name!='PPO')
    N,T=x.shape[:2]
    updates=0
    history=[]
    best=float('inf')
    target=None
    if guided:
        target=copy.deepcopy(net).eval().requires_grad_(False)
        xx,zz=x[:,:-1].flatten(0,1),z[:,:-1].flatten(0,1)
        nx,nz=x[:,1:].flatten(0,1),z[:,1:].flatten(0,1)
        bounds=nx[:,:,7:9].transpose(-2,-1)*H
        rounds=cfg['fit_passes']
    else:
        size=cfg['rollout_shifts']
        rounds=N//size
    for iteration in range(1,rounds+1):
        net.train()
        losses=[]
        rollout_wait=None
        if guided:
            y=targets(bounds,target(nx,nz),c)
            dataset=len(y)
            epochs=1
            mb=cfg['batch_size']
            interactions=N*T
        else:
            r=slice((iteration-1)*size,iteration*size)
            b,a,old,v,rewards=rollout(net,train_traces[r],x[r],z[r],prof,H,gen)
            rollout_wait=-rewards.sum(1).mean().item()
            adv=gae(rewards,v,cfg['gae_lambda'])
            ret=adv+v
            adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            xx,zz,bb,aa,lp,ad,rt=(u.flatten(0,1) for u in (x[r],z[r],b,a,old,adv,ret))
            with th.no_grad():
                diff=(net(xx,zz,bb,K,actions=aa)[1]-lp).abs().max().item()
                check(diff<1e-5,'joint likelihood reconstruction')
            dataset=size*T
            epochs=cfg['epochs']
            mb=cfg['minibatch_slots']
            interactions=iteration*size*T
        for _ in range(epochs):
            order=rng.permutation(dataset)
            for i in range(0,dataset,mb):
                ix=order[i:i+mb]
                if guided:
                    loss=(net(xx[ix],zz[ix])-y[ix]).square().mean()
                else:
                    loss=objective(net,xx[ix],zz[ix],bb[ix],K,aa[ix],lp[ix],ad[ix],rt[ix],cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                th.nn.utils.clip_grad_norm_(net.parameters(),cfg['gradient_norm'],error_if_nonfinite=True)
                opt.step()
                updates+=1
                losses.append(loss.item())
        if guided:
            target.load_state_dict(net.state_dict())
        log=dict(trial=1,pass_or_batch=iteration,interactions=interactions,updates=updates,
                 loss=float(np.mean(losses)),rollout_wait=rollout_wait,
                 max_logprob_error=None if guided else diff,
                 val_metric_name='recursive_mse' if guided else 'mean_wait',
                 val_metric=None,val_wait=None,checkpoint_id=None,wall_seconds=None)
        if iteration%(rounds//8)==0:
            net.eval()
            if guided:
                metric,w=validate_value(net,val_traces,vx,vz,prof,H,stats)
            else:
                w=-rollout(net,val_traces,vx,vz,prof,H)[-1].sum(1).mean().item()
                metric=w
            path=dest/f'checkpoint-{iteration:02}.pt'
            th.save(dict(iteration=iteration,net=net.state_dict(),opt=opt.state_dict(),
                         target=target.state_dict() if guided else None,policy=gen.get_state(),
                         shuffle=rng.bit_generator.state,torch=th.get_rng_state()),path)
            log.update(val_metric=metric,val_wait=w,checkpoint_id=path.name)
            if metric<best:
                best=metric
                selected=path
        log['wall_seconds']=time.perf_counter()-start
        history.append(log)
    net.load_state_dict(th.load(selected,weights_only=True)['net'])
    net.eval().requires_grad_(False)
    return net,history,dict(criterion=log['val_metric_name'],selected=selected.name,
        checkpoint_sha256=sha(selected),validation=best,updates=updates,interactions=interactions,
        parameters=sum(p.numel() for p in net.parameters()),train_seconds=time.perf_counter()-start,
        validation_calls=sum(row['val_metric'] is not None for row in history))
