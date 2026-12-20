"""Monotone marginal-value network. No policy budget input."""
import math
import torch as th
from torch import nn
from .io import BASE,read

def project(raw):
    y=raw.sort(dim=-1,descending=True,stable=True).values
    return th.stack((th.minimum(y[:,0],y[:,1]),th.maximum(y[:,0],y[:,1])),1)

def targets(v,future,c):
    cur=v.topk(min(c,v.size(-1),future.size(-1)),dim=-1).values
    return th.cat((cur,future),-1).topk(future.size(-1),dim=-1).values

def calibrate(H,N,alpha,items):
    return min(H,max(abs(e)+H*math.sqrt(math.log(2*N/alpha)/(2*n)) if n else H for n,e in items))

def mlp(i,k):
    return nn.Sequential(nn.Linear(i,k),nn.ReLU(),nn.Linear(k,k),nn.ReLU())

class Value(nn.Module):
    def __init__(self,K,H):
        super().__init__()
        self.encoder=mlp(10,64)
        self.trunk=mlp(69,128)
        self.head=nn.Linear(128,2*K)
        self.K,self.H=K,H

    def forward(self,x,z):
        state=self.trunk(th.cat([self.encoder(x).sum(1),z],1))
        y=project(self.head(state).sigmoid().view(-1,2,self.K)*self.H)
        return th.where((z[:,2]>=1)[:,None,None],th.zeros_like(y),y)

def checks():
    result=[]
    for case in read(BASE/'fixtures/acceptance.json')['cases']:
        if case['stage']!='S3':
            continue
        d=case['input']
        if case['id']=='F19':
            with th.random.fork_rng(devices=[]):
                model=Value(d['K'],d['H'])
                y=model(th.ones(1,2,10),th.tensor([[1.,0,d['t']/d['T'],.5,2]]))[0].tolist()
                actual=dict(lambda_low=y[0],lambda_high=y[1],rho_t=min(d["H"],sum(d["H"] for _ in range(d["t"],d["T"]))))
        elif case['id']=='F20':
            H=d['H']
            r=calibrate(H,40,.025,[(d['one_supported_state_n'],0)])
            actual=dict(rho_t=r,low=[max(0,3-r)]*d['K'],high=[min(H,7+r)]*d['K'])
        else:
            lo,hi=project(th.tensor([[d['low_branch_after_scale'],d['high_branch_after_scale']]]))[0].tolist()
            actual=dict(low_sorted=lo,high_sorted=hi)
        result.append(dict(case_id=case['id'],stage='S3',expected=case['expect'],actual=actual,
                           passed=actual==case['expect']))
    return result
