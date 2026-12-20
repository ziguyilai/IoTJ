"""Autoregressive masked policy. Zero denotes STOP, -1 denotes no stochastic step."""
import torch as th
from torch import nn
from .value import mlp
from .io import check

class Actor(nn.Module):
    def __init__(self,width,c):
        super().__init__()
        self.c=c
        self.encoder=mlp(width,64)
        self.trunk=mlp(70,128)
        self.score=nn.Sequential(nn.Linear(256,64),nn.ReLU(),nn.Linear(64,1))
        self.stop=nn.Linear(192,1)
        self.critic=nn.Linear(128,1)

    def forward(self,x,z,b,K,actions=None,generator=None):
        enc=self.encoder(x)
        state=self.trunk(th.cat([enc.sum(1),z,(b/K)[:,None]],1))
        value=self.critic(state).squeeze(1)
        bs,n,_=enc.shape
        picked=th.zeros((bs,n),dtype=th.bool)
        alive=b>0
        lp=th.zeros_like(value)
        entropy=th.zeros_like(value)
        out=[]
        for j in range(min(self.c,n)):
            active=alive & (b>j)
            ctx=th.cat([state,(enc*picked.unsqueeze(-1)).sum(1)],1)
            scores=self.score(th.cat([enc,ctx[:,None].expand(-1,n,-1)],2)).squeeze(2)
            logits=th.cat([self.stop(ctx),scores.masked_fill(picked,-1e9)],1)
            log=th.log_softmax(logits,1)
            prob=log.exp()
            if actions is not None:
                a=actions[:,j]
                check(bool(((a>=0)==active).all()) and bool(((a>=-1)&(a<=n)).all()),'prefix')
            elif generator is None:
                a=logits.argmax(1)
            else:
                a=th.multinomial(prob,1,generator=generator).squeeze(1)
            a=th.where(active,a,-1)
            term=log.gather(1,a.clamp(min=0)[:,None]).squeeze(1)
            if actions is not None:
                check(bool((term>-1e8).all()),'repeated request')
            lp=lp+term*active
            entropy=entropy-(prob*log).sum(1)*active
            picked=picked | (a[:,None]==th.arange(1,n+1))
            alive=a>0
            out.append(a)
        return th.stack(out,1),lp,entropy,value

def gae(rewards,values,lam):
    adv=th.zeros_like(values)
    carry=next_v=0
    for j in reversed(range(values.size(1))):
        carry=rewards[:,j]+next_v-values[:,j]+lam*carry
        adv[:,j]=carry
        next_v=values[:,j]
    return adv

def objective(net,x,z,b,K,a,old,adv,returns,cfg):
    _,lp,h,v=net(x,z,b,K,actions=a)
    ratio=(lp-old).exp()
    clipped=ratio.clamp(1-cfg['clip'],1+cfg['clip'])
    policy=-(th.minimum(adv*ratio,adv*clipped)*(b>0)).mean()
    return policy+cfg['value_coef']*(v-returns).square().mean()-cfg['entropy_coef']*h.mean()
