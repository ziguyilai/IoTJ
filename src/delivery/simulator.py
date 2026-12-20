"""Only the evaluator holds Slot/Request objects. Positions are 1-based."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from .io import check

@dataclass(frozen=True,slots=True)
class Request:
    id: int | str
    cls: str
    a: int
    D: int
    B: int
    rank: int=0
    cross: bool=False

@dataclass(frozen=True,slots=True)
class Slot:
    t: int
    load: str
    items: tuple
    version: int=1
    point: int=1
    shift: int=1

@dataclass(frozen=True,slots=True)
class Action:
    t: int
    ids: tuple
    version: int=1
    point: int=1
    shift: int=1

@dataclass(frozen=True,slots=True)
class Visible:
    id: int | str
    cls: str
    a: int

@dataclass(frozen=True,slots=True)
class View:
    t: int
    T: int
    load: str
    c: int
    b: int
    K: int
    items: tuple

@dataclass(frozen=True,slots=True)
class Settlement:
    balance: int
    u: int
    rows: tuple

def observe(slot,T,c,b,K):
    return View(slot.t,T,slot.load,c,b,K,tuple(Visible(x.id,x.cls,x.a) for x in slot.items))

def wait(D,B,a,H):
    check(H>0 and all(isfinite(x) and x>=0 for x in (D,B,a)), 'invalid duration')
    d,b,a=(min(x,H) for x in (D,B,a))
    w0=max(0,b-d)
    w1=max(0,min(b,a)-d)
    return w0,w1,w0-w1

def legal(s,b,c,a):
    check(all(type(i) is int and i>=0 for i in (b,c)), 'budget')
    check((s.shift,s.t,s.version,s.point)==(a.shift,a.t,a.version,a.point),'stale')
    keys={x.id for x in s.items}
    check(len(keys)==len(s.items),'duplicate request')
    u=min(len(keys),c,b)
    check(type(a.ids) is tuple and all(type(i) in (str,int) for i in a.ids),'ids')
    check(len(set(a.ids))==len(a.ids) and set(a.ids)<=keys and len(a.ids)<=u,'infeasible')
    return u

def step(s,b,c,a,H):
    u=legal(s,b,c,a)
    rows=[]
    for x in s.items:
        w0,w1,delta=wait(x.D,x.B,x.a,H)
        chosen=x.id in a.ids
        rows.append((x.id,chosen,w0,w1,w1 if chosen else w0,delta if chosen else 0))
    return Settlement(b-len(a.ids),u,tuple(rows))

def make_trace(p,profile,root,split,shift):
    v,m,r=p['profiles'][profile],p['model'],p['rng']
    def stream(name,*shape):
        key=[root,r['split'][split],shift,r['stream'][name],r['profile_code'][profile]]
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key))).random(shape)
    T,n=v['T'],v['n']
    loads=stream('load',T)
    cs,rs,xs=(stream(k,T,n) for k in ('classes','rank','cross'))
    load=0
    for t,h in enumerate(loads):
        if t==0:
            load=int(h>=m['initial_load'][0])
        elif h>=m['stay_probability']:
            load=1-load
        cdf=np.cumsum(m['class_weights'][load])
        cdf[-1]=1.
        row=[]
        for j in range(n):
            name=m['class_order'][np.searchsorted(cdf,cs[t,j],side='right')]
            cls=m['classes'][name]
            rank=int(rs[t,j]>=0.5)
            prob={'q':m['q'],'1-q':1-m['q']}.get(cls['cross'],cls['cross'])
            cross=bool(xs[t,j]<prob)
            row.append(Request(j+1,name,cls['a'],cls['D'][rank],
                               cls['B'][load][rank^cross],rank,cross))
        yield Slot(t+1,m['load_order'][load],tuple(row),shift=shift)
