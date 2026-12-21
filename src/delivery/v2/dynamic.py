"""Dynamic process. Only frozen public records cross the policy boundary."""
from bisect import bisect_right
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate
import json

import numpy as np

from .common import check


def rat(x):
    return Fraction(str(x))


def dist(m, load, signal):
    beta=rat(m['beta'])
    c=(2+2*rat(signal))/5
    p=tuple((1-beta)*rat(w)+beta*mix for w,mix in
            zip(m['class_weights'][load],(0,0,c,1-c),strict=True))
    check(sum(p)==1 and min(p)>=0,'invalid class distribution')
    return p


def crossing(m,name):
    kind=m['classes'][name]['cross']
    if kind=='q':
        return rat(m['q'])
    if kind=='1-q':
        return 1-rat(m['q'])
    return rat(kind)


@dataclass(frozen=True, slots=True)
class Request:
    line: int
    kind: str
    a: int
    ready: int
    normal: int


@dataclass(frozen=True, slots=True)
class Event:
    t: int
    load: int
    requests: tuple
    published: tuple  # exact integer grid coordinates, divided by m for probabilities
    retained: tuple


@dataclass(frozen=True, slots=True)
class Trace:
    initial: tuple
    events: tuple


@dataclass(frozen=True, slots=True)
class View:
    t: int
    load: int
    b: int
    plan_version: int
    plan: tuple
    items: tuple  # (line ID, class, active time), no settlement or trace ID


def fingerprint(record):
    raw=json.dumps(asdict(record),sort_keys=True,separators=(',',':'),allow_nan=False)
    return sha256(raw.encode('utf8')).hexdigest()


def observe(trace,t,b,regime):
    check(regime in ('F','D') and 1<=t<=len(trace.events) and b>=0,'view')
    version=t if regime=='F' else t-1
    plan=trace.initial if version==0 else trace.events[version-1].published
    slot=trace.events[t-1]
    check(slot.t==t,'time')
    return View(t,slot.load,b,version,tuple(plan),
                tuple((x.line,x.kind,x.a) for x in slot.requests))


def settle(m,event,b,action):
    ids={r.line for r in event.requests}
    selected=set(action)
    check(0<=b<=m['K'] and len(ids)==len(event.requests) and selected<=ids and
          len(action)==len(selected)<=min(b,m['c']),'invalid action')
    def wait(r):
        arrival=min(r.normal,r.a) if r.line in selected else r.normal
        return max(min(m['H'],arrival)-min(m['H'],r.ready),0)
    return b-len(action),sum(map(wait,event.requests))


def uniforms(m,random,code,root,split,n):
    """No method, regime, beta, q, or budget in the exogenous key."""
    draws,streams={},{}
    for stream in ('load','classes','rank','cross','plan_initial','plan_keep','plan_redraw'):
        key=[random['namespace'],code,root,m['J'],m['m'],random['split'][split],
             random['stream'][stream],*random['exogenous_suffix']]
        check(len(key)==11 and key[-4:]==[0]*4,'exogenous suffix')
        generator=np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
        entry={'key':key,'before':generator.bit_generator.state}
        shape={'load':(n,m['T']),'plan_initial':(n,m['J'])}.get(stream,(n,m['T'],m['J']))
        draws[stream]=generator.random(shape,dtype=np.float64)
        streams[stream]={**entry,'after':generator.bit_generator.state,'shape':shape}
    return draws,streams


def synthesize(m,draws):
    """Consume each stream in shift/time/line order, including unused redraws."""
    J,T,M=m['J'],m['T'],m['m']
    check(len(m['rho'])==J and M>=1 and 0<=m['q']<=1 and 0<=m['beta']<=1,'model')
    check(all(0<=v<=1 for v in m['rho']),'retention')
    check(m['signal']['class_lag']==1 and m['class_order']==list('ABCD'),'protocol')
    grid=lambda u:int((M+1)*u)
    cdf={(l,j):list(accumulate(map(float,dist(m,l,Fraction(j,M)))))[:3]+[1.]
         for l in (0,1) for j in range(M+1)}
    for h in range(len(draws['load'])):
        previous=initial=tuple(map(grid,draws['plan_initial'][h]))
        events=[]
        for t in range(T):
            u=draws['load'][h,t]
            if t==0:
                load=int(u>=m['initial_load'][0])
            elif u>=m['stay_probability']:
                load=1-load
            req=[]
            for j in range(J):
                k=bisect_right(cdf[load,previous[j]],draws['classes'][h,t,j])
                name=m['class_order'][k]
                row=m['classes'][name]
                rank=int(draws['rank'][h,t,j]>=.5)
                flip=int(draws['cross'][h,t,j]<float(crossing(m,name)))
                req.append(Request(j+1,name,row['a'],row['D'][rank],row['B'][load][rank^flip]))
            flags=tuple(bool(u<rho) for u,rho in zip(draws['plan_keep'][h,t],m['rho'],strict=True))
            redraw=tuple(map(grid,draws['plan_redraw'][h,t]))
            published=tuple(previous[j] if flags[j] else redraw[j] for j in range(J))
            events.append(Event(t+1,load,tuple(req),published,flags))
            previous=published
        yield Trace(initial,tuple(events))
