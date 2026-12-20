from .simulator import Slot,Request,Action,step,wait
from .io import BASE,read

def fixtures():
    return [c for c in read(BASE/'fixtures/acceptance.json')['cases'] if c['stage']=='S1']

def execute(case):
    d=case['input']
    if case['rule']=='eq2':
        w0,w1,delta=wait(**d)
        result=dict(passive_wait=w0,active_wait=w1,delta=delta)
        if case['id']=='F03':
            slot=Slot(1,'calm',(Request(1,'A',d['a'],d['D'],d['B']),))
            result['charge_if_launched']=1-step(slot,1,1,Action(1,(1,)),d['H']).balance
        return result
    if case['rule']=='eq1':
        slot=Slot(1,'calm',tuple(Request(i,'A',1,1,5) for i in d['ids']))
        b=d['b']
        try:
            out=step(slot,b,d['c'],Action(1,tuple(d['chosen'])),10)
        except ValueError as exc:
            if str(exc)!='infeasible':
                raise
            return dict(reject=True,b_unchanged=b)
        if out.u!=0:
            raise AssertionError('expected empty action space')
        return dict(u=out.u,b_next=out.balance,R=0)
    balances=[d['K']]
    actual=base=0
    for t,(items,chosen) in enumerate(zip(d['slots'],d['decisions'],strict=True),1):
        slot=Slot(t,'calm',tuple(Request(cls='A',**x) for x in items))
        out=step(slot,balances[-1],d['c'],Action(t,tuple(chosen)),d['H'])
        balances.append(out.balance)
        actual+=sum(x[4] for x in out.rows)
        base+=sum(x[2] for x in out.rows)
    return dict(b_sequence=balances,calls=d['K']-balances[-1],passive_total=base,
                wait_total=actual,saved_total=base-actual)
