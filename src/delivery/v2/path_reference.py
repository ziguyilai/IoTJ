"""A11 direct path summation. No DP, simulation, or selector imports."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product


def enumerate_two(m):
    """Joint probability of every event, then optimize after pooling hidden fields."""
    assert (m['T'],m['J'],m['K'],m['c'],m['m'],m['rho'])==(2,1,1,1,1,[0])
    b,q,stay=(F(str(m[k])) for k in ('beta','q','stay_probability'))
    initial=list(map(lambda x:F(str(x)),m['initial_load']))

    def batch(load,s):
        mix=[0,0,F(2+2*s,5),F(3-2*s,5)]
        for i,name in enumerate('ABCD'):
            freq=(1-b)*F(str(m['class_weights'][load][i]))+b*mix[i]
            row=m['classes'][name]
            mismatch={'A':q,'B':1-q,'C':F(1,2),'D':F(1,2)}[name]
            for d,r in product((0,1),repeat=2):
                prob=freq*(mismatch if d!=r else 1-mismatch)/2
                ready=min(m['H'],row['D'][d])
                normal=min(m['H'],row['B'][load][r])
                passive=max(normal-ready,0)
                active=max(min(normal,row['a'])-ready,0)
                if prob:
                    yield name,prob,passive,passive-active

    # The terminal plan is independent, not used by an action. Include both values.
    pool={(l,s):list(batch(l,s)) for l,s in product((0,1),repeat=2)}
    states=defaultdict(lambda:[F(0)]*4)
    paths=0
    for l,s0,s1,n,s2 in product((0,1),repeat=5):
        base=initial[l]*(stay if l==n else 1-stay)/8
        for (k,p,w,g),(_,r,z,h) in product(pool[l,s0],pool[n,s1]):
            weight=base*p*r
            a=states[l,s0,k,s1]
            a[0]+=weight
            a[1]+=weight*g
            a[2]+=weight*h
            a[3]+=weight*(w+z)
            paths+=1
    delayed=defaultdict(lambda:[F(0)]*4)
    for key,totals in states.items():
        for i,x in enumerate(totals):
            delayed[key[:3]][i]+=x
    result={}
    for name,data in [('F',states),('D',delayed)]:
        assert sum(x[0] for x in data.values())==1
        result[name]=sum(max(x[1],x[2]) for x in data.values())
    result['passive']=sum(x[3] for x in states.values())
    result['rule_C']=sum(x[1] if key[2]=='C' else x[2] for key,x in states.items())
    return paths,states,delayed,result
