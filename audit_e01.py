"""Output-only second check. Does not import the solver or Bellman code."""
import csv, json, sys, hashlib
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as Q
from itertools import product

root=Path(sys.argv[1])
def table(name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def read(name):
    return json.loads((root/(name+'.json')).read_text())
def same(a,b):
    assert abs(float(a)-float(b))<=1e-9,(a,b)

man=read('run_manifest')
assert man['status']=='completed'
for m in root.glob('*/run_manifest.json'):
    for r in json.loads(m.read_text())['files']:
        assert hashlib.sha256((m.parent/r['relative_path']).read_bytes()).hexdigest()==r['sha256']
for r in man['files']:
    assert hashlib.sha256((root/r['relative_path']).read_bytes()).hexdigest()==r['sha256']
assert len(table('checks'))==11 and all(x['passed']=='True' for x in table('checks'))
s=read('summary')
classes='ABCD'
# Analytic values from the v1.0 distributions, with q=3/4. No solver or oracle data.
mean=[[Q(3,2),Q(1,2),Q(5,2),0],[Q(11,4),Q(9,4),5,Q(3,4)]]
w=[[35,35,10,20],[25,25,40,10]]
g=lambda z,i:mean[z[0]][classes.index(z[1][i])]
zlist=[(l,x+y) for l,x,y in product(range(2),classes,classes)]
def prob(z):
    l,order=z
    return Q(w[l][classes.index(order[0])]*w[l][classes.index(order[1])],10000)
def transition(z,y):
    return prob(y)*Q(85 if z[0]==y[0] else 15,100)
best={z:max(g(z,0),g(z,1)) for z in zlist}
continuation={z:sum(transition(z,y)*best[y] for y in zlist) for z in zlist}
optimum=sum(prob(z)/2*max(continuation[z],best[z]) for z in zlist)
rows=table('states')
assert len(rows)==384
results={}
for method in ('STATIC','ROBUST','known'):
    lookup={(int(r['t']),(int(r['load']),r['order']),int(r['b'])):r for r in rows if r['method']==method}
    assert len(lookup)==128
    value=rhs=mass=0
    visits=defaultdict(Q)
    for z,y in product(zlist,repeat=2):
        p=prob(z)/2*transition(z,y)
        mass+=p
        b=1
        for t,h in enumerate((z,y),1):
            key=t,h,b
            visits[key]+=p
            r=lookup[key]
            a=json.loads(r['S'])
            assert len(a)<=b
            value+=p*sum(g(h,i) for i in a)
            rhs+=p*Q(r['R'])
            b-=len(a)
    assert mass==1
    losses=[]
    for (t,z,b),r in lookup.items():
        same(r['occupancy'],visits[t,z,b])
        same(r['V_star'],b*(best[z] if t==2 else max(best[z],continuation[z])))
        if b:
            same(r['lambda_merge'],continuation[z] if t==1 else 0)
        if float(r['advantage'])*float(r['occupancy'])>1e-12:
            losses.append([t,z,float(r['advantage'])*float(r['occupancy'])])
    same(sum(x[2] for x in losses),optimum-value)
    assert optimum-value<=rhs
    for k,x in [('optimum',optimum),('value',value),('loss',optimum-value),('R_sum',rhs)]:
        same(s['dp']['policies'][method][k],x)
    results[method]=dict(value=str(value),loss=str(optimum-value),bound=str(rhs),positive_loss_states=losses)

rows=table('grid')
assert len(rows)==sum(3**n for n in range(5))*3*4
counts=Counter(int(r['u']) for r in rows)
missed=Counter()
for r in rows:
    assert float(r['mid'])<=float(r['R_star'])<=float(r['R'])<=float(r['mid'])+float(r['half'])
    if float(r['R'])>float(r['R_star']):
        missed[int(r['u'])]+=1
assert sum(missed.values())==s['grid']['misses']
assert len(table('F17'))==4900 and len(table('F18'))==7776
print(json.dumps(dict(ordered_paths=1024,optimum=str(optimum),policies=results,
                 grid_by_capacity=counts,misses_by_capacity=missed),indent=2))
