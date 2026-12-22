"""Independent minimax check: enumerate item subsets and joint gain corners."""
import sys,json,itertools,csv,collections
from pathlib import Path
import numpy as np
Z,out=map(Path,sys.argv[1:])
X=list(itertools.product(range(4),repeat=4))
batches=collections.defaultdict(list)
for i,x in enumerate(X):
    batches[tuple(sorted(x))].append(i)
def corners(x,bands,u):
    # Top utility for each of 16 type-mean corners, for every feasible subset.
    opts={}
    for n in range(u+1):
        for sub in itertools.combinations(range(4),n):
            key=tuple(x[j] for j in sub)
            opts[key]=[sum(bands[z][corner[z]] for z in key) for corner in itertools.product(range(2),repeat=4)]
    return {k:{h:max(b-a for b,a in zip(w,v)) for h,w in opts.items()} for k,v in opts.items()}
def verify(r,root):
    src=Z/'beta05'/str(root)/r
    masks=np.load(out/f'actions_{r}_{root}.npy')
    assert not masks[:,:,:,0].any()
    rows=json.loads((src/'fitted.json').read_bytes())['stats']
    bands={(s['load'],'ABCD'.index(s['kind'])):s['interval'] for s in rows}
    tab=json.loads((src/'TAB_LINE.json').read_bytes())['values']
    def scaled(x):
        n,d=x.as_integer_ratio()
        assert 2**96%d==0
        return (2**96//d)*n
    ties=0
    expected=np.zeros_like(masks)
    for l,x in itertools.product(range(2),batches):
        c=corners(x,[[scaled(v) for v in bands[l,k]] for k in range(4)],2)
        ids={}
        for j in batches[x]:
            for n in (0,1,2):
                for sub in itertools.combinations(range(4),n):
                    group=tuple(sorted(X[j][s] for s in sub))
                    ids.setdefault((j,group),sub)
        winners={}
        for t,i,b in itertools.product(range(8),range(16),range(1,7)):
            pp=tab[7-t][l][i]
            key=(b==1,t==7,*[tuple(scaled(z) for z in a[max(0,b-2):b][::-1]) for a in pp])
            if key not in winners:
                choices=[z for z in c if len(z)<=b]
                costs=[[0,*itertools.accumulate(p)] for p in key[2:]]
                def worst(z):
                    return max(c[z][y]+d[len(z)]-d[len(y)] for y in choices for d in costs)
                score={z:worst(z) for z in choices}
                win=min(score.values())
                winners[key]=[z for z in choices if score[z]==win]
            win=winners[key]
            if len(win)>1:ties+=len(batches[x])
            for j in batches[x]:
                chosen=min((ids[j,z] for z in win),key=lambda s:((-1 if t==7 else 1)*len(s),s))
                expected[t,l,i,b,j]=sum(1<<h for h in chosen)
    np.testing.assert_array_equal(expected,masks)
    total=0
    for mode in ('limited','unlimited'):
        f=src/'TAB_LINE'/'exact_group'/mode
        with (f/'slots.csv').open() as a,(f/'requests.csv').open() as b:
            it=csv.DictReader(b)
            for slot in csv.DictReader(a):
                x=tuple('ABCD'.index(next(it)['class_id']) for _ in range(4))
                s=int(''.join(map(str,json.loads(slot['visible_plan']))),2)
                pred=expected[int(slot['t'])-1,int(slot['load']),s,int(slot['b_before']),X.index(x)]
                assert pred==sum(1<<(j-1) for j in json.loads(slot['proposed_ids']))
                total+=1
    assert total==4096
    print(r,root,'full states',masks.size,'tied states (distinct count vectors)',ties,'matched slots',total,flush=True)
for r,k in itertools.product('FD',[7013,7043]):verify(r,k)
