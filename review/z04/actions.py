"""Freeze only the original lookup policy, no truth or trajectory access."""
import sys,json,hashlib,itertools
from pathlib import Path
import numpy as np
from delivery.v2.dynamic import View
from delivery.v2.dev_policy import Rule

base,out,root,r=sys.argv[1:]
dest=Path(out)
src=Path(base)/'beta05'/root/r
fit,tab=[json.loads((src/name).read_bytes()) for name in ('fitted.json','TAB_LINE.json')]
assert fit['regime']==r and fit['full_pairs']==16384
ctx=list(map(tuple,tab['contexts']))
assert ctx==list(itertools.product(range(2),repeat=4))
stats={(q['load'],q['kind']):q for q in fit['stats']}
rule=Rule('TAB_LINE','exact_group',stats,np.array(tab['values']),ctx,8,2)
batches=[tuple((j+1,k,1 if k in 'AB' else 2) for j,k in enumerate(x))
         for x in itertools.product('ABCD',repeat=4)]
mask=np.zeros((8,2,16,7,256),dtype=np.uint8)
for t,l,i,b in np.ndindex(mask.shape[:-1]):
    for x,items in enumerate(batches):
        ids,_=rule.act(View(t+1,l,b,t+int(r=='F'),ctx[i],items))
        assert len(set(ids))==len(ids)<=min(2,b)
        mask[t,l,i,b,x]=sum(1<<(j-1) for j in ids)
np.save(dest/f'actions_{r}_{root}.npy',mask)
print(r,root,mask.shape,mask.size,hashlib.sha256(mask.tobytes()).hexdigest())
