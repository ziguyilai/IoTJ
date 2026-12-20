import csv,sys,json
from pathlib import Path
import numpy as np
d=Path(sys.argv[1])
x=list(csv.DictReader((d/'paired-limited.csv').open()))
assert len(x)==16 and len(set(z['trace_hash'] for z in x))==16
v=np.array([int(z['diff_ref_minus_test']) for z in x])
rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([78011,9])))
ci=np.percentile(rng.choice(v,(2000,16),replace=True).mean(axis=1),[2.5,97.5])
print(json.dumps(dict(paired=16,mean=v.mean(),positive=int(sum(v>0)),zero=int(sum(v==0)),
  ci95=ci.tolist(),seed=[78011,9],draws=2000,scope='conditional on root 1103 and train pool')))
