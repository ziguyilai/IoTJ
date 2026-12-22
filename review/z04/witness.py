"""Reachable states with largest weighted losses and thresholds by stage."""
from pathlib import Path
import csv,sys,numpy as np
raw=Path(sys.argv[1])
v=np.load(raw/'continuation.npz')
with (raw/'witness.csv').open('x') as f:
    w=csv.writer(f);w.writerow(['regime','root','loss','t','load','plan','b','batch','mask','mass','optimal_n','q0','q1','q2','loss_given_state','contribution'])
    for r in 'FD':
        for root in (7013,7043):
            m=np.load(raw/f'actions_{r}_{root}.npy')
            a=np.load(raw/f'flow_{r}_{root}.npz')['state']
            for col in (1,2):
                avg=a[...,0]*a[...,col]
                if not avg.any():continue
                t,l,s,b,x=np.unravel_index(avg.argmax(),avg.shape)
                idx=t,l,s,b,x
                items=np.base_repr(x,4).zfill(4)
                gains=sorted([[1.5,.5,2.5,0],[2.75,2.25,5,.75]][l][int(i)] for i in items)[::-1]
                q=[sum(gains[:n])+v[r][t,l,s,b-n] for n in range(min(b,2)+1)]
                w.writerow([r,root,['','count','item'][col],t+1,l,format(s,'04b'),b,
                         ''.join('ABCD'[int(i)] for i in items),int(m[idx]),a[idx][0],np.argmax(q),
                         *q,*['NA']*(3-len(q)),a[idx][col],avg[idx]])
