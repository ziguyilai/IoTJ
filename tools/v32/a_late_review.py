import csv,math,statistics,sys
from pathlib import Path
from scipy.stats import t
root=Path(sys.argv[1])
with (root/'runs.csv').open() as f:
    r=list(csv.DictReader(f))
scenes=('smooth','delay','separated','reversal')
print('scenario,metric,mean,low,high,sd,negative,positive,zero')
for sc in scenes:
    stop={(int(x['rep']),x['method']):x for x in r if (x['scenario'],x['mode'],x['epsilon_s'])==(sc,'stop','0.1') and x['method'] in ('A_LATE','E_LATE')}
    assert len(stop)==200
    cols=('queries','future_wait_s','historical_loss_s','bound_s')
    for col in cols:
        d=[float(stop[i,'A_LATE'][col])-float(stop[i,'E_LATE'][col]) for i in range(100)]
        avg=statistics.mean(d)
        sd=statistics.stdev(d)
        w=t.ppf(.975,99)*sd/math.sqrt(len(d))
        print(f'{sc},{col},{avg:.10f},{avg-w:.10f},{avg+w:.10f},{sd:.8f},'+','.join(str(sum(x<0 for x in d0)) for d0 in (d,[-x for x in d]))+',%d'%sum(x==0 for x in d))
    assert all(int(x['queries'])%30==0 for x in stop.values())
