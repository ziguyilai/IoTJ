from pathlib import Path
import csv,collections,os
base=Path(os.environ['Y'])/'Z04-r02'
with (Path(os.environ['W'])/'window_audit.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['beta','regime','method','window','reads','below_reference','above_reference','covered'])
    for beta in ['beta05','beta00']:
        for r in ['F','D']:
            for m in ['ROLL4','TAB_LINE','BASE']:
                a={i:[0]*4 for i in ['early','last4']}
                for root in ['7013','7043']:
                    for x in csv.DictReader((base/beta/root/r/m/'exact_group/limited/coverage.csv').open()):
                        import json
                        p=a['early' if int(x['t'])<5 else 'last4']
                        n=int(x['read_count'])
                        p[0]+=n
                        lo,hi=json.loads(x['prediction'])
                        y=float(x['reference'])
                        p[1]+=n*(hi<y-1e-9)
                        p[2]+=n*(lo>y+1e-9)
                        p[3]+=n*int(x['covered'])
                for i,p in a.items():
                    assert p[0]==sum(p[1:])
                    w.writerow([beta,r,m,i,*p])
