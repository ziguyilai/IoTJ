"""Draw prespecified F01 contrasts and retain plot data in the published CSVs."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p=argparse.ArgumentParser()
p.add_argument('tables',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
def read(name):
    with (a.tables/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
d={(x['scenario'],x['metric']):x for x in read('primary_gates.csv')}
scenarios=[('smooth','Smooth'),('delay','Occasional delay'),('separated','Separated classes'),('reversal','Reversal')]
colors={'pass':'#0A775D','fail':'#B5531A','diagnostic':'#526584'}
plt.rcParams.update({'font.size':11,'axes.facecolor':'#F1F5F8','figure.facecolor':'white',
  'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
fig, axes=plt.subplots(2,1,figsize=(8,6.3),constrained_layout=True)
config=[('query_at_stop','Queries at the 0.10 s historical limit','Difference (records)',-30.),
        ('wait_after_stop','Future wait after each policy stops','Difference (s/round)',.010)]
for ax,(metric,title,xlab,limit) in zip(axes,config):
    for i,(key,name) in enumerate(scenarios):
        x=d[key,metric]
        mu,lo,hi=(float(x[k]) for k in ('mean','lo','hi'))
        status={'True':'pass','False':'fail','':'diagnostic'}[x['passes']]
        ax.errorbar(mu,3-i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=3,color=colors[status])
    ax.axvline(0,color='#708194',linewidth=1)
    ax.axvline(limit,color='#C5573A',linestyle='--',linewidth=1.5)
    ax.grid(axis='y',alpha=.22)
    ax.set_yticks([3,2,1,0],[x[1] for x in scenarios])
    ax.set_ylim(-.5,3.5)
    ax.set_title(title,loc='left')
    ax.set_xlabel(xlab)
fig.legend(handles=[Line2D([0],[0],marker='o',color=c,label=l,linestyle='none')
                   for c,l in [(colors['pass'],'Pass'),(colors['fail'],'Fail'),(colors['diagnostic'],'Stress scenario')]]+
                   [Line2D([0],[0],color='#C5573A',linestyle='--',label='Prespecified limit')],
           loc='outside upper center',ncol=4,frameon=False)
fig.savefig(a.output/'f01-gates.png',dpi=220,bbox_inches='tight');plt.close(fig)

pairs=read('paired.csv')
fig,axes=plt.subplots(2,2,figsize=(8,6.25),sharex=True,constrained_layout=True)
for ax,(sc,name) in zip(axes.flat,scenarios):
    # Sort by the paired difference, keeping every paired replicate.
    sample=sorted(float(r['wait_after_stop']) for r in pairs if r['scenario']==sc)
    ax.scatter(sample,range(1,len(sample)+1),s=10,c=['#B5531A' if d>.01 else '#244E81' for d in sample],alpha=.72)
    ax.axvline(.01,color='#C5573A',linestyle='--',linewidth=1.25)
    ax.axvline(0,color='#708194',linewidth=1)
    ax.set_title(name,loc='left');ax.set_xlabel('A_LATE minus E_LATE (s/round)')
    ax.set_ylabel('Rank among 250 pairs');ax.grid(axis='y',alpha=.22)
fig.suptitle('Paired future-wait differences after stopping',fontweight='bold')
fig.savefig(a.output/'f01-wait-tail.png',dpi=220,bbox_inches='tight');plt.close(fig)
