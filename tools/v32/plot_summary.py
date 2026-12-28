"""Render the frozen V32 summary with Matplotlib 3.10.9."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

p=argparse.ArgumentParser()
p.add_argument("summary",type=Path)
p.add_argument("contrasts",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)

def rows(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
sumr=rows(a.summary)
comparisons=rows(a.contrasts)
scenes=[('smooth','Smooth'),('delay','Occasional delay'),('separated','Separated classes'),('reversal','Reversal')]
colors={'A_END':'#077766','E_LATE':'#2454A0','R_CV':'#9C4A12','A_LATE':'#5B38AA','E_END':'#475568',
        'E_RANDOM':'#7B828D','W_LATE':'#9A7184','E_SYM':'#80766A'}
plt.rcParams.update({'figure.facecolor':'#FFFFFF','axes.facecolor':'#F2F6FA',
 'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.labelcolor':'#152939',
 'xtick.color':'#152939','ytick.color':'#152939','axes.titleweight':'bold'})
core=['A_END','E_LATE','A_LATE','E_END','W_LATE','E_RANDOM','E_SYM']

def add_style(ax,title,x,y):
    ax.set_title(title,loc='left')
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(axis='y',alpha=.23)

def start():
    return plt.subplots(2,2,figsize=(8.5,7.15),constrained_layout=True)

def done(fig,name):
    fig.savefig(a.output/name,dpi=200,bbox_inches='tight')
    plt.close(fig)

fig,axes=start()
for (sc,name),ax in zip(scenes,axes.flat):
    for method in core:
        r=sorted((x for x in sumr if x['scenario']==sc and x['mode']=='stop' and x['method']==method),
                 key=lambda x:float(x['epsilon_s']))
        ax.plot([float(x['epsilon_s']) for x in r],[float(x['queries']) for x in r],
                label=method,color=colors[method],linewidth=2.5 if method in core[:2] else 1,marker='o',markersize=3)
    add_style(ax,name,'Historical regret limit (s/round)','Mean queries')
    ax.set_xticks([.05,.1,.2]);ax.set_ylim(0,620)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
done(fig,'queries-by-risk.png')

fig,axes=start()
for (sc,name),ax in zip(scenes,axes.flat):
    for method in core+['R_CV']:
        r=sorted((x for x in sumr if x['scenario']==sc and x['mode']=='fixed' and x['method']==method),
                 key=lambda x:float(x['queries']))
        ax.plot([float(x['queries']) for x in r],[float(x['future_wait_s']) for x in r],label=method,
                color=colors[method],linewidth=2.5 if method in ('A_END','E_LATE','R_CV') else 1,
                marker='o',markersize=3)
    for method,mark in [('NONE','D'),('FULL','*')]:
        r,=[x for x in sumr if x['scenario']==sc and x['method']==method]
        ax.scatter(float(r['queries']),float(r['future_wait_s']),marker=mark,color='#101C27',s=34,
                   label=method,zorder=6)
    add_style(ax,name,'Queries','Future wait (s/round)')
    ax.set_xticks([0,120,240,360,480,600]);ax.yaxis.set_major_locator(MaxNLocator(5))
    if sc=='separated':
        # A nonzero display range makes the coincident policies legible.
        r,=[x for x in sumr if x['scenario']==sc and x['method']=='NONE']
        v=float(r['future_wait_s']);ax.set_ylim(v-.02,v+.02)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=5,frameon=False)
done(fig,'waiting-by-budget.png')

fig,axes=plt.subplots(4,2,figsize=(8.5,8.6),constrained_layout=True)
for i,(sc,name) in enumerate(scenes):
    for j,(mode,xlab) in enumerate([('stop','Query difference at 0.10 s'),('fixed','Wait difference at 120 (s/round)')]):
        ax=axes[i,j]
        for k,m in enumerate(['A_END','A_LATE','E_END']):
            r,=[x for x in comparisons if (x['scenario'],x['method'],x['reference'],x['mode'])==(sc,m,'E_LATE',mode)]
            mu,lo,hi=map(lambda z:float(r[z]),('difference','lo','hi'))
            ax.errorbar(mu,2-k,xerr=[[mu-lo],[hi-mu]],color=colors[m],fmt='o',capsize=3)
        ax.axvline(0,color='#738293',linestyle='--')
        ax.set_yticks(range(3),['E_END','A_LATE','A_END'])
        ax.set_title(name,loc='left')
        ax.set_xlabel(xlab)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_ylim(-.5,2.5)
fig.suptitle('Differences versus E_LATE, paired 95% t intervals',fontweight='bold')
done(fig,'paired-effects.png')
