"""Plot fixed-batch gradient calibration without changing the thresholds."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]/'6dof'
NAME=Path(__file__).resolve().parent.name
data=json.loads((ROOT/'results'/NAME/'gradient_calibration.json').read_text())['summaries']
fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
models=('C1-init','C2-CPU-final','C2-GPU-final')
colors=('#446381','#c27153','#367f6f')
for ax,scope in zip(axes[:2],('all','encoder_gauge')):
    for m,c in zip(models,colors):
        r=[r for r in data if r['model']==m and r['scope']==scope]
        x=[r['lambda_rot'] for r in r]
        ax.plot(x,[r['median_ratio'] for r in r],'.-',label=m,color=c)
        ax.plot(x,[r['p95_ratio'] for r in r],':',color=c)
    ax.axhline(.25,color='.65',ls='--')
    ax.axhline(1,color='.65',ls=':')
    ax.set(xscale='log',yscale='log',xlabel='Auxiliary weight lambda',title=scope.replace('_',' + '))
axes[0].set_ylabel('Weighted auxiliary / base gradient norm')
axes[0].legend(fontsize=8)
v=[next(r for r in data if r['model']==m and r['scope']=='encoder_gauge' and r['lambda_rot']==.05) for m in models]
x=range(3)
axes[2].bar([i-.17 for i in x],[r['mean_cosine'] for r in v],.32,label='vs total C2 loss',color='#546e88')
axes[2].bar([i+.17 for i in x],[r['eq_mean_cosine'] for r in v],.32,label='vs historical equivariance',color='#508779')
axes[2].set(xticks=list(x),xticklabels=models,title='Mean gradient cosine',ylim=(-.08,1))
axes[2].tick_params(axis='x',labelrotation=25)
axes[2].legend(fontsize=8)
fig.savefig(ROOT/'figures'/NAME/'gradient_calibration.png',dpi=165)
