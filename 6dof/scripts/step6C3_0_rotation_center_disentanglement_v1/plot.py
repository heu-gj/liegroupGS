"""Static plots generated from the paired audit tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[3]/'6dof'
NAME=Path(__file__).resolve().parent.name
DATA=ROOT/'results'/NAME
OUT=ROOT/'figures'/NAME
MODELS=('C1-GPU','C2-CPU','C2-GPU')
COLORS=('#466481','#be7357','#367b6a')
AXES='xyz'
UNITS={'residual':'Latent L2 residual','actual_displacement':'Latent L2 displacement','ratio':'Residual / latent displacement'}


def rows(name):
    with (DATA/name).open(newline='') as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=165)
    plt.close(fig)


def main():
    agg=rows('equivariance_residuals.csv')
    center=rows('camera_center_displacement.csv')
    fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained')
    for i,mode in enumerate('ABC'):
        x=[float(r['mean_m'])*1000 for r in center if r['trajectory']=='all' and r['mode']==mode]
        ax.bar(np.arange(3)+(i-1)*.25,x,.24,label=mode)
    ax.set(xticks=np.arange(3),xticklabels=list('XYZ'),ylabel='Mean camera-center displacement (mm)')
    ax.legend()
    save(fig,'camera_center_displacement')

    ci=rows('paired_bootstrap_ci.csv')
    for metric,label in UNITS.items():
        fig,axs=plt.subplots(1,3,figsize=(10,4.2),sharey=True,layout='constrained')
        for mode,ax in zip('ABC',axs):
            for i,(model,color) in enumerate(zip(MODELS,COLORS)):
                q={r['axis']:r for r in ci if (r['mode'],r['model'],r['trajectory'],r['statistic'],r['metric'])==
                     (mode,model,'all','mean',metric)}
                y=np.array([float(q[a]['estimate']) for a in AXES])
                lo=np.array([float(q[a]['ci_low']) for a in AXES])
                hi=np.array([float(q[a]['ci_high']) for a in AXES])
                ax.bar(np.arange(3)+(i-1)*.25,y,.23,label=model,color=color,yerr=[y-lo,hi-y],capsize=2)
            ax.set(title=mode,xticks=np.arange(3),xticklabels=list('XYZ'))
        axs[0].set_ylabel(label); axs[-1].legend(fontsize=8)
        save(fig,metric)

    chart=rows('paired_contrasts.csv')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for i,(model,color) in enumerate(zip(MODELS,COLORS)):
        q={r['axis']:r for r in chart if r['model']==model and r['trajectory']=='all' and r['contrast']=='D_minus_B'}
        v=np.array([float(q[a]['point']) for a in AXES])
        lo=np.array([float(q[a]['simultaneous_low']) for a in AXES])
        hi=np.array([float(q[a]['simultaneous_high']) for a in AXES])
        x=np.arange(3)+(i-1)*.18
        ax.errorbar(x,v,yerr=[v-lo,hi-v],fmt='o',capsize=3,label=model,color=color)
    ax.axhline(0,ls='--',color='.6')
    ax.set(xticks=np.arange(3),xticklabels=list('XYZ'),ylabel='D right ratio minus B left ratio',
           title='Same physical target pose')
    ax.legend()
    save(fig,'left_right_same_target')

    fig,axes=plt.subplots(1,3,sharey=True,figsize=(11,4.2),layout='constrained')
    for tid,ax in zip(('traj_005','traj_016','traj_019'),axes):
        x=np.arange(9)
        for i,(m,color) in enumerate(zip(MODELS,COLORS)):
            q={(r['mode'],r['axis']):float(r['mean']) for r in agg if (r['trajectory'],r['model'],r['metric'])==(tid,m,'ratio')}
            ax.bar(x+(i-1)*.24,[q[mode,a] for mode in 'ABC' for a in AXES],.23,color=color,label=m)
        ax.set(title=tid,xticks=x,xticklabels=[f'{m}-{a}' for m in 'ABC' for a in AXES])
        ax.tick_params(axis='x',labelrotation=55)
    axes[0].set_ylabel('Mean residual / latent displacement')
    axes[0].legend(fontsize=8)
    save(fig,'trajectory_comparison')


if __name__=='__main__':
    main()
