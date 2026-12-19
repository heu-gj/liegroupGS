"""Plot the frozen scale audit using its saved numeric tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE.parents[1]/'figures'/HERE.name
LABELS=('C1-GPU','C2-CPU','C2-GPU')
COLORS=('#486581','#c27556','#328475')


def read(name):
    with (HERE/name).open(newline='') as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=170)
    plt.close(fig)


def main():
    e=read('raw_vs_normalized_error.csv')
    aggregate={label:[r for r in e if r['model']==label and r['trajectory']=='all'] for label in LABELS}
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,key,title in zip(axes,('raw_l2_rmse','normalized_rmse'),('Raw L2 RMSE','Historical own-scale RMSE')):
        for label,color in zip(LABELS,COLORS):
            rr=[r for r in aggregate[label] if int(r['k']) in (3,5)]
            i=LABELS.index(label)
            ax.bar(np.arange(2)+(i-1)*.24,[float(r[key]) for r in rr],.23,color=color,label=label)
        ax.set(title=title,xticks=(0,1),xticklabels=('k=3','k=5'))
    axes[0].legend()
    save(fig,'raw_vs_normalized')

    s=read('latent_scale_statistics.csv')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for i,(label,color) in enumerate(zip(LABELS,COLORS)):
        r={x['split']:float(x['centered_latent_rms']) for x in s if x['model']==label}
        bars=ax.bar(np.arange(2)+(i-1)*.24,[r[t] for t in ('train','val')],.23,color=color,label=label)
        ax.bar_label(bars,fmt='%.3f',padding=2,fontsize=8)
    ax.set(ylabel='Centered latent RMS',xticks=(0,1),xticklabels=('Train','Validation'),ylim=(0,1.25))
    ax.legend()
    save(fig,'latent_rms')

    c=read('common_scale_comparison.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,key,title in zip(axes,('normalized_rmse','common_scale_rmse'),('Historical own-scale','Common train C1 scale')):
        for label,color in zip(LABELS,COLORS):
            ss=[r for r in c if (r['model'],r['trajectory'],r['motion_type'])==(label,'all','all')]
            ax.plot([int(r['k']) for r in ss],[float(r[key]) for r in ss],'.-',color=color,label=label)
        ax.set(xlabel='Window horizon k',title=title,xticks=(1,2,3,5,8,10))
    axes[0].set_ylabel('Equivariance RMSE')
    axes[0].legend()
    save(fig,'error_by_horizon')

    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey='row',layout='constrained')
    for col,tid in enumerate(('traj_005','traj_016','traj_019')):
        for row,key in enumerate(('normalized_rmse','common_scale_rmse')):
            ax=axes[row,col]
            for label,color in zip(LABELS,COLORS):
                rs=[r for r in c if (r['model'],r['trajectory'],r['motion_type'])==(label,tid,'all')]
                ax.plot([int(r['k']) for r in rs],[float(r[key]) for r in rs],'.-',color=color,label=label)
            ax.set(xticks=(1,2,3,5,8,10))
            if row==0:
                ax.set_title(tid)
    axes[0,0].set_ylabel('Historical own-scale RMSE')
    axes[1,0].set_ylabel('Common-scale RMSE')
    axes[0,0].legend(fontsize=8)
    fig.supxlabel('Window horizon k')
    save(fig,'trajectory_breakdown')

    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,split in zip(axes,('train','val')):
        for label,color in zip(LABELS,COLORS):
            r=next(r for r in s if (r['model'],r['split'])==(label,split))
            eig=np.array(json.loads(r['covariance_eigenvalues_ascending']))[::-1]
            ax.plot(range(1,len(eig)+1),eig,'.-',color=color,label=label)
        ax.set(yscale='log',xlabel='Component index',title=split,xticks=(1,4,8,12,16))
    axes[0].set_ylabel('Sample covariance eigenvalue')
    axes[0].legend(fontsize=8)
    save(fig,'covariance_spectrum')

    progress=read('checkpoint_scale_progression.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for ax,key,title in zip(axes,('k3_raw_l2_rmse','k3_normalized_rmse'),
                            ('k=3 raw L2','k=3 historical normalized')):
        for label,color in zip(LABELS,COLORS):
            rs=[r for r in progress if r['model']==label and int(r['step'])>0]
            x=[float(r['latent_rms']) for r in rs]
            y=[float(r[key]) for r in rs]
            ax.plot(x,y,'.-',color=color,label=label)
            ax.scatter(x[-1],y[-1],color=color,marker='D',s=38)
        ax.set(xlabel='Train centered latent RMS',title=title,yscale='log')
    axes[0].legend(fontsize=8)
    fig.suptitle('Saved checkpoints, diamonds mark step5000')
    save(fig,'checkpoint_rms_association')


if __name__=='__main__':
    main()
