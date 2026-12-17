"""Render three-model comparison and matched CPU/GPU training diagnostics."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gpu_common import OUT,CPU
from shared import BASE
import json

LABELS=('C1-GPU','C2-CPU','C2-GPU')
COLORS=('#486581','#bc7054','#358976')


def rows(name,folder=OUT):
    with (folder/name).open(newline='') as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=165)
    plt.close(fig)


def summary_figures():
    pose=rows('pose_recovery.csv')
    eq=rows('multistep_equivariance.csv')
    chart=rows('global_chart_equivariance.csv')
    tracks=('all','traj_005','traj_016','traj_019')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,key,title,scale in zip(axes,('translation_rmse_m','rotation_rmse_deg'),
                                ('Translation RMSE (mm)','Rotation RMSE (°)'),(1000,1)):
        positions=np.arange(len(tracks))
        for i,(tag,color) in enumerate(zip(LABELS,COLORS)):
            select={r['trajectory']:r for r in pose if r['method']==tag and r['chart']=='original' and r['k']=='0'}
            ax.bar(positions+(i-1)*.25,[float(select[tid][key])*scale for tid in tracks],.24,color=color,label=tag)
        ax.set(xticks=positions,xticklabels=tracks,ylabel=title)
    axes[0].legend()
    save(fig,'pose_recovery')

    fig,axes=plt.subplots(2,2,sharex=True,sharey=True,figsize=(9,6),layout='constrained')
    for ax,tid in zip(axes.ravel(),tracks):
        for tag,color in zip(LABELS,COLORS):
            r=[x for x in eq if x['trajectory']==tid and x['method']==tag]
            ax.plot([int(x['k']) for x in r],[float(x['normalized_rmse']) for x in r],label=tag,color=color,marker='.')
        ax.set(title=tid,xticks=[1,3,5,8,10])
    axes[0,0].legend()
    fig.supxlabel('Motion horizon')
    fig.supylabel('Normalized orbit RMSE')
    save(fig,'multistep_equivariance')

    fig,(a,b)=plt.subplots(2,1,figsize=(10,6.6),layout='constrained')
    for i,(tag,color) in enumerate(zip(LABELS,COLORS)):
        select=[r for r in chart if r['method']==tag and r['trajectory']=='all' and r['orientation'].isdigit()]
        a.plot([int(r['orientation']) for r in select],[float(r['mean']) for r in select],'.-',label=tag,color=color)
        agg={r['trajectory']:r for r in chart if r['method']==tag and r['orientation']=='all24'}
        b.bar(np.arange(4)+(i-1)*.25,[float(agg[t]['mean']) for t in tracks],.24,color=color,label=tag)
    a.set(xlabel='Orientation ID',ylabel='Mean relative latent error',xticks=np.arange(24))
    a.legend()
    b.set(xticks=np.arange(4),xticklabels=tracks,ylabel='Mean across 24 orientations')
    save(fig,'global_chart_equivariance')


def training_figures():
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for tag,color,folder in zip(LABELS[1:],COLORS[1:],(CPU,OUT)):
        a=np.array([float(r['loss']) for r in rows('training_log.csv',folder)]).reshape(-1,100).mean(1)
        ax.plot(np.arange(1,len(a)+1)*100,a,label=tag,color=color)
    ax.set(xlabel='Optimizer update',ylabel='Mean loss per 100 updates',yscale='log')
    ax.legend()
    save(fig,'training_loss')

    progress=rows('checkpoint_progression.csv')
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,layout='constrained')
    for ax,key,title,scale in zip(axes.ravel(),('translation_rmse_m','rotation_rmse_deg','k3','k5'),
                                  ('Translation (mm)','Rotation (°)','k=3 orbit RMSE','k=5 orbit RMSE'),(1000,1,1,1)):
        for tag,color in zip(LABELS[1:],COLORS[1:]):
            track=[r for r in progress if r['model']==tag]
            ax.plot([int(r['step']) for r in track],[scale*float(r[key]) for r in track],label=tag,color=color)
        ax.set(title=title,yscale='log')
    axes[0,0].legend()
    fig.supxlabel('Optimizer update')
    save(fig,'checkpoint_progression')


if __name__=='__main__':
    (OUT/'figures').mkdir(exist_ok=True)
    summary_figures()
    training_figures()
