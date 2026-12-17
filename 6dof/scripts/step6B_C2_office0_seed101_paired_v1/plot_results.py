"""Render the office_0 pilot figures from the archived tables."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from shared import OUT, BASE, read

PALETTE = dict(C1='#486581',C2='#3c8777')
MODELS = ('C1','C2')


def read_csv(name):
    with (OUT/name).open(newline='') as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(OUT/'figures'/name,dpi=165)
    plt.close(fig)


def plot_equivariance(eq):
    fig,axes=plt.subplots(2,2,sharex=True,sharey=True,figsize=(9,6),layout='constrained')
    for ax,trajectory in zip(axes.ravel(),('all','traj_005','traj_016','traj_019')):
        for m in MODELS:
            selected=[r for r in eq if r['method']==m and r['trajectory']==trajectory]
            ax.plot([int(r['k']) for r in selected],[float(r['normalized_rmse']) for r in selected],
                    color=PALETTE[m],marker='o',label=m)
        ax.set(title='Macro average' if trajectory=='all' else trajectory,xticks=[1,3,5,8,10])
    axes[0,0].legend()
    fig.supxlabel('Motion horizon k')
    fig.supylabel('Normalized orbit RMSE')
    save(fig,'multistep_equivariance.png')


def plot_charts(chart):
    fig,(a,b)=plt.subplots(2,1,figsize=(10,6.8),layout='constrained')
    for m in MODELS:
        rr=[r for r in chart if r['method']==m and r['trajectory']=='all' and r['orientation'].isdigit()]
        x=[int(r['orientation']) for r in rr]
        a.plot(x,[float(r['mean']) for r in rr],color=PALETTE[m],marker='.',label=m)
        a.fill_between(x,[float(r['median']) for r in rr],[float(r['p95']) for r in rr],
                       color=PALETTE[m],alpha=.15)
    a.legend()
    a.set(xlabel='Orientation ID',ylabel='Relative latent error',xticks=np.arange(24),
          title='Mean line and median–P95 band for each of 24 orientations')
    tags=['all','traj_005','traj_016','traj_019']
    x=np.arange(len(tags))
    for i,m in enumerate(MODELS):
        rr={r['trajectory']:r for r in chart if r['method']==m and r['orientation']=='all24'}
        b.bar(x+(i-.5)*.34,[float(rr[t]['mean']) for t in tags],.32,label=m,color=PALETTE[m])
    b.legend()
    b.set(xticks=x,xticklabels=tags,ylabel='Mean across 24 orientations',ylim=(0,.75))
    save(fig,'global_chart_equivariance.png')


def plot_pose(poses):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    tags=['all','traj_005','traj_016','traj_019']
    x=np.arange(len(tags))
    for ax,key,title in zip(axes,('translation_rmse_m','rotation_rmse_deg'),('Translation RMSE (m)','Rotation RMSE (°)')):
        for i,m in enumerate(MODELS):
            rr={r['trajectory']:r for r in poses if r['method']==m and r['chart']=='original' and r['k']=='0'}
            ax.bar(x+(i-.5)*.34,[float(rr[t][key]) for t in tags],.32,label=m,color=PALETTE[m])
        ax.set(xticks=x,xticklabels=tags,ylabel=title,title='Original chart')
        ax.legend()
    save(fig,'pose_recovery.png')


def plot_diagnostics():
    jac=read(OUT/'jacobian_audit.json')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    x=np.arange(1,7)
    for m in MODELS:
        q=np.quantile([r['singular_values'] for r in jac[m]['rows']],[.05,.5,.95],axis=0)
        ax.plot(x,q[1],marker='o',color=PALETTE[m],label=m)
        ax.fill_between(x,q[0],q[2],color=PALETTE[m],alpha=.15)
    ax.set(xlabel='Ordered singular value',ylabel='Jacobian singular value',yscale='log',xticks=x)
    ax.legend()
    save(fig,'jacobian_spectrum.png')

    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    logs=read_csv('training_log.csv')
    with (BASE/'C1/training.jsonl').open() as f:
        base=[json.loads(line) for line in f]
    for m,rs in (('C1',base),('C2',logs)):
        train=np.array([float(r['loss']) for r in rs]).reshape(-1,100).mean(1)
        ax.plot(np.arange(1,len(train)+1)*100,train,label=m,color=PALETTE[m])
    ax.set(xlabel='Optimizer update',ylabel='Mean loss per 100 updates',yscale='log')
    ax.legend()
    save(fig,'training_loss.png')

    count=read(OUT/'augmentation_exposure.json')['q_counts']
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    x=np.arange(24)
    ax.bar(x,[count[str(i)] for i in x],color=PALETTE['C2'])
    ax.set(xticks=x,xlabel='Orientation ID',ylabel='Window exposures')
    save(fig,'orientation_exposure.png')


def main():
    (OUT/'figures').mkdir(exist_ok=True)
    plot_equivariance(read_csv('c1_vs_c2_equivariance.csv'))
    plot_charts(read_csv('c1_vs_c2_global_chart_equivariance.csv'))
    plot_pose(read_csv('c1_vs_c2_pose_recovery.csv'))
    plot_diagnostics()


if __name__=='__main__':
    main()
