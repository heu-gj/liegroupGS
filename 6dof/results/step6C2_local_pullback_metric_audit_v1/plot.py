"""Publication plots for the frozen Step6C2 audit."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE.parents[1]/'figures'/HERE.name
MODELS=('C1-GPU','C2-CPU','C2-GPU')
COLORS=('#486581','#ca7757','#337d6d')
AXES=('tx','ty','tz','rx','ry','rz')
TRACKS=('traj_005','traj_016','traj_019')
MODES=('translation-only','rotation-only','coupled')


def rows(name):
    with (HERE/name).open(newline='') as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=165)
    plt.close(fig)


def spectrum():
    data=rows('local_jacobian_statistics.csv')
    eig=rows('pullback_metric_eigenvalues.csv')
    fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained')
    for tag,color in zip(MODELS,COLORS):
        r=[json.loads(x['singular_values']) for x in data if x['model']==tag]
        med=np.median(r,axis=0); lo,hi=np.quantile(r,[.05,.95],axis=0)
        x=np.arange(1,7)
        ax.plot(x,med,'.-',color=color,label=tag)
        ax.fill_between(x,lo,hi,color=color,alpha=.13)
    ax.set(xlabel='Ordered singular value',ylabel='Scaled input Jacobian singular values',xticks=np.arange(1,7))
    ax.legend()
    save(fig,'jacobian_singular_values')

    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,key,title in zip(axes,('eigenvalue','trace_normalized'),('Raw standardized-input metric','Trace-normalized metric')):
        for tag,color in zip(MODELS,COLORS):
            vals=np.array([float(r[key]) for r in eig if r['model']==tag]).reshape(-1,6)[:,::-1]
            lo,md,hi=np.quantile(vals,[.05,.5,.95],axis=0)
            x=np.arange(1,7)
            ax.plot(x,md,'.-',label=tag,color=color); ax.fill_between(x,lo,hi,color=color,alpha=.13)
        ax.set(xlabel='Eigenvalue index, descending',title=title,yscale='log')
    axes[0].legend(fontsize=8)
    save(fig,'pullback_metric_eigenvalues')

    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    data_by_model=[np.sort([float(r['condition_number']) for r in data if r['model']==tag]) for tag in MODELS]
    for tag,color,v in zip(MODELS,COLORS,data_by_model):
        ax.step(v,np.arange(1,len(v)+1)/len(v),label=tag,color=color,where='post')
    ax.set(xlabel='Local condition number',ylabel='Empirical fraction of validation poses')
    ax.legend()
    save(fig,'local_condition_number')


def sensitivities():
    data=rows('directional_sensitivity.csv')
    stats=rows('jacobian_bootstrap_by_axis.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for i,(m,color) in enumerate(zip(MODELS,COLORS)):
        base=[r for r in stats if r['model']==m and r['trajectory']=='all']
        raw=[np.mean([float(r['column_norm']) for r in data if r['model']==m and r['axis']==a]) for a in AXES]
        md=np.array([float(r['mean']) for r in base])
        lo=np.array([float(r['ci_mean_low']) for r in base]); hi=np.array([float(r['ci_mean_high']) for r in base])
        x=np.arange(6)+(i-1)*.24
        axes[0].bar(x,raw,.22,label=m,color=color)
        axes[1].bar(x,md,.22,yerr=np.stack((md-lo,hi-md)),capsize=2,label=m,color=color)
    for ax,title in zip(axes,('Input-normalized column norms','Column norms after trace normalization')):
        ax.set(xticks=np.arange(6),xticklabels=AXES,title=title)
    axes[0].legend(fontsize=8)
    save(fig,'translation_rotation_sensitivity')


def motion():
    ci=rows('bootstrap_confidence_intervals.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,key,title in zip(axes,('residual','ratio'),('Raw latent residual L2','Residual / encoded displacement')):
        for i,(m,color) in enumerate(zip(MODELS,COLORS)):
            r={x['mode']:x for x in ci if x['model']==m and x['metric']==key and x['trajectory']=='all'
               and x['component']=='all' and x['statistic']=='mean'}
            md=np.array([float(r[t]['estimate']) for t in MODES])
            lo=np.array([float(r[t]['ci_low']) for t in MODES]); hi=np.array([float(r[t]['ci_high']) for t in MODES])
            ax.bar(np.arange(3)+(i-1)*.24,md,.22,yerr=np.stack((md-lo,hi-md)),capsize=2,color=color,label=m)
        ax.set(title=title,xticks=np.arange(3),xticklabels=('Translation','Rotation','Coupled'))
    axes[0].legend(fontsize=8)
    save(fig,'motion_type_residuals')

    fig,axes=plt.subplots(1,3,sharey=True,figsize=(13,4.4),layout='constrained')
    wanted=[(m,'all','all') for m in MODES]+[('coupled',c,a) for c in ('t_axis','r_axis') for a in ('x','y','z')]
    for ax,tid in zip(axes,TRACKS):
        for i,(model,color) in enumerate(zip(MODELS[1:],COLORS[1:])):
            lookup={(r['mode'],r['component'],r['axis']):r for r in ci if r['model']==model and r['metric']=='ratio'
                    and r['trajectory']==tid and r['statistic']=='paired_relative_mean'}
            for j,key in enumerate(wanted):
                r=lookup.get(key)
                if r and r['ci_low']:
                    lo,mid,hi=[100*float(r[k]) for k in ('ci_low','estimate','ci_high')]
                    x=j+(.13 if i else -.13)
                    ax.vlines(x,lo,hi,color=color,lw=1.1)
                    ax.scatter(x,mid,color=color,s=13,label=model if j==0 else None)
        ax.axhline(0,color='.5',lw=.8,ls='--')
        ax.set(title=tid,xticks=np.arange(len(wanted)),xticklabels=('T','R','C','C tx','C ty','C tz','C rx','C ry','C rz'))
    axes[0].legend(fontsize=7)
    axes[0].set_ylabel('Paired change in mean residual / displacement (%)')
    save(fig,'trajectory_direction_error')


if __name__=='__main__':
    spectrum()
    sensitivities()
    motion()
