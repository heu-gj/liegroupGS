"""Figures for the read-only remediation diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SCENES=('office_1','office_0')
MODELS=('C0','C1','2B-C')
COLORS=('#556e9b','#a54272','#268173')


def figures(out,rows,frames,graphs,ab,samples,snapshots):
    directory=out/'figures'
    directory.mkdir()

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(directory/(name+'.png'),dpi=160)
        plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,s in zip(axs,SCENES):
        for name in ('ORB','SIFT'):
            entries=[x for x in frames if x['scene']==s and x['matcher']==name]
            ax.plot(range(15),[x['adjacent_mutual_instances'] for x in entries],'o-',label=name)
        ax.set(title=s+' / traj_005',xlabel='Trajectory frame index',ylabel='Mutual matches to adjacent frames')
        ax.legend()
    save(fig,'frame_match_counts')

    fig,axs=plt.subplots(2,2,figsize=(8,7),layout='constrained')
    n=max(r['mutual_matches'] for r in rows)
    for i,s in enumerate(SCENES):
        for j,m in enumerate(('ORB','SIFT')):
            a=axs[i,j]
            a0=np.full((15,15),np.nan)
            filtered=[r for r in rows if (r['scene'],r['matcher'],r['partition'],r['subset'])==(s,m,'expanded','full')]
            for r in filtered:
                x,y=r['frame_i']%15,r['frame_j']%15
                a0[x,y]=a0[y,x]=r['mutual_matches']
            h=a.imshow(np.log1p(a0),vmin=0,vmax=np.log1p(n),interpolation='nearest')
            a.set(title=f'{s} {m}',xlabel='Frame j',ylabel='Frame i')
    bar=fig.colorbar(h,ax=axs,label='Mutual matches (log color scale)')
    vals=[0,1,3,10,30,100,300]
    ticks=[v for v in vals if v<=n]
    bar.set_ticks(np.log1p(ticks),labels=ticks)
    fig.savefig(directory/'candidate_match_matrix.png',dpi=160)
    plt.close(fig)

    strategies=('A_adjacent','B_window_1_3','C_appearance','D_exhaustive')
    fig,axs=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for a,m in zip(axs,('ORB','SIFT')):
        xx=np.arange(len(strategies))
        for j,(s,part) in enumerate(((SCENES[0],'full'),(SCENES[0],'A'),(SCENES[1],'A'))):
            heights=[graphs[f'{s}/{m}/{k}'][part]['largest_component'] for k in strategies]
            a.bar(xx+(j-1)*.24,heights,width=.24,label=f'{s} {part}')
        a.axhline(14,color='black',ls=':',label='Original 14/15 gate')
        a.set(title=m,xticks=xx,xticklabels=['Adjacent','Offsets 1–3','Appearance','Exhaustive'],
              ylabel='Frames in largest connected component',ylim=(0,16))
        a.legend(fontsize=7)
    save(fig,'graph_coverage')

    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for a,scene in zip(axs,SCENES):
        order=[f'{scene}/{m}/{p}' for m in ('ORB','SIFT') for p in ('legacy','expanded')]
        xx=np.arange(len(order))
        for j,group in enumerate(('A','B')):
            a.bar(xx+(j-.5)*.35,[ab[k][f'{group}_track_components'] for k in order],.35,label=group)
        a.set(title=scene,xticks=xx,xticklabels=['ORB 1–3','ORB all','SIFT 1–3','SIFT all'],
              ylabel='Assigned matched feature components')
        a.legend()
    save(fig,'ab_feature_components')

    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,scene in zip(axs,SCENES):
        d=samples[scene]
        for split,c in [('train','#335d8a'),('val','#ad4c70')]:
            val=d[f'{split}_C1'][1]
            ax.hist(val,bins=24,alpha=.55,density=True,label=split,color=c)
        ax.axvline(d['C1_radius'],c='k',ls=':',label='Frozen support radius')
        ax.set(title=scene,xlabel='C1 joint NN distance',ylabel='Density')
        ax.legend()
    save(fig,'c1_nearest_distances')

    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,scene in zip(axs,SCENES):
        d=samples[scene]
        for m,c in zip(MODELS,COLORS):
            for split,style in [('train','-'),('val','--')]:
                val=np.sort(d[f'{split}_{m}'][1]/d[m+'_radius'])
                ax.step(val,np.arange(1,len(val)+1)/len(val),where='post',ls=style,c=c,label=f'{m} {split}')
        ax.axvline(1,c='k',ls=':')
        ax.axhline(.9,c='k',ls=':')
        ax.set(title=scene,xlabel='Joint NN distance / frozen radius',ylabel='Fraction within radius')
        ax.legend(fontsize=7)
    save(fig,'support_threshold_diagnostic')

    fig,axs=plt.subplots(2,3,figsize=(12,6))
    for j,(ax,name) in enumerate(zip(axs.ravel(),('X (m)','Y (m)','Z (m)','Rx (deg)','Ry (deg)','Rz (deg)'))):
        bins=np.histogram_bin_edges(np.concatenate([samples[s]['reference'][:,j] for s in SCENES]),bins=22)
        # Extend the bins to all observed ranges, so shifted tails remain visible.
        vals=[samples[s][k][:,j] if k=='reference' else samples[s][k][0][:,j]
              for s in SCENES for k in ('reference','train_C1','val_C1')]
        bins=np.linspace(min(v.min() for v in vals),max(v.max() for v in vals),len(bins))
        for s,c in zip(SCENES,('#ae5573','#3a72a1')):
            for k,style,tag in [('reference',':','real train'),('train_C1','-','chart train'),('val_C1','--','chart val')]:
                x=samples[s][k] if k=='reference' else samples[s][k][0]
                ax.hist(x[:,j],bins=bins,density=True,histtype='step',ls=style,color=c,label=f'{s} {tag}')
        ax.set(xlabel=name,ylabel='Density')
    axs[0,0].legend(fontsize=6)
    save(fig,'six_dof_input_distribution')

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for a,s in zip(axs,SCENES):
        for k,style,name in [('reference',':','Real train'),('train_C1','-','Chart train'),('val_C1','--','Chart val')]:
            v=samples[s][k] if k=='reference' else samples[s][k][0]
            a.scatter(np.linalg.norm(v[:,:3],axis=1),np.linalg.norm(v[:,3:],axis=1),s=12,alpha=.35,label=name)
        a.set(title=s,xlabel='World translation radius (m)',ylabel='Rotation from Chart A (deg)')
        a.legend(fontsize=7)
    save(fig,'train_chart_pose_distribution')

    fig,axs=plt.subplots(2,5,figsize=(12,4))
    for i,s in enumerate(SCENES):
        for j,n in enumerate((0,3,7,10,14)):
            ax=axs[i,j]
            ax.imshow(snapshots[s][n],cmap='gray',vmin=0,vmax=255)
            ax.set_title(f'{s} frame {n}',fontsize=8)
            ax.axis('off')
    save(fig,'rgb_texture_samples')
