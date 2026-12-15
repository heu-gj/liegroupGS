"""Standalone scientific figures from saved results; no new samples or tuning."""
import json,os
from pathlib import Path
from .common import OUT,STUDY_ROOT
os.environ['MPLCONFIGDIR']=str(STUDY_ROOT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
COLORS=['#2563eb','#e69f00','#009e73']
SHORT={'fixed_huber':'Fixed pseudo-Huber','A_amplitude_gate':'A: amplitude gates','B_feature_softmax':'B: feature Softmax',
       'C_joint_9_experts':'C: rotation/translation 9 experts','A_normalized_experts':'A: normalized experts',
       'B_normalized_experts':'B: normalized experts','D_integrated_bands':'D: integrated bands',
       'single_equivalent':'Equivalent single SPD','three_quadratic':'Three quadratic'}
FIGDIR=STUDY_ROOT/'figures'
def load(name):return json.loads((OUT/name).read_text())
def save(fig,name):
    FIGDIR.mkdir(exist_ok=True)
    if (FIGDIR/(name+'.png')).exists() and (FIGDIR/(name+'.pdf')).exists():
        plt.close(fig);return
    fig.savefig(FIGDIR/(name+'.png'),dpi=150,bbox_inches='tight')
    fig.savefig(FIGDIR/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
def main():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    models={n:load(f'mechanisms/{n}.json') for n in SHORT}
    selected=['fixed_huber','A_amplitude_gate','B_feature_softmax','A_normalized_experts','B_normalized_experts','D_integrated_bands']
    fig,axes=plt.subplots(6,4,figsize=(15,19))
    for row,name in enumerate(selected):
        data=models[name];r=[d for d in data['records'] if d['group']=='pure_tx' and d.get('scan',False)]
        x=[d['amplitude'] for d in r]
        for k,label in enumerate(data['labels']):
            color=COLORS[k]
            axes[row,0].plot(x,[d['loss_terms'][k] for d in r],label=label,color=color)
            axes[row,1].plot(x,[d['gradient_norm'][k] for d in r],color=color)
            axes[row,2].plot(x,[d['Hessian_frobenius_norm'][k] for d in r],color=color)
            axes[row,3].plot(x,[d['gates'][k] for d in r],color=color)
        for col in range(4):
            ax=axes[row,col];ax.set_xscale('log');ax.grid(alpha=.18);ax.set_xlabel('pure tx amplitude [m]')
            if col<3:ax.set_yscale('log')
        axes[row,0].set_ylabel(SHORT[name]);axes[row,0].legend(fontsize=8)
    for j,t in enumerate(['Actual branch loss','Full branch gradient norm','Branch Hessian Frobenius norm','Gate / derivative activity']):axes[0,j].set_title(t)
    fig.suptitle('Same amplitude probes: gates alone do not prove loss/gradient ownership\nD activity is a mean of modal slope gates; its actual derivatives are in the middle panels',fontsize=13,y=1.005)
    fig.tight_layout();save(fig,'01_branch_loss_gradient_Hessian_gate')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for name,data in models.items():
        if name=='three_quadratic':continue
        for j,group in enumerate(['pure_tx','pure_rx','coupled']):
            r=[d for d in data['records'] if d['group']==group and d.get('scan',False)]
            x=[d['amplitude'] for d in r]
            axes[0,j].plot(x,[d['total_signed_radial_gradient'] for d in r],label=SHORT[name])
            axes[1,j].plot(x,[min(d['total_Hessian_eigenvalues']) for d in r])
            axes[0,j].set_title(group)
    for ax in axes.flat:
        ax.set_xscale('log');ax.set_yscale('symlog',linthresh=.001);ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.15)
    axes[0,0].set_ylabel('signed radial gradient x·grad L');axes[1,0].set_ylabel('minimum Hessian eigenvalue [common units]')
    axes[0,0].legend(fontsize=7);fig.tight_layout();save(fig,'02_signed_gradient_and_negative_curvature')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for j,name in enumerate(['A_amplitude_gate','B_feature_softmax','C_joint_9_experts']):
        r=[d for d in models[name]['records'] if d['group']=='pure_tx' and d.get('scan',False)];x=[d['amplitude'] for d in r]
        own=np.asarray([d['expert_gradient_terms'] for d in r]).sum(1)[:,3]
        route=np.asarray([d['gate_gradient_terms'] for d in r]).sum(1)[:,3]
        axes[0,j].plot(x,own,label='g grad expert');axes[0,j].plot(x,route,label='expert grad g');axes[0,j].plot(x,own+route,label='full gradient')
        axes[0,j].set_title(SHORT[name]);axes[0,j].legend(fontsize=8)
        for k,label in enumerate(models[name]['labels']):axes[1,j].plot(x,[d['gates'][k] for d in r],label=label)
        axes[1,j].legend(fontsize=6,ncol=3)
    for ax in axes.flat:ax.set_xscale('log');ax.grid(alpha=.15);ax.set_xlabel('translation [m]')
    for ax in axes[0]:ax.set_yscale('symlog',linthresh=.001);ax.axhline(0,color='black',lw=.5)
    axes[0,0].set_ylabel('signed tx derivative [50mm units]');axes[1,0].set_ylabel('input-dependent gate')
    fig.tight_layout();save(fig,'03_gate_vs_expert_gradient_decomposition')
    # Direct comparisons of gate winner, loss winner, gradient winner.
    fig,axes=plt.subplots(3,3,figsize=(13,10))
    d=models['D_integrated_bands']
    for j,group in enumerate(['pure_tx','pure_rx','coupled']):
        r=[s for s in d['records'] if s['group']==group and s.get('scan',False)];x=[s['amplitude'] for s in r]
        for row,key in enumerate(['loss_terms','gradient_norm','Hessian_frobenius_norm']):
            ar=np.asarray([s[key] for s in r]);frac=ar/(ar.sum(1,keepdims=True)+1e-30)
            for k,label in enumerate('SML'):axes[row,j].plot(x,frac[:,k],label=label,color=COLORS[k])
            axes[row,j].set_xscale('log');axes[row,j].set_ylim(0,1);axes[row,j].grid(alpha=.2)
        axes[0,j].set_title(group);axes[2,j].set_xlabel('amplitude: m / deg / multiplier')
    for i,label in enumerate(['Loss fraction','Full gradient norm fraction','Hessian norm fraction']):axes[i,0].set_ylabel(label)
    axes[0,0].legend();fig.suptitle('D: different branch terms have measurable contributions; loss/gradient/Hessian need not share a winner')
    fig.tight_layout();save(fig,'04_integrated_actual_contributions')
    spd=load('spd_weight_stability.json');fig,axes=plt.subplots(2,3,figsize=(14,8))
    for row,path in enumerate(['uniform_scale','anisotropic_condition']):
        for method in ['unbounded_SPD','trace_normalized','logdet_regularized','spectral_box','trace_plus_spectral','frozen_identity']:
            r=[x for x in spd['rows'] if x['method']==method and x['path']==path];xs=[x['logscale'] for x in r]
            axes[row,0].plot(xs,[min(x['eigenvalues']) for x in r],label=method)
            axes[row,1].plot(xs,[x['condition'] for x in r]);axes[row,2].plot(xs,[x['quadratic_probe_loss'] for x in r])
        axes[row,0].set_ylabel(path)
    for j,t in enumerate(['minimum metric eigenvalue','metric condition','same fixed residual loss']):axes[0,j].set_title(t)
    for ax in axes.flat:ax.set_yscale('log');ax.grid(alpha=.2);ax.set_xlabel('deterministic logscale (not training time)')
    axes[0,0].legend(fontsize=7);fig.tight_layout();save(fig,'05_SPD_eigen_condition_stress')
    groups=['small_translation','medium_translation','large_translation','small_rotation','medium_rotation','large_rotation','small_rot_large_translation','large_rot_small_translation']
    fig,axes=plt.subplots(1,3,figsize=(16,6))
    for j,name in enumerate(['fixed_huber','B_feature_softmax','D_integrated_bands']):
        dd=models[name];stats={s['group']:s for s in dd['group_summaries']};bottom=np.zeros(len(groups))
        for k,label in enumerate('SML'):
            y=np.array([stats[g]['gradient_dominance_fraction'][label] for g in groups]);axes[j].barh(range(len(groups)),y,left=bottom,label=label,color=COLORS[k]);bottom+=y
        axes[j].set_yticks(range(len(groups)),groups);axes[j].set_xlim(0,1);axes[j].set_title(SHORT[name]);axes[j].set_xlabel('fraction of samples with largest full branch gradient norm')
        axes[j].legend()
    fig.tight_layout();save(fig,'06_group_gradient_dominance')
    manifest=[str(p.relative_to(STUDY_ROOT)) for p in sorted(FIGDIR.iterdir())]
    with (STUDY_ROOT/'figure_manifest.json').open('x') as f:json.dump({'authoritative_run':str(OUT),'figures':manifest,'no_data_reselection':True},f,indent=2)
    print('FIGURES',len(manifest),flush=True)
if __name__=='__main__':main()
