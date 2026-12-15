"""Publication-style static figures using stored results only."""
import os,json
from .common import OUT,config,write
os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
COL=['#2563eb','#d97706','#059669']

def load(p):return json.loads((OUT/p).read_text())
def save(fig,name):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    for ext in ['png','pdf']:
        p=folder/(name+'.'+ext)
        if p.exists():raise FileExistsError(p)
        fig.savefig(p,dpi=160,bbox_inches='tight')
    plt.close(fig)

def main():
    cfg=config();plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(13,3.7))
    for j,metric in enumerate(['joint','rotation_deg','translation_m']):
        for i,seed in enumerate(cfg['seeds']):
            for name,ls in [('D','-'),('control','--')]:
                data=load(f'formal/seed_{seed}/{name}/validation.json')['rows']
                axs[j].plot([r['step'] for r in data],[r['metrics']['ID_macro'][metric] for r in data],ls,color=COL[i],label=f'{seed} {name}')
        axs[j].set_xlabel('Optimizer step');axs[j].set_ylabel('Validation '+metric);axs[j].grid(alpha=.2)
    axs[0].legend(fontsize=7,ncol=2);fig.suptitle('Fixed-budget paired learning: validation geometry, not loss rankings');fig.tight_layout();save(fig,'01_validation_geometry')
    stats=load('paired_statistics.json');groups=stats['group_comparison'];fig,axs=plt.subplots(3,1,figsize=(12,10))
    for j,metric in enumerate(['joint','rotation_deg','translation_m']):
        vals=np.array([[r[metric][name] for r in groups] for name in ['D','control']]);x=np.arange(len(groups))
        for k,name in enumerate(['D','control']):axs[j].bar(x+(k-.5)*.36,vals[k],width=.36,label=name,color=COL[k])
        axs[j].set_yscale('log');axs[j].set_ylabel('Mean '+metric);axs[j].set_xticks(x,[r['group'] for r in groups],rotation=28,ha='right');axs[j].grid(axis='y',alpha=.2)
    axs[0].legend();fig.suptitle('Identical held-out cases, averaged over three seeds; lower is better');fig.tight_layout();save(fig,'02_scale_generalization')
    sweep=load('diagnostics/branch_amplitude_sweeps.json');fig,axs=plt.subplots(3,3,figsize=(12,10))
    for col,family in enumerate(['rotation_deg','translation_m','coupled_multiplier']):
        data=[r for r in sweep['rows'] if r['family']==family];x=[r['amplitude'] for r in data]
        for row,key in enumerate(['terms','gradient_norms','Hessian_norms']):
            A=np.array([r[key] for r in data]);A=A/np.maximum(A.sum(1,keepdims=True),1e-30)
            for k,b in enumerate('SML'):axs[row,col].plot(x,A[:,k],color=COL[k],label=b)
            axs[row,col].set_xscale('log');axs[row,col].set_ylim(0,1);axs[row,col].grid(alpha=.2)
        axs[0,col].set_title(family);axs[2,col].set_xlabel('Residual amplitude')
    for row,label in enumerate(['Branch loss fraction','Actual gradient norm fraction','Full Hessian norm fraction']):axs[row,0].set_ylabel(label)
    axs[0,0].legend();fig.suptitle('D response is fixed before/after training; Hessian and gradient ownership differ');fig.tight_layout();save(fig,'03_branch_residual_sweeps')
    diag=load('diagnostics/summary.json');fig,axs=plt.subplots(1,2,figsize=(13,5))
    for j,phase in enumerate(['initial','selected']):
        rr=[r for r in diag['D_branch_states'] if r['phase']==phase];groups=cfg['data']['test_groups'];bottom=np.zeros(len(groups))
        for k,b in enumerate('SML'):
            vals=[np.mean([r['group_gradient_dominance'][g][b] for r in rr]) for g in groups]
            axs[j].barh(groups,vals,left=bottom,color=COL[k],label=b);bottom+=vals
        axs[j].set_xlim(0,1);axs[j].set_title(phase);axs[j].set_xlabel('Fraction of samples: actual residual-gradient owner')
    axs[0].legend();fig.suptitle('Groups describe TRUE motion; branch ownership describes prediction ERROR');fig.tight_layout();save(fig,'04_actual_branch_before_after')
    fig,axs=plt.subplots(1,3,figsize=(13,3.8));curv=diag['Hessian_parameter_summaries']
    for name,color in [('D',COL[0]),('control',COL[1])]:
        for phase,marker in [('initial','o'),('selected','x')]:
            rr=[r for r in curv if r['model']==name and r['phase']==phase]
            for j,key in enumerate(['minimum_additive_eigenvalue','minimum_physical_right_eigenvalue','maximum_parameter_gradient_cancellation']):
                axs[j].plot([r['seed'] for r in rr],[r[key] for r in rr],marker+'-',color=color,label=name+' '+phase)
    for j,title in enumerate(['Minimum additive Log Hessian eig.','Minimum physical right Hessian eig.','Max parameter-gradient cancellation']):axs[j].set_title(title);axs[j].grid(alpha=.2);axs[j].ticklabel_format(useOffset=False,style='plain',axis='x')
    axs[0].legend(fontsize=7);fig.suptitle('Representative finite probes; coordinate-dependent curvature');fig.tight_layout();save(fig,'05_curvature_and_cancellation')
    fig,axs=plt.subplots(1,3,figsize=(13,3.7))
    for seed in cfg['seeds']:
        for name,ls in [('D','-'),('control','--')]:
            logs=[json.loads(x) for x in (OUT/f'formal/seed_{seed}/{name}/steps.jsonl').read_text().splitlines()]
            axs[0].plot([x['step'] for x in logs],[x['preclip_gradient_norm'] for x in logs],ls,lw=.6,label=f'{seed} {name}')
    axs[0].set_yscale('log');axs[0].set_xlabel('Optimizer step');axs[0].set_title('Finite gradients, before clip');axs[0].legend(fontsize=6,ncol=2)
    review=load('fairness_review.json')['rows'];labels=[str(r['seed'])+' '+r['model'] for r in review]
    axs[1].bar(labels,[r['total_seconds'] for r in review],color=[COL[0] if r['model']=='D' else COL[1] for r in review]);axs[1].tick_params(axis='x',rotation=50);axs[1].set_title('CPU training wall seconds')
    axs[2].plot([0,600],[1,1],label='min=max eigenvalue, condition');axs[2].set_ylim(.8,1.2);axs[2].set_title('Frozen dimensionless SPD W=I');axs[2].set_xlabel('Optimizer step');axs[2].legend(fontsize=7)
    fig.tight_layout();save(fig,'06_stability_and_compute')
    write(OUT/'figure_manifest.json',dict(files=[str(p.relative_to(OUT)) for p in sorted((OUT/'figures').iterdir())],data_source='Persisted train/evaluation/diagnostic data only; no fitting'))
if __name__=='__main__':main()
