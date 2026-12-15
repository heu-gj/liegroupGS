"""Saved actual A/B/C curves and paired diagnostics only."""
import os
from .common import *
os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COL={'A':'#2563eb','B':'#d97706','C':'#059669'}

def cr(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def savefig(fig,name):
    (OUT/'figures').mkdir(exist_ok=True)
    for ext in ['png','pdf']:
        p=OUT/f'figures/{name}.{ext}';assert not p.exists();fig.savefig(p,dpi=160,bbox_inches='tight')
    plt.close(fig)

def main():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,seed in zip(axes,CFG['seeds']):
        for group in ['A','B','C']:
            d=read(OUT/f'formal/seed_{seed}/{group}/validation.json')['rows']
            ax.plot([r['step'] for r in d],[r['metrics']['geometry']['ID_macro']['joint'] for r in d],color=COL[group],label=group)
        ax.set_title(str(seed));ax.set_xlabel('Optimizer step');ax.set_ylabel('Natural validation joint');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Same fixed budget, unweighted validation; no test-based selection');fig.tight_layout();savefig(fig,'01_validation_training_curves')
    branches=cr('branch_contribution_curves.csv');fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,branch in zip(axes,'SML'):
        for group,ls in [('A','-'),('B','--')]:
            rr=[r for r in branches if r['model']==group and r['branch']==branch];steps=sorted({int(r['step']) for r in rr})
            y=[np.mean([float(r['weighted_mass_fraction']) for r in rr if int(r['step'])==st]) for st in steps]
            ax.plot(steps,y,ls,color=COL[group],marker='o',label=group)
        ax.set_title(branch+' actual gradient norm mass share');ax.set_ylim(0,1);ax.set_xlabel('Step');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('True shared-parameter branch gradients; weighted for B, natural for A');fig.tight_layout();savefig(fig,'02_branch_exposure_evolution')
    design=read(OUT/'balancing_weight_design.json')['rows'];fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,d in zip(axes,design):
        raw=np.array(d['G']);weighted=np.array(d['predicted_weighted_G']);x=np.arange(3)
        ax.bar(x-.17,raw/raw.sum(),width=.34,label='before');ax.bar(x+.17,weighted/weighted.sum(),width=.34,label='after fixed weights');ax.set_xticks(x,list('SML'));ax.set_ylim(0,1);ax.set_title(str(d['seed']));ax.legend(fontsize=7);ax.set_ylabel('Sample-group gradient mass share')
    fig.suptitle('Initialization sample groups are fixed; not the same as branch names');fig.tight_layout();savefig(fig,'03_before_after_fixed_weights')
    metrics=cr('per_scale_metrics.csv');fig,axes=plt.subplots(2,3,figsize=(13,7))
    for row,split in enumerate(['val','test']):
        for col,metric in enumerate(['joint','rotation_deg','translation_m']):
            names=['small','medium','large'];x=np.arange(3)
            for k,g in enumerate(['A','B','C']):
                y=[np.mean([float(r['mean']) for r in metrics if r['model']==g and r['split']==split and r['scope']==name and r['metric']==metric]) for name in names]
                axes[row,col].bar(x+(k-1)*.23,y,width=.23,color=COL[g],label=g)
            axes[row,col].set_xticks(x,['S true motion','M true motion','L true motion']);axes[row,col].set_title(split+' '+metric);axes[row,col].grid(axis='y',alpha=.2)
    axes[0,0].legend();fig.suptitle('Natural unweighted true-motion scale accuracy');fig.tight_layout();savefig(fig,'04_per_scale_errors')
    overall=cr('ID_OOD_comparison.csv');fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,metric in zip(axes,['joint','rotation_deg','translation_m']):
        for k,g in enumerate(['A','B','C']):
            names=[('val','ID_macro'),('test','ID_macro'),('test','OOD_macro')];y=[np.mean([float(r[metric]) for r in overall if r['model']==g and r['split']==split and r['scope']==scope]) for split,scope in names]
            ax.bar(np.arange(3)+(k-1)*.23,y,width=.23,color=COL[g],label=g)
        ax.set_xticks(range(3),['val ID','test ID','test OOD']);ax.set_title(metric);ax.grid(axis='y',alpha=.2)
    axes[0].legend();fig.suptitle('Natural distribution metrics; loss scales are not performance');fig.tight_layout();savefig(fig,'05_ID_OOD_comparison')
    pair=cr('paired_seed_comparison.csv');fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,comparison in zip(axes,['B-A','B-C','A-C']):
        for seed,marker in zip(CFG['seeds'],['o','s','^']):
            rr=[r for r in pair if r['comparison']==comparison and r['metric']=='joint' and r['seed']==str(seed)];y=[100*float(r['relative_gain_left']) for r in rr]
            ax.plot(['train ID','val ID','test ID','test OOD'],y,marker=marker,label=str(seed))
        ax.axhline(0,color='black',lw=.7);ax.set_title(comparison);ax.set_ylabel('Relative left gain [%]');ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Every paired seed kept; descriptive, no significance claim');fig.tight_layout();savefig(fig,'06_paired_seed_differences')
    costs=cr('runtime_comparison.csv');fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,key,title in zip(axes,['synchronized_optimizer_seconds','training_wall_seconds','peak_training_allocated_MiB'],['CUDA1 synchronized optimizer time [s]','Total wall incl. callbacks [s]','Peak training allocated [MiB]']):
        x=np.arange(3)
        for k,g in enumerate(['A','B','C']):ax.bar(x+(k-1)*.23,[float(next(r[key] for r in costs if r['model']==g and r['seed']==str(s))) for s in CFG['seeds']],width=.23,color=COL[g],label=g)
        ax.set_xticks(x,[str(s) for s in CFG['seeds']]);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    axes[0].legend();fig.tight_layout();savefig(fig,'07_training_costs')
    # Raw loss diagnostics separate families and weighting, never rank absolute values.
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,g in zip(axes,['A','B','C']):
        for seed in CFG['seeds']:
            rows=[json.loads(s) for s in (OUT/f'formal/seed_{seed}/{g}/steps.jsonl').read_text().splitlines()]
            ax.plot([r['step'] for r in rows],[r['weighted_training_loss'] for r in rows],lw=.65,label=str(seed))
        ax.set_title(g+' own-objective loss');ax.set_yscale('log');ax.set_xlabel('Step');ax.legend(fontsize=7)
    fig.suptitle('Loss diagnostics only: B is weighted, C has a different nonlinearity');fig.tight_layout();savefig(fig,'08_training_loss_diagnostics')
    write('figure_manifest.json',dict(files=[str(p.relative_to(OUT)) for p in sorted((OUT/'figures').iterdir())],actual_records_only=True))
if __name__=='__main__':main()
