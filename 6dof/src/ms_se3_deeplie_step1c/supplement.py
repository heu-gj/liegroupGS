"""Read-only explanatory summaries and an explicitly post-hoc failure curvature check."""
import json,torch
from .common import setup,config,OUT,write,values,scales
from .losses import Aggregation
from .model import Predictor
from .data import load
from .metrics import residual
from ms_se3_deeplie_v1.se3_ops import inverse,se3_exp,se3_log

def main():
    setup();cfg=config();rows=[]
    for seed in cfg['seeds']:
        for name in cfg['models']:
            for phase in ['initial','selected']:
                data=json.loads((OUT/f'diagnostics/seed_{seed}/{name}/{phase}/Hessians.json').read_text())['rows'];K=3 if name=='D' else 1
                rows.append(dict(seed=seed,model=name,phase=phase,
                    additive_negative_branch_counts=[sum(float(torch.linalg.eigvalsh(torch.tensor(r['additive_branch_Hessians'][k])).min())<-1e-8 for r in data) for k in range(K)],
                    physical_right_negative_branch_counts=[sum(float(torch.linalg.eigvalsh(torch.tensor(r['physical_right_branch_Hessians'][k])).min())<-1e-8 for r in data) for k in range(K)],
                    count=len(data)))
    write(OUT/'diagnostics/branch_curvature_summary.json',dict(rows=rows,note='Individual branch negative curvature need not make total Hessian indefinite; total has separate analysis.'))
    # Failure rule already fixed in protocol; supplement never feeds model selection.
    failure=json.loads((OUT/'failure_cases.json').read_text())['rows'];ids=[r['id'] for r in failure if r['category']=='D_worse'][:5]
    test=load(OUT/'datasets/test.pt');ix=[next(i for i,m in enumerate(test['metadata']) if m['id']==id) for id in ids];D=scales(cfg);hard=[]
    for seed in cfg['seeds']:
        for name in cfg['models']:
            m=Predictor(cfg,seed);m.load_state_dict(torch.load(OUT/f'formal/seed_{seed}/{name}/selected.pt',map_location='cpu',weights_only=False)['model']);agg=Aggregation(name,cfg)
            with torch.no_grad():pred=m(test['features'][ix],test['observations'][ix,0])
            for j,i in enumerate(ix):
                t=test['target'][i];p=pred[j];x=se3_log(inverse(t)@p)
                ha=torch.autograd.functional.hessian(lambda u:agg(u*D),x/D)
                hp=torch.autograd.functional.hessian(lambda u:agg(se3_log(inverse(t)@p@se3_exp(u*D))),torch.zeros(6))
                hard.append(dict(seed=seed,model=name,**test['metadata'][i],xi=values(x),additive_Hessian_eigs=values(torch.linalg.eigvalsh(ha)),physical_right_Hessian_eigs=values(torch.linalg.eigvalsh(hp))))
    write(OUT/'diagnostics/posthoc_failure_curvature.json',dict(rows=hard,selection_rule='Top five D-minus-control error cases from predefined failures; explanatory post-hoc, not independent confirmatory probes.',no_retraining=True,no_success_rule_changes=True))
    # Separate axes for differently scaled training losses; never rank by values.
    import os
    os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,3.8))
    for ax,name in zip(axs,cfg['models']):
        for seed in cfg['seeds']:
            logs=[json.loads(s) for s in (OUT/f'formal/seed_{seed}/{name}/steps.jsonl').read_text().splitlines()]
            ax.plot([r['step'] for r in logs],[r['loss'] for r in logs],lw=.65,label=str(seed))
        ax.set_title(name+' training loss (own scale)');ax.set_yscale('log');ax.set_xlabel('Optimizer step');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Training diagnostics only: absolute losses are not a performance comparison');fig.tight_layout()
    for ext in ['png','pdf']:
        p=OUT/f'figures/07_training_losses.{ext}'
        if p.exists():raise FileExistsError(p)
        fig.savefig(p,dpi=160,bbox_inches='tight')
    plt.close(fig)
    write(OUT/'supplement_manifest.json',dict(figures=['figures/07_training_losses.png','figures/07_training_losses.pdf'],numerics=['diagnostics/branch_curvature_summary.json','diagnostics/posthoc_failure_curvature.json'],model_selection_unchanged=True))
if __name__=='__main__':main()
