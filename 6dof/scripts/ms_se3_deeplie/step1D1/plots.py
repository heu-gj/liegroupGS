from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    setup()
    with (OUT/'A_vs_P_equivalence.csv').open() as f:rows=list(csv.DictReader(f))
    with (OUT/'jacobian_equivalence.csv').open() as f:jrows=list(csv.DictReader(f))
    graph=read(OUT/'graph_information_audit.json')
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    r=[r for r in rows if r['group']=='local_taylor' and r['object_a']=='A' and r['reference_b']=='Aeq']
    x=np.array([float(z['scale']) for z in r]);y=np.array([float(z['relative_score_error']) for z in r]);axes[0,0].loglog(x,np.maximum(y,1e-16),'o-');axes[0,0].set(title='A vs fixed A-equivalent: local agreement only',xlabel='Scale of one fixed coupled twist',ylabel='Relative scalar-score difference')
    rr=[r for r in jrows if r['split']=='fixed' and r['object_a']=='A' and r['reference_b']=='P' and r['chart_status']=='smooth']
    axes[0,1].boxplot([[json.loads(r['right_spectrum_a'])['squared_singular_entropy_rank'] for r in rr],[json.loads(r['right_spectrum_b'])['squared_singular_entropy_rank'] for r in rr]],labels=['A','P'])
    axes[0,1].set(title='Full-rank codes can have different spectral balance',ylabel='Jacobian energy entropy rank',ylim=(0,6.3))
    e=np.array(graph['spectra']['unanchored_geometry']['eigenvalues']);ep=np.array(graph['spectra']['one_anchor_per_component_geometry']['eigenvalues'])
    axes[1,0].semilogy(np.arange(len(e)),np.maximum(e,1e-10),label='Unanchored: 24 null modes');axes[1,0].semilogy(np.arange(len(ep)),ep,label='One anchor per component');axes[1,0].set(title='6N point-correspondence information surrogate',xlabel='Eigenvalue index',ylabel='Eigenvalue (normalized units)');axes[1,0].legend(fontsize=8)
    old=read(ROOT/'6dof/outputs/se3_deeplie_crossview_loop_v1/cycle_consistency.json');v=np.sort([r['translation_closure_m'] for r in old['fundamental_cycles']]);axes[1,1].plot(v,np.arange(1,len(v)+1)/len(v));axes[1,1].axvline(.15,color='r',linestyle='--',label='Historical 150 mm limit');axes[1,1].set(title='Frozen RGB-D fundamental-cycle translation tail',xlabel='Closure translation (m)',ylabel='Empirical CDF');axes[1,1].legend(fontsize=8)
    fig.suptitle('Step 1D.1: close current multiscale route; observation-driven pilot is NOT RUN',fontsize=12)
    (OUT/'figures').mkdir(exist_ok=True)
    for suf in ['png','pdf']:fig.savefig(OUT/f'figures/step1D1_audit.{suf}',dpi=160)
    plt.close(fig)
    write('figure_manifest.json',dict(files=[str(OUT/f'figures/step1D1_audit.{s}') for s in ['png','pdf']],sources=['A_vs_P_equivalence.csv','jacobian_equivalence.csv','graph_information_audit.json',str(ROOT/'6dof/outputs/se3_deeplie_crossview_loop_v1/cycle_consistency.json')],no_new_optimization=True))
if __name__=='__main__':main()
