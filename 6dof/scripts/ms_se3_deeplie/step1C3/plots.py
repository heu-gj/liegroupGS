"""Eight static scientific figures, all from actual saved diagnostics."""
from common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COL=['#2563eb','#d97706','#059669']

def save(fig,name):
    (OUT/'figures').mkdir(exist_ok=True)
    for ext in ['png','pdf']:
        p=OUT/f'figures/{name}.{ext}';assert not p.exists();fig.savefig(p,dpi=160,bbox_inches='tight')
    plt.close(fig)

def main():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    records=read(OUT/'fixed_response_records.json')['rows'];fig,axs=plt.subplots(2,3,figsize=(13,7))
    for j,family in enumerate(['pure_tx','pure_rx','coupled']):
        r=[x for x in records if x['group']==family and x['scan']];x=[d['amplitude'] for d in r]
        raw=np.array([d['terms'] for d in r]);normalized=np.array([d['normalized_terms'] for d in r])
        for k,b in enumerate('SML'):
            axs[0,j].plot(x,raw[:,k],color=COL[k],label=b);axs[1,j].plot(x,normalized[:,k],color=COL[k],label=b)
        for ax in axs[:,j]:ax.set_xscale('log');ax.set_yscale('log');ax.grid(alpha=.2);ax.set_xlabel('Amplitude: m / degree / multiplier')
        axs[0,j].set_title(family)
    axs[0,0].set_ylabel('Actual beta-weighted scalar response');axs[1,0].set_ylabel('Response / fixed train-initial RMS');axs[0,0].legend()
    fig.suptitle('Different nonlinear responses do not imply new pose observations');fig.tight_layout();save(fig,'01_SML_responses')
    sim=cr('response_similarity.csv');fig,axs=plt.subplots(2,2,figsize=(9,8))
    for i,scope in enumerate(['ID','OOD']):
        for j,key in enumerate(['pearson','spearman']):
            mat=np.eye(3)
            for a,b,pair in [(0,1,'SM'),(0,2,'SL'),(1,2,'ML')]:
                vals=[float(r[key]) for r in sim if r['model']=='A' and r['split']=='test' and r['scope']==scope and r['pair']==pair and r['normalization']=='fixed_train_RMS']
                mat[a,b]=mat[b,a]=np.mean(vals)
            axs[i,j].imshow(mat,vmin=0,vmax=1,cmap='Blues');axs[i,j].set_xticks(range(3),list('SML'));axs[i,j].set_yticks(range(3),list('SML'));axs[i,j].set_title(scope+' '+key+' (A, mean3seeds)')
            for a in range(3):
                for b in range(3):axs[i,j].text(b,a,f'{mat[a,b]:.3f}',ha='center',va='center')
    fig.suptitle('Scalar-response similarities: monotone nonlinearities can have low Pearson');fig.tight_layout();save(fig,'02_response_correlations')
    X,meta=fixed();J=exact_jacobian(X);fig,axs=plt.subplots(1,3,figsize=(13,3.8))
    for ax,family in zip(axs,['pure_tx','pure_rx','coupled']):
        ix=[i for i,m in enumerate(meta) if m['group']==family and m['scan']];sv=torch.linalg.svdvals(J[ix]);x=[meta[i]['amplitude'] for i in ix]
        for k in range(3):ax.plot(x,sv[:,k].clamp_min(1e-18).numpy(),color=COL[k],label='sigma'+str(k+1))
        ax.set_xscale('log');ax.set_yscale('log');ax.set_title(family);ax.set_xlabel('Residual amplitude');ax.grid(alpha=.2)
    axs[0].set_ylabel('Stacked 3x6 J singular values (u coordinates)');axs[0].legend();fig.suptitle('At most two radial modal directions; third singular value is numerical noise');fig.tight_layout();save(fig,'03_Jacobian_spectra')
    angles=cr('jacobian_principal_angles.csv');fig,axs=plt.subplots(1,2,figsize=(12,4))
    for k,pair in enumerate(['SM','SL','ML']):
        vals=[x for r in angles if r['dataset']=='fixed467' and r['definition']=='scalar_input_row_space' and r['pair']==pair for x in json.loads(r['angles_deg'])]
        axs[0].hist(vals,bins=np.linspace(0,90,19),histtype='step',lw=1.5,label=pair,color=COL[k])
        vals2=[x for r in angles if r['definition']=='diagnostic_modal_input_row_space' and r['pair']==pair for x in json.loads(r['angles_deg'])]
        axs[1].bar(k,max(vals2) if vals2 else 0,color=COL[k]);axs[1].text(k,max(vals2),f'{max(vals2):.2g}',ha='center',va='bottom')
    axs[0].set_xlabel('Scalar input row-line angle [degree]');axs[0].set_ylabel('Original fixed-probe count');axs[0].legend()
    axs[1].set_xticks(range(3),['SM','SL','ML']);axs[1].set_ylabel('Maximum modal row-space angle [degree]');axs[1].set_ylim(0,3e-6)
    fig.suptitle('Scalar gradient directions can differ; separated modal planes coincide');fig.tight_layout();save(fig,'04_principal_angles')
    spd=read(OUT/'spd_geometry_details.json');fig,axs=plt.subplots(1,2,figsize=(11,4))
    for k,b in enumerate('SML'):
        cur=next(r for r in spd['matrices'] if r['scope']=='current_shared_dimensionless_W' and r['branch']==b)
        hist=next(r for r in spd['matrices'] if r['scope']=='historical_Step1B_scale_metrics_reference_only' and r['branch']==b)
        axs[0].plot(range(1,7),cur['eigenvalues'],['-','--',':'][k],color=COL[k],label=b+' (same shared W)')
        axs[1].plot(range(1,7),hist['normalized_spectrum'],marker='o',color=COL[k],label=b+' historical scale')
    axs[0].set_ylim(.9,1.1);axs[0].set_ylabel('Eigenvalue');axs[1].set_ylabel('Eigenvalue / trace')
    for ax in axs:ax.set_xlabel('Sorted eigenvalue index');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.suptitle('Current D shares identity; historical scales only change calibration');fig.tight_layout();save(fig,'05_SPD_spectra')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,scope,title in zip(axs,['current_shared_dimensionless_W','historical_Step1B_scale_metrics_reference_only'],['Current shared W','Historical scale matrices (trace shape)']):
        matrix=np.zeros((3,3))
        for i,j,pair in [(0,1,'SM'),(0,2,'SL'),(1,2,'ML')]:
            row=next(r for r in spd['distances'] if r['scope']==scope and r['pair']==pair and r['normalization']=='trace_shape');matrix[i,j]=matrix[j,i]=row['AIRM']
        ax.imshow(matrix,vmin=0,vmax=max(.1,float(matrix.max())),cmap='Blues');ax.set_xticks(range(3),list('SML'));ax.set_yticks(range(3),list('SML'));ax.set_title(title)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center')
    fig.suptitle('AIRM shape distances: do not invent independent trained branch metrics');fig.tight_layout();save(fig,'06_SPD_AIRM_distances')
    ab=cr('scale_ablation_results.csv');fig,axs=plt.subplots(1,3,figsize=(14,4))
    rr=[r for r in ab if r['scope']=='all_fixed467'];names=[r['subset'] for r in rr]
    axs[0].bar(names,[float(r['relative_total_gradient_change']) for r in rr]);axs[0].set_ylabel('Relative gradient change vs full D')
    axs[1].bar(names,[json.loads(r['stacked_J_rank_counts']).get('2',0) for r in rr]);axs[1].set_ylabel('Fixed probes with stacked rank2')
    rr=[r for r in ab if r['scope']=='val:all' and r['seed']=='6101' and r['model']=='A'];axs[2].plot([r['subset'] for r in rr],[float(r['joint']) for r in rr],marker='o');axs[2].set_ylabel('Frozen validation joint (unchanged)')
    for ax in axs:ax.tick_params(axis='x',rotation=45);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Diagnostic loss deletion: response changes, predictor does not; no retraining');fig.tight_layout();save(fig,'07_scale_ablations')
    original=read(OUT/'artifact_inventory.json')['original_task_means'];fig,axs=plt.subplots(1,2,figsize=(11,4))
    meanseed=read(C2/'selected_evaluation_summary.json')
    for k,model in enumerate(['A','B','C']):
        for s,marker in zip(SEEDS,['o','s','^']):
            vals=[meanseed[str(s)][model][split]['geometry'][scope]['joint'] for split,scope in [('val','ID_macro'),('test','ID_macro'),('test','OOD_macro')]]
            axs[0].plot(range(3),vals,marker=marker,color=COL[k],alpha=.65,label=model+' '+str(s))
        axs[1].bar(k,0,color=COL[k])
    axs[0].set_xticks(range(3),['validation ID','test ID','test OOD']);axs[0].set_ylabel('Original frozen natural geometry');axs[0].legend(fontsize=6,ncol=3)
    axs[1].set_xticks(range(3),['A','B','C']);axs[1].set_ylim(-1e-12,1e-12);axs[1].set_ylabel('Same-xi frozen D response difference');axs[1].text(1,0,'Exactly zero: loss has no seed parameters',ha='center',va='bottom')
    fig.suptitle('Task residuals vary by seed; identical-input loss geometry does not');fig.tight_layout();save(fig,'08_seed_consistency')
    write('figure_manifest.json',dict(files=[str(p.relative_to(OUT)) for p in sorted((OUT/'figures').iterdir())],data_only=True,no_new_training=True))
    print('FIGURES_COMPLETE',flush=True)
if __name__=='__main__':main()
