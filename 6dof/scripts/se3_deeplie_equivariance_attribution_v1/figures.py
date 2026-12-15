from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from collections import defaultdict

def main():
 cfg=read(CFG/'protocol.json');s=read(OUT/'summary.json');groups=cfg['main_groups'];colors={'A':'#6b6b6b','B':'#d95f02','C':'#1f78b4'};rows=list(csv.DictReader((OUT/'synthetic_equivariance_metrics.csv').open()));labels=[g.replace('_','\n') for g in groups]
 fig,axs=plt.subplots(1,3,figsize=(15,5))
 for ax,k in zip(axs,['A','B','C']):
  a=[[max(float(r['feature_RMS']),1e-18) for r in rows if r['kind']==k and r['group']==g] for g in groups];ax.boxplot(a,labels=labels,showfliers=False);ax.set_yscale('log');ax.set_ylim(1e-18,2);ax.set_title(k+': all 3 paired seeds');ax.tick_params(axis='x',labelsize=8,rotation=25);ax.grid(alpha=.2)
 axs[0].set_ylabel('Exact-motion encoder/action residual, feature RMS');fig.suptitle('Existing action interfaces; only C had equivariance supervision');fig.tight_layout();fig.savefig(OUT/'figures/equivariance_error_distributions.png',dpi=175);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,5));xx=np.arange(len(groups));w=.25
 for ki,k in enumerate(['A','B','C']):
  for ax,field in zip(axs,['feature_RMS_mean','normalized_over_latent_displacement_mean']):
   stats=[s['category_seed_statistics'][g][k][field] for g in groups];mu=np.array([v['mean'] for v in stats]);sd=np.array([v['sample_std'] for v in stats]);ax.errorbar(xx+(ki-1)*w,np.maximum(mu,1e-18),yerr=sd,label=k,marker='o',capsize=3,color=colors[k]);ax.set_yscale('log');ax.set_xticks(xx,labels=labels);ax.tick_params(axis='x',labelsize=8,rotation=25);ax.grid(alpha=.2);ax.legend()
 axs[0].set_ylabel('Mean per-sample feature RMS');axs[1].set_ylabel('Mean error / actual latent displacement');fig.suptitle('Train-quantile magnitude factorial; mean +/- sample SD over seeds');fig.tight_layout();fig.savefig(OUT/'figures/motion_amplitude_factorial.png',dpi=175);plt.close(fig)
 comp=list(csv.DictReader((OUT/'group_composition_metrics.csv').open()));fig,axs=plt.subplots(1,2,figsize=(12,4.5));steps=cfg['chain_lengths']
 for k in ['A','B','C']:
  v=[max(float(r['latent_group_composition_max']) for r in comp if r['kind']==k and r['group'].startswith('chain_') and int(r['steps'])==step) for step in steps];axs[0].semilogy(range(len(steps)),np.maximum(v,1e-18),marker='o',label=k,color=colors[k])
 for g in cfg['chain_groups']:
  mu=[];sd=[]
  for step in steps:
   seedmeans=[np.mean([float(r['encoder_sequential_closure_feature_RMS']) for r in comp if r['kind']=='C' and r['group']=='chain_'+g and int(r['steps'])==step and int(r['seed'])==seed]) for seed in cfg['seeds']];mu.append(np.mean(seedmeans));sd.append(np.std(seedmeans,ddof=1))
  axs[1].errorbar(range(len(steps)),np.maximum(mu,1e-18),yerr=sd,marker='o',capsize=3,label=g.replace('_',' '))
 for ax in axs:ax.set_xticks(range(len(steps)),labels=steps);ax.set_xlabel('Number of exact local motions');ax.grid(alpha=.2);ax.legend(fontsize=8)
 axs[0].set_ylabel('Worst sequential vs direct group matrix error');axs[1].set_yscale('log');axs[1].set_ylabel('C encoder closure feature RMS');fig.suptitle('Exact group composition and approximate encoder equivariance are distinct');fig.tight_layout();fig.savefig(OUT/'figures/group_composition_chain_curves.png',dpi=175);plt.close(fig)
 gr=list(csv.DictReader((OUT/'per_axis_gradient_audit.csv').open()));fig,axs=plt.subplots(1,3,figsize=(14,5));axes=['rho_x','rho_y','rho_z','phi_x','phi_y','phi_z'];ims=[]
 for ax,k in zip(axs,['A','B','C']):
  a=np.array([[np.sqrt(np.mean([float(r['gradient_RMS'])**2 for r in gr if r['kind']==k and r['group']==g and r['endpoint']=='j' and r['axis']==axis])) for axis in axes] for g in groups]);im=ax.imshow(np.maximum(a,1e-20),aspect='auto',norm=LogNorm(vmin=1e-20,vmax=.01),cmap='viridis');ims.append(im);ax.set_xticks(range(6),labels=axes,rotation=35);ax.set_yticks(range(len(groups)),labels=[g.replace('_',' ') for g in groups]);ax.set_title(k)
 fig.subplots_adjust(left=.13,right=.90,wspace=.7,bottom=.2,top=.83);cb=fig.add_axes([.92,.22,.014,.55]);fig.colorbar(ims[0],cax=cb,label='Endpoint-j gradient RMS, same existing mean16 equivariance MSE');fig.suptitle('Residual forces at satisfied exact geometry, scaled 50mm / 5deg coordinates');fig.savefig(OUT/'figures/six_axis_residual_gradients.png',dpi=175);plt.close(fig)
 hist=list(csv.DictReader((OUT/'raw/motion_histograms.csv').open()));fig,axs=plt.subplots(1,2,figsize=(13,4.5))
 for ax,field in zip(axs,['translation_m','rotation_deg']):
  bins=list(dict.fromkeys((r['lower'],r['upper']) for r in hist if r['quantity']==field));xx=np.arange(len(bins))
  for pop,label,offset in [('2B_available_pool','2B available pool',-.27),('2B_actual_C_mean','2B actual C exposure',-.09),('4B_frozen_observations','4B observations',.09),('4C_frozen_observations','4C observations',.27)]:
   vals=[]
   for lo,hi in bins:
    if pop=='2B_actual_C_mean':rr=[r for r in hist if r['population'] in [f'2B_seed{s}_C_best5000' for s in cfg['seeds']] and r['quantity']==field and r['lower']==lo and r['upper']==hi]
    else:rr=[r for r in hist if r['population']==pop and r['quantity']==field and r['lower']==lo and r['upper']==hi]
    vals.append(np.mean([float(r['fraction']) for r in rr]))
   ax.bar(xx+offset,vals,.18,label=label)
  ax.set_xticks(xx,labels=[f'{float(a):g}-{float(b):g}' for a,b in bins],rotation=40,ha='right',fontsize=8);ax.set_xlabel(field+' (bin intervals)');ax.set_ylabel('Fraction, not density');ax.legend(fontsize=8);ax.grid(alpha=.2,axis='y')
 fig.suptitle('Train-only pool vs exactly recovered exposure vs frozen measured graph');fig.tight_layout();fig.savefig(OUT/'figures/training_vs_graph_motion_distribution.png',dpi=175);plt.close(fig)
 er=list(csv.DictReader((OUT/'graph_edge_diagnostic.csv').open()));fig,axs=plt.subplots(1,2,figsize=(12,5))
 for quality,color in [('high','#238b45'),('middle','#2171b5'),('low','#cb181d')]:
  rr=[r for r in er if r['kind']=='C' and r['quality']==quality];axs[0].scatter([float(r['observation_reencode_L2']) for r in rr],[float(r['network_equivariance_L2']) for r in rr],s=5,alpha=.25,label=quality,color=color)
 axs[0].set_xscale('log');axs[0].set_yscale('log');axs[0].set_xlabel('Observation-only reencoding residual L2');axs[0].set_ylabel('Network equivariance residual L2');axs[0].legend(title='Frozen observation quality')
 gnames=['quality:high','quality:middle','quality:low','recorded_high_cycle_incident:True'];xx=np.arange(4)
 for f,label,off in [('network_squared_mean','network',-.25),('observation_squared_mean','observation',0),('total_squared_mean','total',.25)]:
  axs[1].bar(xx+off,[s['graph_category_seed_statistics'][g]['C'][f]['mean'] for g in gnames],.25,label=label)
 axs[1].set_yscale('log');axs[1].set_xticks(xx,labels=['high quality','middle quality','low quality','high-cycle incident'],rotation=25);axs[1].set_ylabel('Raw unweighted mean squared latent residual');axs[1].legend();fig.suptitle('Graph decomposition: signed interaction is retained in CSV; not causal fractions');fig.tight_layout();fig.savefig(OUT/'figures/graph_network_observation_decomposition.png',dpi=175);plt.close(fig)
 print('FIGURES_COMPLETE',flush=True)
if __name__=='__main__':main()
