import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.se3_deeplie_pretrain_v1.common import *

def main():
 cfg=config();colors={'A':'#777777','B':'#d18430','C':'#247da6'};fig,axes=plt.subplots(1,3,figsize=(14,4))
 for ax,seed in zip(axes,cfg['seeds']):
  for k in ['A','B','C']:
   p=OUT/f'seed{seed}'/k;v=json.loads((p/'validation_curve.json').read_text());ax.semilogy([r['step'] for r in v],[r['selection_loss'] for r in v],label=k,color=colors[k]);s=json.loads((p/'summary.json').read_text());ax.scatter([s['selected_step']],[s['best_validation_selection_loss']],color=colors[k],s=20)
  ax.set_xlabel('Step');ax.set_title(f'Seed {seed}');ax.grid(alpha=.2);ax.set_ylabel('Common validation pose reconstruction loss')
 axes[0].legend();fig.tight_layout();fig.savefig(OUT/'validation_convergence.png',dpi=160);plt.close(fig)
 st=json.loads((OUT/'seed_statistics.json').read_text());per=st['per_scale']['test'];fig,axes=plt.subplots(1,4,figsize=(15,3.8))
 for ax,(source,scales) in zip(axes,per.items()):
  for k in ['B','C']:
   xx=np.arange(3);yy=[scales[s][k]['calibrated_relative_motion_error']['mean'] for s in ['small','medium','large']];sd=[scales[s][k]['calibrated_relative_motion_error']['sample_std_ddof1'] for s in ['small','medium','large']];ax.errorbar(xx,yy,yerr=sd,label=k,color=colors[k],marker='o',capsize=3)
  ax.set_xticks(range(3),['small','medium','large']);ax.set_title(source.replace('synthetic_','synthetic\n'));ax.grid(alpha=.2);ax.set_ylabel('Test calibrated relative motion error')
 axes[0].legend();fig.suptitle('All scales and sources; scene-macro mean ± sample SD across 3 seeds',fontsize=10);fig.tight_layout();fig.savefig(OUT/'all_scale_motion_comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(9,4));macro=st['metrics']['test']['scene_macro']
 for ax,key,scale,label in zip(axes,['decoder_translation_rmse_m','decoder_rotation_rmse_deg'],[1000,1],['Numeric-pose decoder translation RMSE (mm)','Numeric-pose decoder rotation RMSE (deg)']):
  for i,k in enumerate(['A','B','C']):
   v=macro[k][key];ax.bar(i,v['mean']*scale,color=colors[k],alpha=.8);ax.scatter(np.array([-.09,0,.09])+i,np.array(v['values'])*scale,color='black',s=18)
  ax.set_xticks(range(3),['A physical','B ordinary','C Lie']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
 fig.suptitle('Heldout trajectories of trained scenes; not RGB pose estimation',fontsize=10);fig.tight_layout();fig.savefig(OUT/'test_pose_readout_comparison.png',dpi=160);plt.close(fig);print('PLOTS_SAVED')
if __name__=='__main__':main()
