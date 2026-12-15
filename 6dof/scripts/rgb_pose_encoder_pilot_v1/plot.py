import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.rgb_pose_encoder_pilot_v1.common import *

def main():
 s=json.loads((OUT/'training_summary.json').read_text());test=json.loads((OUT/'test_pose_summary.json').read_text());colors={'A':'#777777','B':'#d18430','C':'#237da6'};fig,axes=plt.subplots(1,3,figsize=(13,4))
 for kind in ['A','B','C']:
  curve=json.loads((OUT/kind/'validation_curve.json').read_text());xx=[v['step'] for v in curve]
  for ax,key in zip(axes,['common_physical_selection_loss','translation_rmse_m','rotation_geodesic_rmse_deg']):ax.plot(xx,[v[key] for v in curve],label=kind,color=colors[kind]);ax.grid(alpha=.25);ax.set_xlabel('Step');ax.set_ylabel(key)
 axes[0].legend();fig.suptitle('Office0 unseen-validation-trajectory RGB pose prediction; 1 seed');fig.tight_layout();fig.savefig(OUT/'validation_curves.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,key,label in zip(axes,['translation_rmse_m','rotation_geodesic_rmse_deg'],['Translation RMSE (m)','SO(3) geodesic RMSE (deg)']):
  for i,kind in enumerate(['A','B','C']):
   values=[s['methods'][kind]['train_metrics'][key],s['methods'][kind]['validation_metrics'][key],test['methods'][kind]['metrics'][key]];ax.bar(np.arange(3)+(i-1)*.25,values,width=.24,label=kind,color=colors[kind])
  ax.set_xticks(range(3),['train','val trajectories','test trajectories']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
 axes[0].legend();fig.suptitle('Train fit is not unknown-camera test performance');fig.tight_layout();fig.savefig(OUT/'pose_split_comparison.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(6,5));preds=[torch for torch in []]
 for kind in ['A','B','C']:
  rows=[r for r in csv.DictReader((OUT/'per_view_predictions.csv').open()) if r['kind']==kind];ax.scatter([float(v['pred_x_m']) for v in rows],[float(v['pred_z_m']) for v in rows],s=14,label=f'{kind} RGB prediction',color=colors[kind],alpha=.7)
 ax.scatter([float(v['GT_x_m']) for v in rows],[float(v['GT_z_m']) for v in rows],marker='x',label='GT final metrics only',color='black',s=25);ax.set_xlabel('World x (m)');ax.set_ylabel('World z (m)');ax.axis('equal');ax.legend(fontsize=8);ax.set_title('Unknown test camera positions, no alignment');fig.tight_layout();fig.savefig(OUT/'test_positions_xz.png',dpi=160);plt.close(fig);print('FIGURES_SAVED')
if __name__=='__main__':main()
