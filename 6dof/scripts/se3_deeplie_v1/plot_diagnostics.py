import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.se3_deeplie_v1.utils import OUT

def main():
 d=json.loads((OUT/'baseline_translation_diagnosis.json').read_text());fig,axes=plt.subplots(2,3,figsize=(13,7));curves=[('Frozen E0, pose only',d['curve'],'active_pose_steps'),('Original joint E2',[v for v in d['joint_E2_readonly_checkpoint_curve'] if v['original_step']>=600],'active_pose_steps')];spec=[('translation_rmse_m','Translation RMSE (mm)',1000),('rotation_geodesic_rmse_deg','Rotation geodesic RMSE (deg)',1),('train_photometric_loss','Mean TRAIN photometric loss',1),('x','World x RMSE (mm)',1000),('y','World y RMSE (mm)',1000),('z','World z RMSE (mm)',1000)]
 for ax,(key,label,scale) in zip(axes.flat,spec):
  for name,curve,stepkey in curves:
   x=[c[stepkey] for c in curve];y=[(c['world'][key]['rmse_m'] if key in 'xyz' else c[key])*scale for c in curve];ax.plot(x,y,label=name,linewidth=1.6)
  ax.set_xlabel('Active pose updates (original step - 600)');ax.set_ylabel(label);ax.grid(alpha=.25)
 axes[0,0].legend(fontsize=8);fig.suptitle('TRAIN-only mechanism diagnosis; frozen E0 is GT-camera-trained, not a fair no-GT baseline',fontsize=10);fig.tight_layout();fig.savefig(OUT/'baseline_translation_diagnosis.png',dpi=160);plt.close(fig)
 c=json.loads((OUT/'representation_comparison.json').read_text());fig,axes=plt.subplots(1,3,figsize=(12,4));colors={'A':'#777777','B':'#e18b31','C':'#267fa7'}
 for j,(field,label) in enumerate([('readout_translation_rmse_m','Validation numerical-pose readout T RMSE (m)'),('readout_rotation_geodesic_rmse_deg','Validation numerical-pose readout R RMSE (deg)'),('train_calibrated_local_relative_motion_error','Validation calibrated local motion error')]):
  ax=axes[j]
  for i,kind in enumerate(['A','B','C']):
   if j==2 and kind=='A':continue
   vs=c['two_seed_statistics'][kind][field]['values'];ax.bar(i,np.mean(vs),color=colors[kind],alpha=.8);ax.scatter([i-.05,i+.05],vs,color='black',s=18)
  ax.set_xticks(range(3),['A physical','B ordinary','C Lie']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.25)
 fig.suptitle('Two fixed 600-step pose-only smoke seeds; A has an analytic exact encoding',fontsize=10);fig.tight_layout();fig.savefig(OUT/'representation_comparison.png',dpi=160);plt.close(fig)
 motion=json.loads((OUT/'se3_motion_distribution.json').read_text());h=motion['train']['same_trajectory_pairs']['joint_histogram'];fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(np.array(h['counts']).T,origin='lower',aspect='auto',cmap='viridis');ax.set_xticks(range(len(h['translation_edges_m'])-1),[f'{a:g}-{b:g}' for a,b in zip(h['translation_edges_m'][:-1],h['translation_edges_m'][1:])],rotation=25);ax.set_yticks(range(len(h['rotation_edges_deg'])-1),[f'{a:g}-{b:g}' for a,b in zip(h['rotation_edges_deg'][:-1],h['rotation_edges_deg'][1:])]);ax.set_xlabel('World displacement (m)');ax.set_ylabel('SO(3) geodesic angle (deg)');ax.set_title('Observed TRAIN same-trajectory directed pairs');fig.colorbar(im,ax=ax,label='Pair count');fig.tight_layout();fig.savefig(OUT/'se3_motion_distribution.png',dpi=160);plt.close(fig);print('FIGURES_SAVED')
if __name__=='__main__':main()
