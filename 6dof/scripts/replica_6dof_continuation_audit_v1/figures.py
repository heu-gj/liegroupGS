from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 d=read(OUT/'rank_diagnosis.json');r=read(OUT/'rank_attribution.json');fig,axs=plt.subplots(2,2,figsize=(11,8))
 for row,scene in enumerate(['office_0','office_1']):
  for label,color in [('fresh_seed401','#777777'),('C0_seed401_step100','#2171b5'),('historical_C_seed101_best5000_reference_not_temporal_control','#e6550d')]:
   v=d['scenes'][scene]['val'][label]['covariance'];lam=np.array(v['eigenvalues_descending']);axs[row,0].semilogy(np.arange(1,17),np.maximum(lam/lam.sum(),1e-18),marker='o',ms=3,color=color,label=label.replace('_',' '))
  c=np.array(d['scenes'][scene]['val']['C0_seed401_step100']['covariance']['covariance']);im=axs[row,1].imshow(c,cmap='RdBu_r',vmin=-np.abs(c).max(),vmax=np.abs(c).max());fig.colorbar(im,ax=axs[row,1]);axs[row,1].set_title(scene+' C0 saved100 covariance');axs[row,0].set_title(scene+' validation spectrum');axs[row,0].set_xlabel('Eigenvalue index (descending)');axs[row,0].set_ylabel('Fraction of covariance trace');axs[row,0].grid(alpha=.2);axs[row,0].legend(fontsize=6)
 fig.suptitle('Different checkpoints are references, not a seed401 time-series');fig.tight_layout();fig.savefig(OUT/'figures/covariance_spectra_and_matrices.png',dpi=170);plt.close(fig)
 rows=list(csv.DictReader((OUT/'raw/Jacobian_per_pose.csv').open()));fig,axs=plt.subplots(1,2,figsize=(12,4.5));axis=['rho_x','rho_y','rho_z','phi_x','phi_y','phi_z']
 for scene,color in [('office_0','#2171b5'),('office_1','#e6550d')]:
  rr=[x for x in rows if x['scene']==scene and x['split']=='val'];axs[0].plot(range(6),[np.median([float(x['axis_'+a+'_scaled_norm']) for x in rr]) for a in axis],marker='o',label=scene,color=color);axs[1].hist([float(x['condition_scaled']) for x in rows if x['scene']==scene],bins=15,alpha=.5,label=scene)
 axs[0].set_xticks(range(6),labels=axis,rotation=25);axs[0].set_ylabel('Median latent derivative L2, 50mm / 5deg units');axs[1].set_xlabel('Local scaled Jacobian condition');axs[1].set_ylabel('Number of captured train/val poses');axs[0].legend();axs[1].legend();fig.suptitle('C0 saved100: all 510 captured-pose Jacobians rank6');fig.tight_layout();fig.savefig(OUT/'figures/six_axis_sensitivity_and_condition.png',dpi=170);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(11,4.5));xx=np.arange(2);v=[d['scenes'][s]['val']['C0_seed401_step100'] for s in ['office_0','office_1']]
 axs[0].bar(xx,[a['covariance']['largest_eigen_fraction'] for a in v],label='PC1');axs[0].bar(xx,[a['covariance']['top2_fraction']-a['covariance']['largest_eigen_fraction'] for a in v],bottom=[a['covariance']['largest_eigen_fraction'] for a in v],label='PC2');axs[0].set_ylim(0,1.05);axs[0].set_xticks(xx,labels=['office_0 val','office_1 val']);axs[0].set_ylabel('Fraction of latent variance');axs[0].legend()
 axs[1].bar(xx,[a['within_trajectory_fraction'] for a in v],label='Within trajectory');axs[1].bar(xx,[a['between_trajectory_fraction'] for a in v],bottom=[a['within_trajectory_fraction'] for a in v],label='Between trajectory means');axs[1].set_ylim(0,1.05);axs[1].set_xticks(xx,labels=['office_0 val','office_1 val']);axs[1].set_ylabel('Exact population covariance trace decomposition');axs[1].legend();fig.suptitle('Global covariance energy concentration is not local rank deficiency');fig.tight_layout();fig.savefig(OUT/'figures/rank_energy_attribution.png',dpi=170);plt.close(fig)
 syn=list(csv.DictReader((OUT/'raw/new_six_axis_synthetic_motion.csv').open()));real=list(csv.DictReader((OUT/'raw/real_Replica_trajectory_motion.csv').open()));fig,axs=plt.subplots(1,2,figsize=(12,5));labels=['X_translation','Y_translation','Z_translation','cameraX_rotation','cameraY_rotation','cameraZ_rotation']
 for i,l in enumerate(labels):
  rr=[x for x in syn if x['case']==l];amps=sorted(set(float(x['magnitude_as_named']) for x in rr));means=[np.mean([float(x['feature_RMS']) for x in rr if float(x['magnitude_as_named'])==a]) for a in amps];axs[0].loglog(amps,means,marker='o',label=l)
 axs[0].set_xlabel('Named magnitude: translation metres / rotation degrees');axs[0].set_ylabel('Synthetic encoder/action feature RMS');axs[0].legend(fontsize=7)
 for scene,color in [('office_0','#2171b5'),('office_1','#e6550d')]:
  rr=[x for x in real if x['scene']==scene];steps=sorted(set(int(x['step_from_trajectory_start']) for x in rr));axs[1].plot(steps,[np.mean([float(x['sequential_to_captured_target_feature_RMS']) for x in rr if int(x['step_from_trajectory_start'])==a]) for a in steps],marker='o',label=scene,color=color)
 axs[1].set_xlabel('Consecutive captured trajectory step');axs[1].set_ylabel('Real Replica cumulative encoder closure feature RMS');axs[1].legend();fig.suptitle('Synthetic and captured trajectory evidence are reported separately');fig.tight_layout();fig.savefig(OUT/'figures/synthetic_vs_real_motion.png',dpi=170);plt.close(fig)
 print('FIGURES_COMPLETE',flush=True)
if __name__=='__main__':main()
