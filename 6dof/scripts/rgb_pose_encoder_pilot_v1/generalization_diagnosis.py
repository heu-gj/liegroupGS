"""Train/val-only support/readout diagnostics, no parameter or selection changes."""
import json,math
import numpy as np,torch
from src.cameras.se3 import rotation_geodesic
from src.rgb_pose_encoder_pilot_v1.common import *
from src.rgb_pose_encoder_pilot_v1.data import *
from src.rgb_pose_encoder_pilot_v1.model import *
from src.rgb_pose_encoder_pilot_v1.evaluation import *

def summary(v):
 v=np.asarray(v);return {'mean':float(v.mean()),'median':float(np.median(v)),'min':float(v.min()),'max':float(v.max())}
def main():
 torch.set_num_threads(4);tr,ids=load_rgb('train','cpu');va,valids=load_rgb('val','cpu');T=load_poses('train','cpu');V=load_poses('val','cpu');tinytr=torch.nn.functional.interpolate(tr,size=(12,16),mode='area').flatten(1);tinyva=torch.nn.functional.interpolate(va,size=(12,16),mode='area').flatten(1);nn=torch.cdist(tinyva,tinytr).argmin(-1);nearestT=T[nn];lookup=metrics(nearestT,V);posdist=torch.cdist(V[:,:3,3],T[:,:3,3]);angles=rotation_geodesic(V[:,None,:3,:3],T[None,:,:3,:3])*180/math.pi;scale=torch.load(OUT/'train_only_statistics.pt',weights_only=False)['scale'];nearest_pose=(posdist/scale).square()+(angles*math.pi/180).square();report={'scope':'train/val-only posthoc diagnosis; no fitting, sample generation, hyperparameter or checkpoint changes','coarse_RGB_16x12_nearest_train_pose_diagnostic':lookup,'coarse_RGB_NN_frame_pairs':[{'val_frame_id':vid,'train_NN_frame_id':ids[int(n)]} for vid,n in zip(valids,nn)],'val_to_nearest_train_position_distance_m':summary(posdist.min(-1).values.numpy()),'val_to_nearest_train_rotation_geodesic_deg':summary(angles.min(-1).values.numpy()),'nearest_train_combined_physical_pose_loss':summary(nearest_pose.min(-1).values.numpy()),'RGB_nearest_neighbor_is_not_additional_competitor':'Posthoc train/val support diagnostic, not tuned or used in test inference','methods':{}}
 for kind in ['B','C']:
  m,p=load_checkpoint(OUT/kind/'best.pt','cpu');before=digest(m.teacher);pred,y=infer(m,va);target=m.latent_targets(V)
  with torch.no_grad():ideal=m.teacher.reconstruct_pose(m.teacher(V));latent_error=(y-target).square().mean(0)
  report['methods'][kind]={'val_predicted_normalized_latent_MSE':float(latent_error.mean()),'per_coordinate_MSE':latent_error.tolist(),'val_actual_RGB_pose':metrics(pred,V),'val_GT_numeric_pose_teacher_decoder':metrics(ideal,V),'teacher_unchanged':before==digest(m.teacher),'interpretation':'small numeric teacher/decoder residual versus large RGB heldout error rules out numerical decoder floor as sufficient explanation; does not isolate RGB support vs architecture vs optimization'}
 write_json(OUT/'generalization_diagnosis.json',report);print('TRAIN_VAL_GENERALIZATION_DIAGNOSIS_SAVED')
if __name__=='__main__':main()
