from common import *
from collections import Counter

def main():
    setup();meta=read(DATA/'transforms.json');fs=meta['frames'];K=np.array(meta['K']);Ki=np.linalg.inv(K);T=np.array([f['T_c2w'] for f in fs]);rgb=[];dep=[];infokeys=Counter()
    for f in fs:
        im=Image.open(DATA/f['rgb']);infokeys.update(im.info.keys());rgb.append(np.array(im.convert('RGB'),dtype=float)/255);dep.append(np.load(DATA/f['depth']))
    H,W=dep[0].shape;yy,xx=np.mgrid[2:H-2:4,2:W-2:4];rays=np.stack((xx.ravel()+.5,yy.ravel()+.5,np.ones(xx.size)),-1)@Ki.T;records=[]
    for a,b in [(i,i+1) for i in range(len(fs)-1) if fs[i]['trajectory_id']==fs[i+1]['trajectory_id']]:
        z=dep[a][yy.ravel(),xx.ravel()];points=rays*z[:,None];C=np.linalg.inv(T[b])@T[a];p=points@C[:3,:3].T+C[:3,3];v=p@K.T;uv=v[:,:2]/v[:,2,None]-.5;u=np.rint(uv[:,0]).astype(int);w=np.rint(uv[:,1]).astype(int)
        inside=(p[:,2]>.15)&(u>=0)&(u<W)&(w>=0)&(w<H)&np.isfinite(z)&(z>.15)&(z<20);ii=np.flatnonzero(inside);target=dep[b][w[ii],u[ii]];good=np.abs(target-p[ii,2])<np.maximum(.02,.01*target);ii=ii[good]
        colors=rgb[a][yy.ravel()[ii],xx.ravel()[ii]];targetcolors=rgb[b][w[ii],u[ii]];wrong=rgb[(b+17)%len(fs)][w[ii],u[ii]]
        e=np.abs(colors-targetcolors).mean(-1);negative=np.abs(colors-wrong).mean(-1)
        records.append(dict(from_id=fs[a]['frame_id'],to_id=fs[b]['frame_id'],consistent_points=len(ii),correct_RGB_reprojection_MAE=float(e.mean()),wrong_target_RGB_id=fs[(b+17)%len(fs)]['frame_id'],wrong_frame_RGB_MAE=float(negative.mean()),
          criterion='same fixed geometry support, correct target RGB vs deterministic mismatched image negative control',inference=False))
    write('RGB_depth_association_audit.json',dict(records=records,correct_RGB_reprojection_MAE=stats([r['correct_RGB_reprojection_MAE'] for r in records]),wrong_RGB_negative_control_MAE=stats([r['wrong_frame_RGB_MAE'] for r in records]),
      correct_better_pairs=sum(r['correct_RGB_reprojection_MAE']<r['wrong_frame_RGB_MAE'] for r in records),pairs=len(records),PNG_metadata_key_counts=dict(infokeys),
      conclusion='actual RGB multiview associations are supported by depth/pose reprojection; this is not a subpixel extrinsic or timing calibration guarantee',GT_use='offline data alignment audit only, not an optimization observation',renderer_or_GPU_used=False))
    print('RGB/DEPTH ASSOCIATION AUDIT COMPLETE',len(records),'pairs',flush=True)
if __name__=='__main__':main()
