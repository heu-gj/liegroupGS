from common import *
from collections import Counter,defaultdict
from scipy.spatial.transform import Rotation

def discover():
    candidates=[];transforms=[];symlinks=[];named_dirs=[]
    for folder,dirs,names in os.walk(ROOT,followlinks=False):
        dirs[:]=[n for n in dirs if Path(folder,n).resolve() not in NEW_REAL]
        p=Path(folder)
        if any(w in p.name.lower() for w in ['replica','office']):named_dirs.append(str(p))
        for n in dirs+names:
            q=p/n
            if q.is_symlink():symlinks.append(dict(path=str(q),target=os.readlink(q),resolved=str(q.resolve())))
        for n in names:
            if n=='transforms.json' or (n.startswith('transforms_') and n.endswith('.json')):
                q=p/n
                try:
                    d=read(q)
                    if 'replica' in str(q).lower() or str(d.get('scene_id','')).startswith(('office','room','apartment')):
                        frames=d.get('frames',[]);transforms.append(dict(path=str(q),sha256=sha(q),scene_id=d.get('scene_id'),frame_count=len(frames),top_keys=list(d),frame_keys=list(frames[0]) if frames else [],RGB_fields=sum('rgb' in f for f in frames),Depth_fields=sum('depth' in f for f in frames)))
                except Exception as e:candidates.append(dict(path=str(q),error=repr(e)))
    external=[]
    for p in sorted(EXTERNAL.iterdir()):
        if not p.is_dir():continue
        counts=Counter();filebytes=0;files=[]
        for folder,dirs,names in os.walk(p,followlinks=False):
            for n in names:
                q=Path(folder,n);counts[q.suffix.lower()]+=1;filebytes+=q.stat().st_size
                if q.suffix.lower() in ['.json','.txt','.csv','.yaml']:files.append(str(q))
        external.append(dict(path=str(p),file_suffix_counts=dict(counts),bytes=filebytes,metadata_or_trajectory_candidates=files,RGBD_sequence_present=any(s in counts for s in ['.png','.jpg','.npy','.exr','.tiff']),note='source scene assets; texture files are not per-camera RGB observations'))
    return dict(project_dataset_manifests=transforms,project_named_Replica_office_dirs=named_dirs,project_symlinks=symlinks,external_replica_root=str(EXTERNAL),external_scenes=external,metadata_parse_errors=candidates)

def audit_capture(path,full=True):
    d=read(path/'transforms.json');frames=d['frames'];rows=[];allrgb=[];depths=[];mismatch=[];K=np.array(d['K']);shapes=Counter();hashr=defaultdict(list);hashd=defaultdict(list)
    for f in frames:
        rgbpath=path/f['rgb'];dpath=path/f['depth'];im=np.array(Image.open(rgbpath).convert('RGB'));dep=np.load(dpath,allow_pickle=False)
        rh,dh=sha(rgbpath),sha(dpath);hashr[rh].append(f['frame_id']);hashd[dh].append(f['frame_id'])
        if rh!=f.get('rgb_sha256') or dh!=f.get('depth_sha256'):mismatch.append(f['frame_id'])
        assert dep.shape==im.shape[:2];shapes[str((im.shape,dep.shape))]+=1
        valid=np.isfinite(dep)&(dep>.15)&(dep<20);narrow=np.isfinite(dep)&(dep>.2)&(dep<8.)
        rows.append(dict(frame_id=f['frame_id'],trajectory_id=f['trajectory_id'],split=f['split'],rgb=str(rgbpath),depth=str(dpath),rgb_sha256=rh,depth_sha256=dh,
          image_shape=list(im.shape),depth_shape=list(dep.shape),depth_dtype=str(dep.dtype),finite_depth_ratio=float(np.isfinite(dep).mean()),positive_depth_ratio=float((np.isfinite(dep)&(dep>0)).mean()),valid_depth_ratio_capture_015_20=float(valid.mean()),valid_depth_ratio_RGBD_02_8=float(narrow.mean()),
          depth_min_m=float(dep[np.isfinite(dep)].min()),depth_max_m=float(dep[np.isfinite(dep)].max()),RGB_std=float(im.std()),timestamp_fields={k:v for k,v in f.items() if 'time' in k.lower()}))
        if full:allrgb.append(im);depths.append(dep)
    T=np.array([f['T_c2w'] for f in frames]);W=np.array([f['T_w2c'] for f in frames]);GL=np.array([f['T_c2w_habitat_opengl'] for f in frames]);R=T[:,:3,:3]
    result=dict(path=str(path),manifest=str(path/'transforms.json'),manifest_sha256=sha(path/'transforms.json'),scene=d['scene_id'],metadata=d,
      image_files=len(list((path/'rgb').glob('*'))),depth_files=len(list((path/'depth').glob('*'))),pose_entries=len(frames),shape_counts=dict(shapes),image_pose_ID_unique=len(set(f['frame_id'] for f in frames))==len(frames),
      trajectory_counts=dict(Counter(f['trajectory_id'] for f in frames)),split_counts=dict(Counter(f['split'] for f in frames)),hash_mismatch_ids=mismatch,
      exact_RGB_duplicates=[v for v in hashr.values() if len(v)>1],exact_depth_duplicates=[v for v in hashd.values() if len(v)>1],
      valid_depth_015_20=stats([r['valid_depth_ratio_capture_015_20'] for r in rows]),valid_depth_RGBD_02_8=stats([r['valid_depth_ratio_RGBD_02_8'] for r in rows]),
      pose_finite=bool(np.isfinite(T).all()),rotation_orthogonality_max=float(np.max(np.abs(R.transpose(0,2,1)@R-np.eye(3)))),rotation_det=stats(np.linalg.det(R)),homogeneous_row_max_error=float(np.max(np.abs(T[:,3]-[0,0,0,1]))),
      c2w_w2c_inverse_max_error=float(np.max(np.abs(T@W-np.eye(4)))),GL_CV_conversion_max_error=float(np.max(np.abs(GL@np.diag([1,-1,-1,1])-T))),
      K=K.tolist(),intrinsic_shape_consistent=all(r['image_shape'][:2]==[d['height'],d['width']] for r in rows),K_principal_point_matches_half_resolution=bool(np.allclose(K[:2,2],[d['width']/2,d['height']/2])),hfov_deg=float(2*np.arctan(d['width']/2/K[0,0])*180/np.pi),
      timestamps_present=any(r['timestamp_fields'] for r in rows),timestamp_conclusion='not_available: frame_id/trajectory_frame are ordinal indices, no sensor acquisition timestamps or measured FPS',frames=rows)
    return result,T,allrgb,depths

def poses(meta,T):
    fs=meta['frames'];R=T[:,:3,:3];P=T[:,:3,3];gl=R@np.diag([1,-1,-1]);pitch=np.arcsin(np.clip(-gl[:,1,2],-1,1));yaw=np.arctan2(gl[:,0,2],gl[:,2,2]);roll=np.arctan2(gl[:,1,0],gl[:,1,1]);angles=np.rad2deg(np.stack((roll,pitch,yaw),-1));saved=np.array([f['capture_roll_pitch_yaw_deg'] for f in fs]);angleerr=np.mod(angles-saved+180,360)-180
    eulerzyx=Rotation.from_matrix(R).as_euler('ZYX',degrees=True)
    ti=defaultdict(list)
    for i,f in enumerate(fs):ti[f['trajectory_id']].append(i)
    trajectory=[];adj=[];xx=[]
    for name,inds in sorted(ti.items()):
        inds=sorted(inds,key=lambda i:fs[i]['trajectory_frame']);TT=torch.tensor(T[inds]);H=inverse(TT[:-1])@TT[1:];tw=se3_log(H);angle=torch.linalg.norm(tw[:,:3],dim=-1).numpy()*180/np.pi;delta=P[inds][1:]-P[inds][:-1];length=np.linalg.norm(delta,axis=-1)
        endpoint=inverse(TT[0])@TT[-1];rotend=float(se3_log(endpoint)[:3].norm()*180/math.pi);distend=float(endpoint[:3,3].norm())
        trajectory.append(dict(trajectory_id=name,split=fs[inds[0]]['split'],frame_ids=[fs[i]['frame_id'] for i in inds],path_length_m=float(length.sum()),endpoint_distance_m=distend,endpoint_rotation_deg=rotend,closed_under_01m_10deg=distend<=.1 and rotend<=10,
          XYZ_min=P[inds].min(0),XYZ_max=P[inds].max(0),capture_RPY_min_deg=angles[inds].min(0),capture_RPY_max_deg=angles[inds].max(0)))
        for k in range(len(inds)-1):
            adj.append(dict(trajectory_id=name,from_id=fs[inds[k]]['frame_id'],to_id=fs[inds[k+1]]['frame_id'],translation_distance_m=length[k],rotation_geodesic_deg=angle[k],world_translation_delta=delta[k].tolist(),right_local_twist_omega_v=tw[k].tolist()))
        xx.extend(tw.numpy())
    # Pairwise physical distances, no assumed temporal adjacency across trajectory boundaries.
    delta=P[:,None]-P[None,:];td=np.linalg.norm(delta,axis=-1);rr=torch.tensor(R).transpose(-1,-2)[:,None]@torch.tensor(R)[None,:];rd=torch.linalg.norm(so3_log(rr),dim=-1).numpy()*180/np.pi
    pairs=[];nearcounts={};duplicate=[]
    for a,b in itertools.combinations(range(len(fs)),2):
        if td[a,b]<1e-8 and rd[a,b]<1e-6:duplicate.append([fs[a]['frame_id'],fs[b]['frame_id']])
        cross=fs[a]['trajectory_id']!=fs[b]['trajectory_id'];split=fs[a]['split']!=fs[b]['split']
        if cross and td[a,b]<.25 and rd[a,b]<15:pairs.append(dict(id_a=fs[a]['frame_id'],id_b=fs[b]['frame_id'],trajectory_a=fs[a]['trajectory_id'],trajectory_b=fs[b]['trajectory_id'],split_a=fs[a]['split'],split_b=fs[b]['split'],translation_m=td[a,b],rotation_deg=rd[a,b],cross_split=split))
    for dist,ang in [(.05,5),(.1,10),(.25,15)]:
        ix=[(a,b) for a,b in itertools.combinations(range(len(fs)),2) if fs[a]['trajectory_id']!=fs[b]['trajectory_id'] and td[a,b]<=dist and rd[a,b]<=ang]
        nearcounts[f'{dist}m_{ang}deg']=dict(cross_trajectory_pairs=len(ix),cross_split_pairs=sum(fs[a]['split']!=fs[b]['split'] for a,b in ix))
    tw=np.array(xx);S=np.array([math.radians(5)]*3+[.05]*3);world_std=P.std(0);pcenter=P-P.mean(0)
    rays=R[:,:,2];elevation=np.rad2deg(np.arcsin(np.clip(rays[:,1],-1,1)));azimuth=np.rad2deg(np.arctan2(rays[:,0],rays[:,2]));moment=rays.T@rays/len(rays)
    # Relative angular directions in the *body frame*, reported separately from world capture angle ranges.
    nz=np.linalg.norm(tw[:,:3],axis=-1)>1e-12;axes=tw[nz,:3]/np.linalg.norm(tw[nz,:3],axis=-1,keepdims=True)
    return dict(scene='office_0',N=len(T),trajectory_count=len(ti),XYZ={a:stats(P[:,k]) for k,a in enumerate('XYZ')},XYZ_range_m=(P.max(0)-P.min(0)).tolist(),XYZ_std_ratio_to_max=(world_std/world_std.max()).tolist(),position_centered_spectrum=spectral(pcenter),
      capture_rotation_convention='R_GL=Ry(yaw about world Y) Rx(pitch about X) Rz(roll about Z); T_cv=T_GL diag(1,-1,-1,1). Capture angles derived from actual matrices.',
      capture_roll_pitch_yaw_deg={a:stats(angles[:,k]) for k,a in enumerate(['roll_Z','pitch_X','yaw_Y'])},capture_angle_recovery_max_error_deg=float(np.max(np.abs(angleerr))),
      standard_ZYX_CV_euler_deg={a:stats(eulerzyx[:,k]) for k,a in enumerate(['yaw_Z','pitch_Y','roll_X'])},standard_euler_warning='Euler decomposition of OpenCV matrix includes fixed axis flip and branch wrap; not used to claim physical coverage or for optimization',
      adjacent_translation_m=stats([r['translation_distance_m'] for r in adj]),adjacent_rotation_deg=stats([r['rotation_geodesic_deg'] for r in adj]),
      adjacent_world_translation_axis_rms={a:stats(tw0)['rms'] for a,tw0 in zip('XYZ',np.array([r['world_translation_delta'] for r in adj]).T)},
      adjacent_body_twist_axis={a:stats(tw[:,k]) for k,a in enumerate(['omega_x_rad','omega_y_rad','omega_z_rad','v_x_m','v_y_m','v_z_m'])},
      adjacent_twist_normalized_scale_omega_v=S.tolist(),adjacent_twist_normalized_spectrum=spectral((tw/S)-(tw/S).mean(0)),
      angular_axis_second_moment_body=(axes.T@axes/len(axes)).tolist(),facing_elevation_deg=stats(elevation),facing_azimuth_deg=stats(azimuth),facing_world_second_moment=moment.tolist(),facing_moment_eigenvalues=np.linalg.eigvalsh(moment).tolist(),
      duplicate_pose_pairs=duplicate,anomalous_pose_ids=[fs[i]['frame_id'] for i in range(len(T)) if not np.isfinite(T[i]).all() or abs(np.linalg.det(R[i])-1)>1e-6],
      trajectory_stats=trajectory,adjacent_steps=adj,cross_trajectory_near_pose_thresholds=nearcounts,cross_trajectory_near_pairs=pairs,
      spatial_cell_coverage={str(cell):len(np.unique(np.floor(P/cell).astype(int),axis=0)) for cell in [.1,.25,.5,1.]},
      closed_endpoint_trajectory_count=sum(r['closed_under_01m_10deg'] for r in trajectory),physical_motion_support='numerical 6D support is not a guarantee of sufficient broad-axis, volumetric or SO3 coverage'),td,rd

def depth_reprojection(T,depths,meta):
    K=np.array(meta['K']);Ki=np.linalg.inv(K);H,W=depths[0].shape;yy,xx=np.mgrid[0:H:2,0:W:2];pix=np.stack((xx.ravel()+.5,yy.ravel()+.5,np.ones(xx.size)),-1);ray=pix@Ki.T;rows=[]
    index=defaultdict(list)
    for i,f in enumerate(meta['frames']):index[f['trajectory_id']].append(i)
    for inds in index.values():
        inds=sorted(inds,key=lambda i:meta['frames'][i]['trajectory_frame'])
        for i,j in zip(inds[:-1],inds[1:]):
            for a,b in [(i,j),(j,i)]:
                z=depths[a][yy.ravel(),xx.ravel()];p=ray*z[:,None];C=np.linalg.inv(T[b])@T[a];q=p@C[:3,:3].T+C[:3,3];h=q@K.T;uv=h[:,:2]/h[:,2,None]-.5
                valid=np.isfinite(z)&(z>.15)&(z<20)&(q[:,2]>.15)&np.isfinite(uv).all(-1);u=np.rint(np.nan_to_num(uv[:,0],nan=-10)).astype(int);v=np.rint(np.nan_to_num(uv[:,1],nan=-10)).astype(int);inside=valid&(u>=0)&(u<W)&(v>=0)&(v<H);ix=np.flatnonzero(inside)
                target=depths[b][v[ix],u[ix]];good=np.isfinite(target)&(target>.15)&(target<20);ix=ix[good];target=target[good];err=np.abs(q[ix,2]-target);threshold=np.maximum(.02,.01*target);consistent=err<threshold
                # Non-occluded points: a nearer target surface explains occlusion; count separately.
                visible=q[ix,2]<=target+threshold
                rows.append(dict(from_id=meta['frames'][a]['frame_id'],to_id=meta['frames'][b]['frame_id'],sampled_points=len(z),projected_inside_valid_depth=len(ix),projectable_fraction=len(ix)/len(z),depth_consistency_fraction=float(np.mean(consistent)) if len(ix) else None,
                   unoccluded_fraction=float(np.mean(visible)) if len(ix) else None,unoccluded_consistency_fraction=float(np.mean(consistent[visible])) if visible.any() else None,
                   absolute_z_error_m=stats(err),unoccluded_z_error_m=stats(err[visible]),method='sparse step2 backproject pixel+.5; stored GT pose project; nearest depth; visibility threshold max(.02m,.01z)',
                   GT_used_for_data_alignment_audit=True,used_as_new_training_observation=False))
    return dict(pairs=len(rows),projectable_fraction=stats([r['projectable_fraction'] for r in rows]),all_projectable_depth_consistency=stats([r['depth_consistency_fraction'] for r in rows if r['depth_consistency_fraction'] is not None]),unoccluded_depth_consistency=stats([r['unoccluded_consistency_fraction'] for r in rows if r['unoccluded_consistency_fraction'] is not None]),
       limitations='This checks cross-view depth/pose/K consistency on saved data, not a calibrated RGB-depth extrinsic estimate. Same-pixel RGB alignment also supported by co-located sensor definitions; subpixel calibration and mesh re-render not_run.',records=rows)

def main():
    setup();assert read(OUT/'historical_precheck.json')['passed'];disc=discover();write('dataset_discovery.json',disc)
    datasets=[]
    for p in [ROOT/'6dof/data/processed/replica_office0_6dof_v1',DATA]:
        a,T,rgb,dep=audit_capture(p,full=p==DATA);datasets.append(a)
        if p==DATA:
            pose,td,rd=poses(a['metadata'],T);write('pose_distribution.json',pose);np.savez_compressed(OUT/'pose_pairwise_distances.npz',translation_m=td,rotation_deg=rd)
            alignment=depth_reprojection(T,dep,a['metadata']);write('depth_alignment_audit.json',alignment)
            csvwrite('office0_frame_audit.csv',a['frames']);csvwrite('office0_trajectory_audit.csv',pose['trajectory_stats'])
    report=dict(discovery='dataset_discovery.json',active_dataset=str(DATA),source_replica_assets=str(EXTERNAL/'office_0'),dataset_kind='Habitat-Sim generated RGB-D capture from Replica assets, not a downloaded prerecorded Replica camera sequence',
      captures=datasets,v1_status='rejected capture retained; do not use for experiments',v2_status='historically accepted, independently audited here',alignment_summary={k:v for k,v in alignment.items() if k!='records'},
      all_history_read_only=True,training=False,GPU=False)
    write('replica_data_audit.json',report);print('DATA AUDIT COMPLETE',len(T),'office0 poses',pose['XYZ_range_m'],pose['adjacent_twist_normalized_spectrum'],flush=True)
if __name__=='__main__':main()
