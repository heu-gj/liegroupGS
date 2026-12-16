import os
import platform
import subprocess
from collections import Counter

from common import *


REQUIRED = [
    SIX/'configs/replica_6dof_baseline.yaml',
    SIX/'data/manifests/replica_office0_6dof_v2.json',
    SIX/'docs/coordinate_conventions.md', SIX/'docs/evaluation_protocol.md',
    SIX/'src/data/replica_dataset.py', SIX/'src/cameras/se3.py',
    SIX/'results/replica_6dof_baseline_v1.md',
    SIX/'results/step4C4B4_metric_equivariance_pcgrad_pilot/diagnosis.md',
]


def main():
    if OUT.exists():
        raise RuntimeError(f'refusing to overwrite {OUT}')
    for p in REQUIRED:
        if not p.is_file():
            raise FileNotFoundError(p)
    OUT.mkdir(parents=True)
    (OUT/'figures').mkdir()
    (OUT/'observations').mkdir()
    meta_path = DATA/'transforms.json'
    manifest = read_json(SIX/'data/manifests/replica_office0_6dof_v2.json')
    actual_transform_sha = sha256(meta_path)
    if actual_transform_sha != manifest['sha256']:
        raise RuntimeError('transforms.json manifest hash mismatch')
    meta = read_json(meta_path)
    counts = Counter(f['split'] for f in meta['frames'])
    if counts != {'train': 210, 'val': 45, 'test': 45}:
        raise RuntimeError(f'unexpected split counts {counts}')
    selected = [f for f in meta['frames'] if f['split'] in ('train', 'val')]
    # The estimator input deliberately excludes every pose field and every test frame.
    stripped = {
        'dataset': 'Replica office_0 v2', 'K': meta['K'], 'width': meta['width'],
        'height': meta['height'], 'pose_fields_included': False, 'test_frames_included': False,
        'frames': [{k: f[k] for k in ('frame_id','trajectory_id','trajectory_frame','split','rgb','depth','rgb_sha256','depth_sha256')} for f in selected]
    }
    write_json(OUT/'estimator_input_train_val_rgbd_only.json', stripped)
    protocol = {
        'name': 'rgbd_se3_pose_graph_pilot_v1', 'git_base': 'b4c7beb0a2243dfe026cfd6e25ff11d5b08ce09b',
        'scene': 'office_0', 'dataset_version': meta['version'], 'splits': ['train','val'],
        'test_access': 'forbidden', 'execution': {'device':'CPU','threads':2,'GPU':False},
        'coordinates': {'pose':'T_c2w','camera_axes':'+X right,+Y down,+Z forward','world':'+Y up','column_vectors':True,
                        'twist':'[rho_x,rho_y,rho_z,phi_x,phi_y,phi_z] m/rad','update':'T @ Exp(xi)',
                        'observation':'Z_ij = inverse(T_i) @ T_j maps camera-j coordinates to camera-i coordinates'},
        'pairs': {'within_trajectory_only':True,'offsets':[1,2,3]},
        'ORB': {'nfeatures':1500,'scaleFactor':1.2,'nlevels':8,'edgeThreshold':15,'firstLevel':0,
                'WTA_K':2,'scoreType':'HARRIS_SCORE','patchSize':31,'fastThreshold':10,
                'matching':'mutual bidirectional Lowe ratio','ratio':0.75,'distance':'Hamming'},
        'depth': {'range_m':[0.15,20.0],'sample':'nearest rounded keypoint pixel','pixel_center':'u+0.5,v+0.5','type':'camera-forward Z'},
        'PnP': {'method':'solvePnPRansac SOLVEPNP_EPNP then iterative inlier refinement','reprojection_threshold_px':2.0,
                'minimum_inliers':15,'minimum_inlier_ratio':0.25,'iterations':2000,'confidence':0.999},
        'ICP': {'enabled':False,'reason':'Open3D unavailable; no installation permitted'},
        'edge_weight': {'type':'uniform','value':1.0,'GT_used':False},
        'chain': {'edges':'accepted offset=1 only','anchor':'X_0=I','GT_initialization':False},
        'pose_graph': {'edges':'accepted offsets=1,2,3','initialization':'chain','optimizer':'scipy.optimize.least_squares',
                       'right_local':'X_initial @ Exp(delta)','translation_scale_m':0.05,
                       'rotation_scale_deg':5.0,'loss':'Huber','f_scale':1.0,'jacobian':'2-point',
                       'max_nfev':500,'anchor':'first frame fixed'},
        'acceptance': {'validation_offset1_edge_rate_min':0.80,'pose_graph_one_metric_gain_min_fraction':0.05,
                       'other_metric_max_degradation_fraction':0.02},
        'evaluation_alignment':'first GT frame only: T_pred_world = T_gt_0 @ X; no multipoint/scale alignment',
        'GT_policy':'not loaded by estimator; evaluation starts only after observation manifest is frozen',
        'no_training_no_3DGS_no_DeepLie':True
    }
    write_json(OUT/'protocol_lock.json', protocol)
    file_rows=[]
    bad=[]
    for f in stripped['frames']:
        for typ in ('rgb','depth'):
            p=DATA/f[typ]; got=sha256(p); expected=f[f'{typ}_sha256']; ok=got==expected
            file_rows.append({'split':f['split'],'frame_id':f['frame_id'],'kind':typ,'path':str(p.relative_to(ROOT)),'sha256':got,'expected_sha256':expected,'match':ok})
            if not ok: bad.append(str(p))
    if bad:
        raise RuntimeError(f'RGB-D hash mismatch: {bad[:3]}')
    sources={str(p.relative_to(ROOT)):sha256(p) for p in REQUIRED}
    sources[str(meta_path.relative_to(ROOT))]=actual_transform_sha
    sources[str(OUT.relative_to(ROOT)/'estimator_input_train_val_rgbd_only.json')]=sha256(OUT/'estimator_input_train_val_rgbd_only.json')
    sources[str(OUT.relative_to(ROOT)/'protocol_lock.json')]=sha256(OUT/'protocol_lock.json')
    write_json(OUT/'source_hashes.json', {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                                         'sources':sources,'train_val_rgbd_files':file_rows})
    trajectories={s:sorted(set(f['trajectory_id'] for f in stripped['frames'] if f['split']==s)) for s in ('train','val')}
    audit={'dataset':'Replica','scene':'office_0','version':meta['version'],'transforms_sha256':actual_transform_sha,
           'manifest_hash_match':True,'counts':dict(counts),'used_counts':{'train':210,'val':45},
           'used_trajectories':trajectories,'used_trajectory_counts':{k:len(v) for k,v in trajectories.items()},
           'train_val_RGBD_hashes_all_match':True,'checked_RGBD_files':len(file_rows),
           'test_RGBD_or_GT_loaded':False,'v1_used':False,'K':meta['K'],'resolution':[meta['width'],meta['height']]}
    write_json(OUT/'dataset_audit.json',audit)
    # Test the exact project SE(3) implementation and action convention.
    tests=[]
    cases={
      'identity':[0,0,0,0,0,0], 'pure_translation':[.1,-.04,.2,0,0,0],
      'pure_rotation':[0,0,0,.2,-.1,.3], 'coupled':[.1,.03,-.08,.2,-.3,.1],
      'noncommuting_a':[0,0,0,.4,0,0], 'noncommuting_b':[0,0,0,0,.5,0]
    }
    for name,xi in cases.items():
        T=np_exp(xi); rt=np_exp(np_log(T)); tests.append({'case':name,'roundtrip_max_abs':float(np.max(np.abs(T-rt))),
            'orthogonality_max_abs':float(np.max(np.abs(T[:3,:3].T@T[:3,:3]-np.eye(3)))),'detR':float(np.linalg.det(T[:3,:3]))})
    A=np_exp(cases['noncommuting_a']); B=np_exp(cases['noncommuting_b'])
    Ti=np_exp(cases['coupled']); Zij=A@B; Tj=Ti@Zij; recovered=np_relative(Ti,Tj)
    direction_err=float(np.max(np.abs(recovered-Zij)))
    inv_err=float(np.max(np.abs(np_inv(Zij)@Zij-np.eye(4))))
    noncommute=float(np.max(np.abs(A@B-B@A)))
    passed=max(x['roundtrip_max_abs'] for x in tests)<1e-9 and direction_err<1e-10 and inv_err<1e-10 and noncommute>1e-3
    conv={'tests':tests,'relative_direction_max_abs':direction_err,'inverse_max_abs':inv_err,
          'noncommuting_product_difference':noncommute,'passed':passed,'estimator_definition':'PnP object points in j -> image points in i returns T_i_from_j = Z_ij'}
    write_json(OUT/'coordinate_convention_tests.json',conv)
    if not passed: raise RuntimeError('coordinate convention preflight failed')
    preflight=f"""# Step5A preflight\n\n- Status: **PASS**\n- Dataset: Replica office_0 v2, transforms SHA-256 `{actual_transform_sha}` matches the manifest.\n- Used data: train 210 frames / 14 trajectories; validation 45 / 3. Test files and test GT are excluded from the estimator input.\n- RGB-D integrity: all {len(file_rows)} train/validation RGB and depth files match their recorded SHA-256.\n- Coordinates: project `T_c2w`, right-local `T @ Exp(xi)`, and `Z_ij=inverse(T_i)@T_j` tests passed.\n- Dependencies: OpenCV/SciPy available in `py310`; Open3D unavailable, so the frozen protocol is PnP-only.\n- Edge policy: ORB mutual ratio matching, PnP-RANSAC, fixed thresholds, uniform weights; no GT selection or weighting.\n- Execution: CPU, two threads; no network training, GPU, 3DGS, download, or dataset regeneration.\n"""
    (OUT/'preflight_report.md').write_text(preflight)
    print('PREFLIGHT_PASS', OUT)

if __name__=='__main__':
    main()
