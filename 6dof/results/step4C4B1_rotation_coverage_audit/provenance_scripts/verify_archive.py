"""Validate statistics and copy light artifacts verbatim into Git-visible namespaces."""
import json,hashlib,shutil,subprocess
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path('/shares2/zhangqun/LiePoseGS');OUT=Path(__file__).resolve().parents[1]
OLD=ROOT/'6dof/outputs/MS_SE3_DeepLie/step4C4A_time_diagnostic_v1'
DEST=ROOT/'6dof/results/step4C4B1_rotation_coverage_audit';FIG=ROOT/'6dof/figures/step4C4B1_rotation_coverage_audit';OLDDEST=ROOT/'6dof/results/step4C4A_time_diagnostic_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
req=['rotation_direction_statistics.csv','rotation_magnitude_statistics.csv','trajectory_rotation_statistics.csv','training_exposure_by_stage.csv','train_validation_comparison.csv','summary.json','diagnosis.md']
assert all((OUT/p).is_file() for p in req)
protection=read(OUT/'audit/protection_verification.json');assert protection['passed'] and not protection['changed'] and not protection['missing']
assert read(OUT/'audit/protocol_lock.json')['sha256']==sha(OUT/'audit/protocol.json')
for p,h in read(OUT/'audit/code_data_manifest.json').items():assert sha(Path(p))==h
for c in read(OUT/'audit/source_verification.json')['checkpoints']:assert sha(Path(c['path']))==c['sha256']
d=pd.read_csv(OUT/'rotation_direction_statistics.csv');a=pd.read_csv(OUT/'rotation_magnitude_statistics.csv');t=pd.read_csv(OUT/'trajectory_rotation_statistics.csv')
keys=['population','scene','split','stage','source']
for f in [d,a]:
 for _,g in f.groupby(keys):
  assert int(g['count'].sum())==int(g.N_all.iloc[0])
  if g.N_all.iloc[0]:assert abs(g.fraction_all.sum()-1)<1e-12
for _,g in t.groupby(keys):assert g.pair_count.sum()==g.N_all.iloc[0]
raw=pd.read_csv(OUT/'raw/frozen_pair_rotation_records.csv');ex=pd.read_csv(OUT/'raw/training_exposure_pair_records.csv');assert len(raw)==90084+4536 and len(ex)==38400
z=raw[~raw.zero];assert np.max(np.abs(np.linalg.norm(z[['axis_x','axis_y','axis_z']],axis=1)-1))<1e-12
assert np.max(np.abs(np.linalg.norm(raw[['phi_x_rad','phi_y_rad','phi_z_rad']],axis=1)*180/np.pi-raw.angle_deg))<1e-10
assert raw[raw.zero].direction.eq('Undefined_zero').all() and raw[raw.near_pi].signed_direction.eq('ambiguous_near_pi').all()
assert (ex.groupby('global_step').size()==96).all() and ex.query('global_step>=101').shape[0]==28800
assert set(raw.split)=={'train','val'} and read(OUT/'audit/numerical_completion.json')['CUDA_initialized'] is False
assert not DEST.exists() and not FIG.exists() and not OLDDEST.exists()
DEST.mkdir(parents=True);FIG.mkdir(parents=True);OLDDEST.mkdir(parents=True)
copies=[]
def cp(src,dst):
 assert not dst.exists();dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);assert sha(src)==sha(dst)
 copies.append({'source':str(src.relative_to(ROOT)),'destination':str(dst.relative_to(ROOT)),'sha256':sha(src),'bytes':src.stat().st_size,'verbatim':True})
for p in req:cp(OUT/p,DEST/p)
for p in ['protocol.json','protocol_lock.json','source_verification.json','code_data_manifest.json','numerical_completion.json','protection_verification.json']:cp(OUT/'audit'/p,DEST/'audit'/p)
for p in ['signed_axis_statistics.csv','axis_second_moments.csv']:cp(OUT/'raw'/p,DEST/'additional_statistics'/p)
for p in (OUT/'scripts').glob('*.py'):cp(p,DEST/'provenance_scripts'/p.name)
figs=sorted((OUT/'figures').glob('*.png'));assert len(figs)==5
for p in figs:cp(p,FIG/p.name)
# Original 4C4A reports are copied byte-for-byte. No history recomputation or modification.
for p in sorted(OLD.iterdir()):
 if p.is_file() and p.suffix in ['.md','.json','.csv','.png']:cp(p,OLDDEST/p.name)
for p in sorted((OLD/'figures').glob('*.png')):cp(p,OLDDEST/'figures'/p.name)
for p in ['run_completion.json','protection_verification.json','resume_verification.json']:cp(OLD/'audit'/p,OLDDEST/'audit'/p)
write(OUT/'audit/archive_manifest.json',{'copied_verbatim':copies,'excluded':['checkpoints','raw per-Pair poses/IDs','training data','full protected_before inventory'],'old4C4A_preexisting_on_main':False})
cp(OUT/'audit/archive_manifest.json',DEST/'archive_manifest.json')
readme='# Replica rotation coverage audit — Step4C4B-1\n\n结论：E，主要缺口是大角度非Y/复合旋转；候选池与实际曝光必须区分。详见 [diagnosis.md](diagnosis.md)、[summary.json](summary.json)。\n\n服务器完整证据目录：`6dof/outputs/MS_SE3_DeepLie/step4C4B1_rotation_coverage_audit/`。此Git目录只含报告、聚合CSV及只读脚本副本。逐Pair记录、checkpoint和原始数据不上传。provenance_scripts用于审阅；原执行脚本在服务器outputs/scripts内，勿在归档目录直接运行。\n\n101–400步28800个Pair ID与历史schedule、训练日志和checkpoint核对一致；1–100步仅由冻结schedule和执行证据恢复，非独立逐步日志。\n\n'
for p in figs:readme+=f'![{p.stem}](../../figures/step4C4B1_rotation_coverage_audit/{p.name})\n\n'
readme+='历史时间诊断的原样归档：[Step4C4A](../step4C4A_time_diagnostic_v1/diagnosis.md)。\n'
(DEST/'README.md').write_text(readme)
files=[p for root in [DEST,FIG,OLDDEST] for p in root.rglob('*') if p.is_file()]
for p in files:
 assert p.suffix not in ['.pt','.pth','.npy','.npz','.bin','.ply','.zip'] and p.stat().st_size<5_000_000
 assert subprocess.run(['git','check-ignore','-q',str(p.relative_to(ROOT))],cwd=ROOT).returncode==1
verification={'passed':True,'required_files':req+['delivery_verification.json'],'figures':len(figs),'history_protection':protection,'CPU_only':True,'network_training_updates':0,'GPU_used':False,'test_data_loaded':False,'test_policy':'No test labels or images loaded; complete historical protection hashes opaque bytes only','pair_records_101_400_verified':28800,'stage1_missing_independent_trace_disclosed':True,'no_Pair_generation_or_sampler_execution':True,'statistical_count_checks_passed':True,'axis_and_angle_consistency_passed':True,'original_checkpoints_unchanged':True,'archive_copies_verbatim':True,'new_Git_paths':[str(p.relative_to(ROOT)) for p in files],'archived_original4C4A_files':sum(c['destination'].startswith(str(OLDDEST.relative_to(ROOT))) for c in copies),'no_checkpoint_or_raw_data_in_Git_archive':True,'classification':'E','commit_link_storage':'server audit/github_delivery.json after push; final chat includes link','files':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and 'matplotlib' not in p.parts and p.name!='protected_before.json'}}
write(OUT/'delivery_verification.json',verification);cp(OUT/'delivery_verification.json',DEST/'delivery_verification.json')
print(json.dumps({'passed':True,'history_files':protection['protected_files'],'archived_files':len(files)+1,'copied_original4C4A_files':verification['archived_original4C4A_files']}))
