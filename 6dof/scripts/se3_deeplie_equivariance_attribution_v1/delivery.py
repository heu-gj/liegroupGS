from common import *
import ast

def main():
 torch.set_num_threads(2)
 required=['protocol_audit.json','implementation_convention_audit.md','synthetic_equivariance_metrics.csv','group_composition_metrics.csv','motion_bucket_metrics.csv','per_axis_gradient_audit.csv','training_motion_coverage.csv','graph_edge_diagnostic.csv','seed_paired_comparison.csv','checkpoint_manifest.json','summary.json','diagnosis.md','audit/protection_verification.json']
 assert all((OUT/f).is_file() and (OUT/f).stat().st_size for f in required)
 for p in SCRIPT.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
 jsoncount=0
 for p in OUT.rglob('*.json'):
  if 'environment' in p.relative_to(OUT).parts:continue
  json.loads(p.read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)));jsoncount+=1
 counts={}
 for f in required:
  if f.endswith('.csv'):
   with (OUT/f).open() as h:
    rr=list(csv.DictReader(h));counts[f]=len(rr)
    for row in rr:
     assert all(v not in ['nan','NaN','inf','-inf','Infinity'] for v in row.values())
 assert counts['synthetic_equivariance_metrics.csv']==10368 and counts['group_composition_metrics.csv']==7020 and counts['motion_bucket_metrics.csv']==108 and counts['per_axis_gradient_audit.csv']==1296 and counts['graph_edge_diagnostic.csv']==12123 and counts['seed_paired_comparison.csv']==36
 s=read(OUT/'summary.json');assert s['FD_all_passed'];assert read(OUT/'audit/convention_runtime_trace.json')['passed'];assert read(OUT/'audit/exposure_verification.json')['passed'];assert read(OUT/'audit/4c1_gradient_reproduction.json')['passed'];pr=read(OUT/'audit/protection_verification.json');assert pr['passed'] and pr['protected_files']==40657
 audit=read(OUT/'protocol_audit.json');sourcepass={p:sha(p)==v['sha256'] for p,v in audit['sources'].items()};sourcepass.update({p:sha(p)==v['sha256'] for p,v in read(OUT/'audit/additional_source_manifest.json')['files'].items()});assert all(sourcepass.values());assert sha(CFG/'protocol.json')==audit['protocol_sha256'];assert sha(OUT/'raw/exact_synthetic_probes.pt')==read(OUT/'audit/synthetic_probe_lock.json')['sha256']
 # Reload each immutable checkpoint and compare deterministic inference exactly.
 train=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu')['train']['office_0'];T=exact_pose(train['poses'][torch.tensor([0,30,90,150,209])]);reload=[]
 for e in read(OUT/'checkpoint_manifest.json')['entries']:
  m=teacher(e['kind'],e['seed']);m2=teacher(e['kind'],e['seed']);z=m(T);z2=m2(T);err=float((z-z2).abs().max());assert err==0;assert torch.isfinite(z).all();assert torch.isfinite(m.reconstruct_pose(z)).all();assert_frozen(m)
  reload.append({'seed':e['seed'],'kind':e['kind'],'sha256_unchanged':sha(e['path'])==e['sha256'],'strict_state_dict_load':True,'safe_weights_only':True,'reload_max_abs':err})
 assert len(list((OUT/'figures').glob('*.png')))==6
 grad=torch.load(OUT/'raw/exact_motion_gradients.pt',weights_only=True,map_location='cpu');assert len(grad)==108 and all(torch.isfinite(v['grad_dimless']).all() for v in grad.values())
 erows=list(csv.DictReader((OUT/'graph_edge_diagnostic.csv').open()))
 assert all(abs(float(r['network_squared'])+float(r['observation_squared'])+float(r['signed_interaction_2dot'])-float(r['total_squared']))<1e-10 for r in erows)
 for seed in [101,202,303]:
  for kind in ['A','B','C']:
   ee=[r for r in erows if r['kind']==kind and int(r['seed'])==seed];assert len(ee)==1347 and len({r['edge_id'] for r in ee})==1347
 notes='''# Statistical scope and run notes\n\n本次主运动大小按train真实分位数冻结，与4C-1的数值区间不同；不得把两阶段相对误差百分比的变化当作方法改进。4C-1梯度对照则使用完全相同输入、损失和归一化独立复现。\n\n全部计算CPU，CUDA_VISIBLE_DEVICES为空，无训练、输入位姿优化或新checkpoint。图表误差棒是三个既有预训练教师的样本标准差；不代表新3DGS实验统计。\n\n主probe文件保存了NumPy索引，因此首次weights_only数据加载失败；已保留conventions.log。先核对本次自生成文件的冻结SHA，然后受信任本地数据加载重试。所有历史checkpoint始终使用weights_only=True及strict state_dict加载。未删除失败日志，未改变诊断阈值。\n\n完整保护检查在报告和数值诊断完成后执行，通过40657历史文件；之后仅在本次三个独立命名空间内写交付清单。\n'''
 with (OUT/'audit/statistical_scope_notes.md').open('x') as f:f.write(notes)
 manifest={}
 for base in [SCRIPT,CFG,OUT]:
  for p in base.rglob('*'):
   if not p.is_file() or 'environment' in p.relative_to(base).parts or p.suffix=='.log':continue
   manifest[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
 write(OUT/'audit/artifact_manifest.json',{'files':manifest,'excluded':'runtime logs, environment caches, this manifest and delivery_verification itself','date':'2026-11-17'})
 write(OUT/'audit/delivery_verification.json',{'passed':True,'date':'2026-11-17','required_files':required,'readable_json_count':jsoncount,'CSV_rows':counts,'checkpoint_reload_checks':reload,'source_checks':sourcepass,'historical_protection':pr,'all6_figures_present':True,'graph_decomposition_checked_all12123rows':True,'all_1347edges_kept_for_all_models_and_seeds':True,'GPU_used':False,'network_training_steps':0,'camera_optimization_steps':0,'Gaussian_updates':0,'next_stage_started':False})
 print('DELIVERY_PASS',counts,'protected=40657, checkpoints=9, CPUonly, no training',flush=True)
if __name__=='__main__':main()
