from common import *
import ast

def main():
 torch.set_num_threads(2);required=['protocol_audit.json','motion_sampling_audit.json','equivariance_loss_audit.json','gradient_audit.json','per_seed_results.csv','equivariance_comparison.csv','group_composition_comparison.csv','motion_coverage_comparison.csv','residual_gradient_comparison.csv','checkpoint_manifest.json','summary.json','diagnosis.md','audit/protection_verification.json']
 assert all((OUT/f).is_file() and (OUT/f).stat().st_size>0 for f in required)
 pr=read(OUT/'audit/protection_verification.json');assert pr['passed'] and pr['protected_files']==40730
 assert not read(OUT/'audit/preflight_checks.json')['passed'];assert read(OUT/'summary.json')['formal_experiment_complete']==False
 configs=sorted((OUT/'training_configs').glob('*.json'));assert len(configs)==12
 for p in configs:
  q=read(p);assert q['status']=='not_run_preflight_failed' and q['formal_training_allowed']==False
 allrows=[]
 for f in required:
  if f.endswith('.csv'):
   rr=list(csv.DictReader((OUT/f).open()));allrows.append({'file':f,'rows':len(rr)})
   if f=='per_seed_results.csv':assert len(rr)==12 and all(r['formal_steps']=='0' and r['status']=='not_run_preflight_failed' for r in rr)
   if f in ['equivariance_comparison.csv','group_composition_comparison.csv','residual_gradient_comparison.csv']:assert all(r['metric']=='' for r in rr)
 for p in SCRIPT.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
 for p in OUT.rglob('*.json'):
  if 'environment' in p.relative_to(OUT).parts:continue
  json.loads(p.read_text(),parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
 sourcechecks={p:sha(p)==d['sha256'] for p,d in read(OUT/'protocol_audit.json')['sources'].items()};assert all(sourcechecks.values())
 checkpointchecks=[]
 for e in read(OUT/'checkpoint_manifest.json')['entries']:
  assert sha(e['path'])==e['sha256'];ck=torch.load(e['path'],weights_only=True,map_location='cpu');m=make_model(ck['normalization']);m.load_state_dict(ck['model'],strict=True);checkpointchecks.append({'path':e['path'],'sha256':e['sha256'],'strict_load':True})
 # Smoke failure preserved; no formal final/bestcheckpoint exists.
 assert not list(OUT.glob('seed*/C*/best.pt')) and not list(OUT.glob('seed*/C*/final.pt'))
 sam=read(OUT/'motion_sampling_audit.json');assert sha(CFG/'protocol.json')==sam['config_sha256'];assert sha(OUT/'data/balanced_pool.pt')==sam['pool_hashes']['balanced'] and sha(OUT/'data/original_pool.pt')==sam['pool_hashes']['original']
 evalreport=read(OUT/'audit/smoke_readonly_eval.json');assert evalreport['checkpoint_role']=='smokeonly' and evalreport['evaluations']==896
 # Exactlythepreflightonly100stepcheckpoint, plusnewuntrainedinitialweights.
 note={'date':'2026-11-18','purpose':'Deliver stopped experimental stage honestly, not a successful formalexperiment','CPU_readonly_followup_after_failure':True,'physical_GPU1_released':'Verified nvidia-smi after failure:42MiBused,0% utilization, sameprelaunchbaseline; no processes stopped','original_protection':'all40730SHA256,size,mtime unchanged','original_checkpoint_hash_checks':sourcechecks,'new_checkpoint_checks':checkpointchecks,'formal_training_steps':0,'smoke_main_steps':200,'resume_test_additional_steps':2,'no_training_after_preflightfailure':True,'no_3DGS_or_Gaussian':True,'no_test':True,'limits':'Exact pilot GPU timing/peak memory and step200state were not persisted; do not fabricate. Low effective rank at saved100 is not proof of permanentcollapse.'}
 write(OUT/'audit/final_scope_and_resources.json',note)
 files={}
 for base in [SCRIPT,CFG,OUT]:
  for p in base.rglob('*'):
   if p.is_file() and 'environment' not in p.relative_to(base).parts and p.suffix!='.log':files[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
 write(OUT/'audit/artifact_manifest.json',{'files':files,'date':'2026-11-18','excludes':'runtime logs/cache, artifact manifest itself anddeliveryverification'})
 write(OUT/'audit/delivery_verification.json',{'passed':True,'delivery_status':'stopped-stage audit artifacts verified, NOT completed formaltraining','formal_experiment_complete':False,'required_files':required,'training_config_count':12,'csv_counts':allrows,'protected_history_file_count':40730,'protection_passed':True,'checkpoint_hashes_and_strictload_passed':True,'no_formal_metrics_fabricated':True,'no_next_stage':True,'GPU1_released':True})
 print('STOPPED_STAGE_DELIVERY_VERIFIED','history40730unchanged','formalcomplete=False','noformaltraining',flush=True)
if __name__=='__main__':main()
