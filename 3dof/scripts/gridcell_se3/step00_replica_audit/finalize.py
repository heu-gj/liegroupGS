"""Finalize the new Step00 deliverables after history protection succeeds."""
from common import *
import ast
REQUIRED=['replica_data_audit.json','pose_distribution.json','coordinate_convention.md','split_proposal.json','noise_protocol.json','reusable_modules.md','risk_register.md','step00_report.md']

def main():
    setup();protection=read(OUT/'protection_verification.json');validation=read(OUT/'diagnostic_validation.json')
    assert protection['passed'] and validation['passed']
    assert protection['protected_project_files']==41992 and protection['protected_external_files']==71
    assert all((OUT/x).is_file() and (OUT/x).stat().st_size>0 for x in REQUIRED)
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    all_new=[]
    for base in NEW_LOGICAL:
        for p in sorted(base.rglob('*')):
            if p.is_file():
                if p.suffix=='.json':read(p)
                all_new.append(p)
    cfg=read(ROOT/'configs/gridcell_se3/step00_proposal.json')
    assert sha(DATA/'transforms.json')==cfg['manifest_sha256']
    assert sha(OUT/'split_proposal.json')==cfg['split_proposal_sha256']
    assert sha(OUT/'noise_protocol.json')==cfg['noise_protocol_sha256']
    meta=read(OUT/'scene_metadata_audit.json');assert meta['raw_mesh']['vertex_count']==589517
    assert meta['dataset_stage_defaults']['up']==[0,0,1]
    for entry in meta['source_files']:assert sha(Path(entry['path']))==entry['sha256']
    write('completion.json',dict(project='GridCell-SE3-LiePose',stage='Step00',date='2026-11-27',status='complete_stopped_waiting_for_instruction',required_files=REQUIRED,required_file_count=8,validation_passed=True,history_protection_passed=True,protected_project_files=41992,protected_external_files=71,training_steps=0,camera_optimization_steps=0,Gaussian_updates=0,GPU_initialized=False,Step1_started=False,proposal_applied=False,requested_report_directory=str(OUT),resolved_report_directory=str(OUT.resolve()),python=PYTHON,new_namespace_paths=[dict(requested=str(p),resolved=str(p.resolve())) for p in NEW_LOGICAL]))
    all_new.append(OUT/'completion.json')
    files={str(p.relative_to(ROOT)):dict(sha256=sha(p),size=p.stat().st_size,resolved_path=str(p.resolve())) for p in sorted(all_new)}
    write('delivery_manifest.json',dict(files=files,file_count=len(files),scope='all files in the five new GridCell namespaces, excluding this self-referential manifest',protected_history='protection_verification.json'))
    check=read(OUT/'delivery_manifest.json');assert check['file_count']==len(files)
    for k,v in check['files'].items():assert sha(ROOT/k)==v['sha256'] and (ROOT/k).stat().st_size==v['size']
    assert not torch.cuda.is_initialized()
    print('GRIDCELL STEP00 COMPLETE: 8 required reports;',len(files),'new delivered files hashed; history protection PASS; STOPPED.',flush=True)
if __name__=='__main__':main()
