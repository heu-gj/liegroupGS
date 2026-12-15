"""Verify and snapshot this CPU audit; --check-only never replaces evidence."""
from common import *
import ast,shutil
REQUIRED=['grid_cell_design.md','se3_interface_design.md','coordinate_convention.md','frequency_design.json','jacobian_audit.json','effective_rank.json','translation_action_audit.json','rotation_action_audit.json','se3_equivariance_audit.json','composition_audit.json','periodic_aliasing_audit.json','unit_test_results.json','step01_report.md']

def verify():
    setup();cfg,grid=load_frozen();assert grid.output_dim==36 and sum(p.numel() for p in grid.parameters())==0
    assert all((OUT/n).is_file() and (OUT/n).stat().st_size for n in REQUIRED)
    protected=read(OUT/'protection_verification.json');assert protected['passed'] and protected['protected_existing_project_files']==42049 and protected['protected_external_files']==71
    unit=read(OUT/'unit_test_results.json');assert unit['all_implementation_tests_passed'] and unit['test_count']==32 and unit['passed_count']==32
    assert sum(unit['strict_stop_conditions'].values())==1 and unit['strict_stop_conditions']['fixed_grid_not_closed_under_general_rotations']
    independent=read(OUT/'independent_interface_audit.json');assert independent['passed'] and len(independent['errors'])==9
    freeze=read(OUT/'design_freeze.json');assert not freeze['test_pose_ids_used'] and not freeze['validation_pose_ids_used_for_design'];assert not read(OUT/'spatial_response_audit.json')['test_encoded_count']
    config=ROOT/'configs/gridcell_se3/step01_prototype/fixed_frequency.json';assert sha(config)==freeze['config_sha256'] and sha(DATA)==cfg['source_manifest_sha256'] and sha(PREV/'split_proposal.json')==cfg['source_split_sha256']
    assert read(OUT/'se3_equivariance_audit.json')['full_SE3_equivariant'] is False
    for p in (ROOT/'src/gridcell').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in OUT.rglob('*.json'):read(p)
    if (OUT/'delivery_manifest.json').exists():
        manifest=read(OUT/'delivery_manifest.json')
        for entry in manifest['files']:
            p=Path(entry['path']);assert p.is_file() and sha(p)==entry['sha256'] and p.stat().st_size==entry['size'],str(p)
    assert not torch.cuda.is_initialized()
    return unit,independent,protected

def main():
    unit,independent,protected=verify()
    if '--check-only' in sys.argv:
        print('STEP01 READ-ONLY DELIVERY CHECK PASS',flush=True);return
    assert not (OUT/'completion.json').exists() and not (OUT/'delivery_manifest.json').exists()
    sources=list(sorted((ROOT/'src/gridcell').glob('*.py')))+[ROOT/'src/gridcell/README_STEP01.md']+list(sorted(CODE.glob('*')))+[ROOT/'configs/gridcell_se3/step01_prototype/fixed_frequency.json']
    source_rows=[]
    for p in sources:
        if not p.is_file():continue
        relative=Path('src/gridcell')/p.name if p.parent.resolve()==(ROOT/'src/gridcell').resolve() else Path('scripts/gridcell_se3/step01_prototype')/p.name if p.parent.resolve()==CODE else Path('configs/gridcell_se3/step01_prototype')/p.name
        dest=OUT/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        with p.open('rb') as f,dest.open('xb') as g:shutil.copyfileobj(f,g)
        assert sha(dest)==sha(p);source_rows.append(dict(original=str(p),snapshot=str(dest),sha256=sha(p),size=p.stat().st_size))
    write('source_snapshot_manifest.json',dict(files=source_rows,scope='All new module source, every audit/test script, README and frozen frequency configuration; historical math imported read-only and identified by SHA in composition audit'))
    write('completion.json',dict(project='GridCell-SE3-LiePose',stage='Step01',date='2026-11-27',status='complete_with_structural_limitations_stopped',required_files=REQUIRED,required_file_count=len(REQUIRED),core_tests_passed=unit['passed_count'],core_test_count=unit['test_count'],independent_checks_passed=len(independent['errors']),position_local_rank=3,joint_local_rank=6,translation_equivariant=True,full_SE3_linearly_equivariant=False,stop_condition_7_triggered=True,multiscale_local_geometry_complementarity=False,bounded_aliases_detected=0,unbounded_robust_decoding_guaranteed=False,design_SHA_unchanged=True,formal_split_applied=False,test_encoded_count=0,training_steps=0,camera_optimization_steps=0,Gaussian_updates=0,renderer_calls=0,CUDA_initialized=False,Step2_started=False,history_protection_passed=True,protected_existing_project_files=42049,protected_external_files=71,requested_report_directory=str(OUT),resolved_report_directory=str(OUT.resolve()),python=sys.executable))
    files=[]
    for p in sources+sorted(OUT.rglob('*')):
        if not p.is_file():continue
        files.append(dict(path=str(p),resolved_path=str(p.resolve()),size=p.stat().st_size,sha256=sha(p)))
    write('delivery_manifest.json',dict(files=files,file_count=len(files),self_excluded=True,scope='New Step01 source/config and every Step01 output; no old files overwritten'))
    verify();print('STEP01 COMPLETE: 13 required deliverables, 32 core tests + 9 independent checks PASS; general SE3 linear equivariance FALSE; STOPPED;',len(files),'files hashed.',flush=True)
if __name__=='__main__':main()
