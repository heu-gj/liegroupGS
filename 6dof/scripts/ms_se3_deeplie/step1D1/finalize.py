from common import *
from validate import REQUIRED
import ast

def main():
    setup();assert read(OUT/'diagnostic_validation.json')['passed'];prot=read(OUT/'protection_verification.json');assert prot['passed'] and prot['protected_file_count']==41910
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    required={n:dict(path=str(OUT/n),sha256=sha(OUT/n),size=(OUT/n).stat().st_size) for n in REQUIRED}
    lock=read(OUT/'multiscale_decision_lock.json');assert lock['decision']=='close_current_multiscale_structure_route'
    codefiles=[p for p in CODE.rglob('*') if p.is_file()];outfiles=[p for p in OUT.rglob('*') if p.is_file()]
    write('completion.json',dict(stage='Step1D.1',date='2026-11-27',status='complete_and_stopped',multiscale_route='closed',primary_baseline='unchanged single nonlinear SPD',
      required_deliverables=required,required_count=len(required),new_code_files=len(codefiles),new_output_files_including_completion_and_manifest=len(outfiles)+2,protected_historical_files=41910,
      independent_validation_passed=True,description_only_ID_OOD_after_decision=True,fixed_math_probes=483,additional_ID_OOD_descriptive_motions=2304,derivative_pose_count=535,
      observation_edge_count_audited=1347,graph_nodes=210,graph_gauge_dimensions=24,pilot_ready_for_formal_execution=False,
      reason='No-GT observation-tail validation, covariance calibration and common validation split remain not_run; only mathematical/asset readiness established',
      optimizer_steps=0,model_updates=0,pose_graph_solves=0,Gaussian_updates=0,teacher_forward_calls=0,GPU_used=False,GS_runs=0,next_pilot='not_run',next_multiscale_stage='not_started_or_recommended'))
    files={}
    for folder in [CODE,OUT]:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and p!=OUT/'delivery_manifest.json':files[str(p.relative_to(ROOT))]=dict(sha256=sha(p),size=p.stat().st_size)
    write('delivery_manifest.json',dict(stage='Step1D.1',files=files,count=len(files),self_excluded=True,history_protected_count=41910))
    assert all(sha(ROOT/k)==v['sha256'] and (ROOT/k).stat().st_size==v['size'] for k,v in files.items())
    print('STEP1D1 COMPLETE: all',len(required),'required outputs; code',len(codefiles),'output',len(outfiles)+2,'manifest entries',len(files),'all verified; history',41910,'unchanged',flush=True)
if __name__=='__main__':main()
