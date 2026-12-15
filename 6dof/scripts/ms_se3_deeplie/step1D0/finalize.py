"""Finalize only this isolated stage after mathematical and historical verification."""
from common import *
from validate import REQUIRED
import ast

def main():
    setup()
    assert read(OUT/'diagnostic_validation.json')['passed']
    protection=read(OUT/'protection_verification.json');assert protection['passed'] and protection['protected_file_count']==41831
    required={name:dict(path=str(OUT/name),sha256=sha(OUT/name),size=(OUT/name).stat().st_size) for name in REQUIRED}
    for p in CODE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    code=list(CODE.rglob('*'));output=list(OUT.rglob('*'))
    write('completion.json',dict(stage='Step1D.0',date='2026-11-27',status='complete_and_stopped',required_deliverables=required,required_count=len(required),
      recommended_next='Proposal only: A non-collinear point-orbit geometry merged into one fixed SPD9; retain unchanged single nonlinear SPD as primary baseline; include matched local SPD6 explanation control',
      no_network_redesign_evidence=True,probes=473,primary_old_probes=467,analytic_edge_probes=6,device='cpu',precision='float64',
      protected_historical_files=protection['protected_file_count'],optimizer_steps=0,parameter_updates=0,neural_encoder_calls=0,GPU_used=False,GS_calls=0,Step1D1_started=False,
      new_code_file_count=sum(p.is_file() for p in code),new_output_file_count_including_completion_and_manifest=sum(p.is_file() for p in output)+2))
    entries={}
    for folder in [CODE,OUT]:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and p!=OUT/'delivery_manifest.json':entries[str(p.relative_to(ROOT))]=dict(sha256=sha(p),size=p.stat().st_size)
    write('delivery_manifest.json',dict(stage='Step1D.0',files=entries,count=len(entries),self_excluded=True,history_protected_count=41831))
    # Verify manifest against actual bytes; no trailing mutable verification file.
    assert all(sha(ROOT/key)==v['sha256'] and (ROOT/key).stat().st_size==v['size'] for key,v in entries.items())
    print('COMPLETE: required',len(required),'new code',sum(p.is_file() for p in CODE.rglob('*')),'new output',sum(p.is_file() for p in OUT.rglob('*')),'manifest verified',len(entries),'historical protected',41831,flush=True)
if __name__=='__main__':main()
