from common import *
def main():
    paths=[]
    for base in [ROOT/'ms_se3_deeplie',ROOT/'6dof/src/ms_se3_deeplie_v1',ROOT/'6dof/src/ms_se3_deeplie_ms_study',ROOT/'6dof/src/ms_se3_deeplie_step1c',ROOT/'6dof/src/ms_se3_deeplie_step1c2',ROOT/'6dof/scripts/ms_se3_deeplie/step1C3']:
        paths+=list(base.glob('*.py'))+list(base.glob('*.json'))+list(base.glob('*.md'))
    reports=[('step1A','step1A_report.md'),('step1B','step1B_report.md'),('step1B_scale_gate_study','step1B_scale_gate_report.md'),('step1C','step1C_report.md'),('step1C.1','step1C1_report.md'),('step1C.2','step1C2_report.md'),('step1C.3','step1C3_report.md')]
    paths += [HIST/a/b for a,b in reports]
    paths += list((ROOT/'3dof/outputs/MS_SE3_DeepLie/audit').glob('*.md'))
    extra=[HIST/'step1B/architecture_config.json',HIST/'step1B_scale_gate_study/runs/revision03/sample_manifest.json',PREV/'jacobian_geometry_summary.json',PREV/'diagnostic_summary.json',PREV/'same_energy_direction_probes.json',PREV/'diagnostic_protocol.md',PREV/'protection_verification.json',PREV/'delivery_manifest.json']
    paths+=extra
    paths += [ROOT/q for q in ["3dof/src/lie/deep_lie.py","6dof/src/se3_deeplie_v1/representation.py","6dof/src/cameras/se3.py"]]
    rows=[]
    for p in sorted(set(paths)):
        s=p.read_text();rows.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,lines=len(s.splitlines()),read_complete=True,kind=p.suffix))
    # Read-only recovery of all seven complete reports; source evidence is separately identified.
    write('artifact_inventory.json',dict(date='2026-11-27',files=rows,read_checkpoint_payloads=False,read_train_val_test_payloads=False,predictor_executed=False,
      source_priority='actual source > historical reports; no test/OOD labels used for definitions',historical_reports=[str(HIST/a/b) for a,b in reports],
      selected_geometry_source='Step1B.1 saved 467 twists plus six explicit analytic edge cases; no random data generation',
      paths_verified=dict(root_outputs_symlink=os.readlink(ROOT/'outputs'),root_scripts_symlink=os.readlink(ROOT/'scripts'),new_code=str(CODE),new_outputs=str(OUT))))
    print('Read complete',len(rows),'source/document artifacts')
if __name__=='__main__':setup();main()
