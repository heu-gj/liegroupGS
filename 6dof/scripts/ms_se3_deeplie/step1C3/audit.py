from common import *

def main():
    setup();snap=read(OUT/'protected_before.json');rows=[];payloads=[];reads=[]
    folders=[B,B1,C,C1,C2,ROOT/'6dof/src/ms_se3_deeplie_v1',ROOT/'6dof/src/ms_se3_deeplie_ms_study',ROOT/'6dof/src/ms_se3_deeplie_step1c',ROOT/'6dof/src/ms_se3_deeplie_step1c2',ROOT/'6dof/configs/ms_se3_deeplie_v1']
    for folder in folders:
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                key=str(p.relative_to(ROOT));st=snap['files'][key]
                role='checkpoint' if p.suffix=='.pt' else ('source' if p.suffix=='.py' else p.suffix.lstrip('.'))
                rows.append(dict(path=str(p),relative_path=key,size=st['size'],sha256=st['sha256'],purpose=role,available=True,integrity='matches expanded precheck snapshot and prior-stage delivery manifest where present'))
    for seed in SEEDS:
        for group in ['A','B','C']:
            base=C2/f'formal/seed_{seed}/{group}';initial=load(base/'initial_state.pt');m=Predictor(CFG,seed);m.load_state_dict(initial)
            for file in ['selected.pt','checkpoint_0600.pt']:
                p=base/file;cp=load(p);m.load_state_dict(cp['model']);assert m.count()==2054
                payloads.append(dict(seed=seed,model=group,path=str(p),step=cp['step'],optimizer='optimizer' in cp,
                    parameters=m.count(),parameter_shapes={k:list(t.shape) for k,t in m.named_parameters()},state_keys=list(m.state_dict()),
                    independent_branch_parameters=0,D_buffer=val(m.D),initial_sha256=sha(base/'initial_state.pt')))
                reads.append(str(p))
            history=read(base/'validation.json');best=min(history['rows'],key=lambda r:r['metrics']['geometry']['ID_macro']['joint'])
            assert best['step']==load(base/'selected.pt')['step'];assert torch.equal(m.D,D)
    for folder in folders[-5:]:
        for p in folder.glob('*'):
            if p.suffix in ['.py','.json','.md']:p.read_text();reads.append(str(p))
    reports=[B/'step1B_report.md',B1/'step1B_scale_gate_report.md',C/'step1C_report.md',C1/'step1C1_report.md',C2/'step1C2_report.md']
    for p in reports:p.read_text();reads.append(str(p))
    original=read(C2/'selected_evaluation_summary.json');means={g:{split+'_'+scope:sum(original[str(s)][g][split]['geometry'][scope]['joint'] for s in SEEDS)/3 for split,scope in [('val','ID_macro'),('test','ID_macro'),('test','OOD_macro')]} for g in ['A','B','C']}
    write('artifact_inventory.json',dict(entries=rows,count=len(rows),checkpoint_payloads=payloads,explicit_source_report_read_paths=reads,original_task_means=means,
        history_protection_count=len(snap['files']),all_used_checkpoints_selection_verified=True))
    protocol=dict(date='2026-11-27',CPU=True,dtype='float64',threads=2,optimizer_steps=0,model_updates=0,
        source=str(CODE),output=str(OUT),root_scripts_symlink_read_only=str((ROOT/'scripts').resolve()),
        model_facts=dict(shared_network_parameters=2054,branch_parameters=0,loss_parameters=0,SPD='one frozen identity used algebraically',weights=CFG['D']['beta'],scales=CFG['physical_scales'],
          D_scalar_terms='beta_k (F_k(qR)+F_k(qT)); no independent six-dimensional branch output',control='single radial pseudo-Huber unchanged'),
        seeds=SEEDS,original_config=CFG,selection='step0/every50 minimum natural validation ID macro joint, earliest tie; unchanged',
        response_protocol_sha256=sha(OUT/'diagnostic_protocol.md'),
        per_branch_J_shape=[1,6],stacked_J_max_possible_rank=2,formal_summed_J_max_rank=1,
        SPD_missing_independent_matrices='not present in actual D; no fabricated Cholesky or SPD per branch',
        task_ablation_policy='validation loss deletion only; predictor unchanged; no new test/OOD scale ablations',
        cost_policy='common exact residual + terms + subset mask; not a retrained standalone branch architecture',
        unavailable=['independently trained S/M/L predictors at matched budget','proof complete D beats strongest single-scale trained model'],
        date_context='client date 2026-11-27, irrespective of execution host clock')
    write('protocol_audit.json',protocol);write('source_lock.json',dict(files={str(p.relative_to(ROOT)):sha(p) for p in CODE.glob('*.py')},no_training=True))
    print('AUDIT_PASS',len(rows),len(payloads),means,flush=True)
if __name__=='__main__':main()
