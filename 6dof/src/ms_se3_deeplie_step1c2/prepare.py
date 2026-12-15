"""Only saved train + initializations determine weights. Never opens validation/test data."""
import time
from .common import *
from .gradients import *

def bounded(raw,counts,protected):
    raw=raw.clone();raw[protected]=1
    def result(c):return torch.where(protected,torch.ones(3),(raw*c).clamp(1/3,3))
    lo,hi=0.,1e6
    for _ in range(120):
        mid=(lo+hi)/2
        if float((result(mid)*counts).sum()/counts.sum())<1:lo=mid
        else:hi=mid
    w=result((lo+hi)/2);return w,(lo+hi)/2

def main():
    setup();assert read(OUT/'historical_precheck.json')['passed'];st=time.perf_counter()
    # Actual history inventories, not assumed copies.
    protected=read(OUT/'protected_before.json');folders=[HIST,C1,ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B',ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study',ROOT/'6dof/src/ms_se3_deeplie_step1c',ROOT/'6dof/src/ms_se3_deeplie_v1',ROOT/'6dof/src/ms_se3_deeplie_ms_study']
    files=[]
    for base in folders:
        for p in sorted(base.rglob('*')):
            if p.is_file():
                key=str(p.relative_to(ROOT));v=protected['files'][key]
                files.append(dict(path=str(p),size_bytes=v['size'],sha256=v['sha256'],purpose=('checkpoint/data/indices' if p.suffix=='.pt' else p.suffix.lstrip('.')),available=True))
    write('artifact_inventory.json',dict(entries=files,count=len(files),checkpoints={str(s):{n:{'initial':str(HIST/f'formal/seed_{s}/{n}/initial_state.pt'),'selected':str(HIST/f'formal/seed_{s}/{n}/selected.pt'),'final':str(HIST/f'formal/seed_{s}/{n}/checkpoint_0600.pt'),'selected_step':read(HIST/f'formal/seed_{s}/{n}/summary.json')['selected_step']} for n in ['D','control']} for s in CFG['seeds']}))
    data=tensor_data('train');agg=Aggregation('D',CFG);out=[];design=[];csv=[];man=[];audit=[]
    for seed in CFG['seeds']:
        m=init_model(seed,'A');exact=check_exact(m,agg,data);J,terms,X=per_sample(m,agg,data)
        label=normlog_branches(X).norm(dim=-1).argmax(-1);counts=torch.bincount(label,minlength=3).double();norm=J.sum(1).norm(dim=-1)
        G=torch.stack([norm[label==k].sum() for k in range(3)]);eps=1e-12*max(float(G.sum()),1.);protected_group=(counts<16)|(G<=1e-10*G.sum())
        raw=(G.sum()/(3*(G+eps))).sqrt();weights,c=bounded(raw,counts,protected_group);w=weights[label]
        assert min(w)>=1/3-1e-12 and max(w)<=3+1e-12 and max(w)/min(w)<=9+1e-12 and abs(float(w.mean())-1)<1e-12
        ess=float(w.sum().square()/w.square().sum());assert ess>=.5*len(w)
        e=exposure(J,terms,X,label,w);out.append(dict(seed=seed,**e,gradient_independent_autograd_max_error=exact))
        for row in e['sample_groups']:csv.append(dict(seed=seed,**row))
        equalratio=float(G.max()/G.min());WG=weights*G
        # Constraints may be nonbinding; equality is not required for sqrt balancing.
        design.append(dict(seed=seed,gamma=.5,epsilon=eps,counts=val(counts),G=val(G),G_total=float(G.sum()),
            group_average_gradients=val(G/counts),raw_weights=val(raw),direct_clipped_before_mean=val(raw.clamp(1/3,3)),normalization_scalar=c,
            final_group_weights=val(weights),protected_small_groups=val(protected_group),predicted_weighted_G=val(WG),
            G_max_min_ratio_before=equalratio,G_max_min_ratio_after=float(WG.max()/WG.min()),group_weight_ratio=float(weights.max()/weights.min()),
            sample_mean_weight=float(w.mean()),global_effective_sample_size=ess,N=len(w),group_ESS=val(counts),
            exact_equalization=False,reason='gamma .5 intentionally partial; cannot interpret total-gradient sample-group balancing as equal branch gradients'))
        save(f'weights/seed_{seed}.pt',dict(weights=w,labels=label,group_weights=weights,train_feature_sha256=thash(data['features']),train_target_sha256=thash(data['target']),initial_state_signature=m.signature(),seed=seed))
        save(f'initial_diagnostics/seed_{seed}.pt',dict(branch_gradients=J,loss_terms=terms,residuals=X,labels=label,weights=w))
        man.append(dict(seed=seed,A_initial=str(HIST/f'formal/seed_{seed}/D/initial_state.pt'),B_initial=str(HIST/f'formal/seed_{seed}/D/initial_state.pt'),C_initial=str(HIST/f'formal/seed_{seed}/control/initial_state.pt'),
            A_B_initial_sha256=sha(HIST/f'formal/seed_{seed}/D/initial_state.pt'),C_initial_sha256=sha(HIST/f'formal/seed_{seed}/control/initial_state.pt'),
            initial_tensor_signatures=m.signature(),paired_C_tensor_equal=all(torch.equal(t,load(HIST/f'formal/seed_{seed}/control/initial_state.pt')[k]) for k,t in m.state_dict().items()),
            historical_batch_path=str(HIST/f'formal/seed_{seed}/D/batch_indices.pt'),batch_sha256=thash(load(HIST/f'formal/seed_{seed}/D/batch_indices.pt'))))
        audit.append(dict(seed=seed,weight_min=float(w.min()),weight_max=float(w.max()),weight_ratio=float(w.max()/w.min()),mean=float(w.mean()),ESS=ess,passed=True))
        print('WEIGHTS',seed,counts.tolist(),weights.tolist(),'G',G.tolist(),'ESS',ess,flush=True)
    write('initial_residual_exposure.json',dict(rows=out,source='only saved train.pt and D initial checkpoints',parameter_coordinate='true2054sharedparameters',grouping='argmax initial dLk/du, fixed thereafter',preprocessing_CPU_seconds=time.perf_counter()-st))
    csvwrite('initial_residual_exposure.csv',csv)
    write('balancing_weight_design.json',dict(rows=design,algorithm='fixed gamma .5 inverse group total-gradient mass; bounded mean projection',grouping_protocol_sha256=sha(OUT/'residual_grouping_protocol.md'),weights_frozen=True,no_weight_search=True))
    write('balancing_weight_audit.json',dict(passed=True,rows=audit,allowed_data_paths=[str(HIST/'datasets/train.pt')],validation_test_OOD_used_for_weights=False,weight_only_training_loss=True,
          code_source_sha256=sha(CODE/'prepare.py'),model_loss_unchanged=True,training_groups_frozen=True))
    write('initialization_manifest.json',dict(rows=man))
    write('protocol_audit.json',dict(date='2026-11-27',seeds=CFG['seeds'],history_config=CFG,history_config_sha256=sha(ROOT/'6dof/src/ms_se3_deeplie_step1c/config_v1.json'),
        groups=dict(A='original D',B='same D fixed train sample weights',C='unchanged single nonlinear SPD control'),
        steps=CFG['train']['steps'],batch_size=CFG['train']['batch_size'],record_steps=[0,60,150,300,450,600],validation_selection_steps=[0]+list(range(50,601,50)),
        device='physical CUDA1 only',precision='float64',weights_pretraining_frozen=True,grouping_protocol_sha256=sha(OUT/'residual_grouping_protocol.md'),
        actual_new_code_location=str(CODE),actual_new_output_location=str(OUT),reason_for_independent_package='Avoid adding code under the frozen v1 package; user locations were suggestions.',
        changes_relative_history=['B sample weights only within this paired experiment','CPU to physical CUDA1 for every A/B/C run','extra read-only diagnostic callbacks and snapshots; no extra optimizer steps','Adam foreach=False to preserve single-tensor update semantics across devices'],
        no_new_data_generation=True,test_selection=False))
    write('pretraining_design_lock.json',dict(files={str(p.relative_to(ROOT)):sha(p) for p in [OUT/'residual_grouping_protocol.md',OUT/'balancing_weight_design.json',OUT/'balancing_weight_audit.json',OUT/'protocol_audit.json']+list((OUT/'weights').glob('*.pt'))},locked_before_smoke_and_formal=True))
if __name__=='__main__':main()
