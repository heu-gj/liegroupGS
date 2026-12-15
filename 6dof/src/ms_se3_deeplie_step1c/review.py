"""Independent persisted-artifact fairness and leakage review; no optimization."""
import json,math
import torch
from .common import setup,config,CODE,OUT,ROOT,sha,thash,write,check_lock
from .data import load,features
from .model import Predictor
from .metrics import errors,aggregate
from ms_se3_deeplie_v1.se3_ops import se3_log,se3_exp,inverse


def main():
    setup();cfg=config();check_lock();rows=[];issues=[]
    locked=json.loads((OUT/'pretraining_source_lock.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in locked['files'].items())
    selection=json.loads((OUT/'selection_lock.json').read_text())
    assert all(sha(OUT/p)==h for p,h in selection['checkpoints'].items())
    train=load(OUT/'datasets/train.pt');val=load(OUT/'datasets/val.pt');test=load(OUT/'datasets/test.pt')
    dset={'train':train,'val':val,'test':test};dscheck={}
    for n,d in dset.items():
        f=features(d['observations'],torch.tensor([math.radians(15)]*3+[.2]*3))
        assert torch.equal(f,d['features'])
        assert thash(f)==d['generation']['feature_tensor_sha256']
        # Independent inversion recovers the exact right noise, not an input.
        e=se3_log(inverse(d['target'])[:,None]@d['observations'])
        maxerr=float((d['target'][:,None]@se3_exp(e)-d['observations']).abs().max())
        assert maxerr<1e-9
        dscheck[n]=dict(feature_reconstruction_exact=True,right_noise_roundtrip_max=maxerr,
            generation_seed=d['generation']['seed'],target_sha256=thash(d['target']),noise_finite=bool(torch.isfinite(e).all()))
    supported={}
    for group in cfg['data']['test_groups']:
        ix=[i for i,m in enumerate(test['metadata']) if m['group']==group]
        X=se3_log(test['target'][ix]);r=torch.rad2deg(X[:,:3].norm(dim=-1));v=X[:,3:].norm(dim=-1)
        axis=X[:,:3]/X[:,:3].norm(dim=-1,keepdim=True).clamp_min(1e-30);direction=X[:,3:]/v[:,None].clamp_min(1e-30)
        supported[group]=dict(n=len(ix),true_rotation_deg=[float(r.min()),float(r.max())],true_twist_translation_m=[float(v.min()),float(v.max())],
            rotation_axis_max_abs_range=[float(axis.abs().max(-1).values.min()),float(axis.abs().max(-1).values.max())],
            translation_direction_max_abs_range=[float(direction.abs().max(-1).values.min()),float(direction.abs().max(-1).values.max())])
    assert supported['ood_axes']['rotation_axis_max_abs_range'][1]<=.80000001
    assert supported['ood_directions']['translation_direction_max_abs_range'][1]<=.80000001
    formal_steps=0
    for seed in cfg['seeds']:
        records={}
        for name in cfg['models']:
            folder=OUT/'formal'/f'seed_{seed}'/name
            launch=json.loads((folder/'launch.json').read_text());summary=json.loads((folder/'summary.json').read_text())
            log=[json.loads(l) for l in (folder/'steps.jsonl').read_text().splitlines()]
            vs=json.loads((folder/'validation.json').read_text());batches=torch.load(folder/'batch_indices.pt',map_location='cpu',weights_only=False)
            assert len(log)==cfg['train']['steps'] and [r['step'] for r in log]==list(range(1,601))
            assert all(r['nonfinite']==0 and r['SPD_eigen_min']==1 and r['SPD_eigen_max']==1 and r['SPD_condition']==1 for r in log)
            assert all(math.isfinite(r['preclip_gradient_norm']) and r['preclip_gradient_norm']<=10000 for r in log)
            assert thash(batches)==launch['batch_sha256']==summary['batch_sha256']
            best=min(vs['rows'],key=lambda r:r['metrics']['ID_macro']['joint'])
            assert best['step']==summary['selected_step']
            cp=torch.load(folder/'selected.pt',map_location='cpu',weights_only=False)
            assert cp['step']==best['step']
            init=torch.load(folder/'initial_state.pt',map_location='cpu',weights_only=False);m=Predictor(cfg,seed);m.load_state_dict(init)
            assert m.signature()==launch['initial_signature']
            saved=torch.load(OUT/'evaluation'/f'seed_{seed}'/name/'predictions.pt',map_location='cpu',weights_only=False)
            ee=errors(saved['true'],saved['predicted'])
            assert all(torch.equal(v,saved['errors'][k]) for k,v in ee.items())
            assert torch.equal(saved['true'],test['target'])
            met=aggregate(ee,test['metadata']);orig=json.loads((OUT/'evaluation'/f'seed_{seed}'/name/'metrics.json').read_text());assert met==orig
            formal_steps+=len(log)
            records[name]=launch
            rows.append(dict(seed=seed,model=name,steps=len(log),parameters=m.count(),selected_step=best['step'],
                best_validation_recomputed=True,metric_recomputed=True,batch_and_initial_hashes_valid=True,
                maximum_gradient=max(r['preclip_gradient_norm'] for r in log),clipped_count=sum(r['clipped'] for r in log),
                peak_RSS_MB=summary['peak_RSS_MB'],step_mean_seconds=summary['optimizer_step_seconds_mean'],total_seconds=summary['total_training_wall_seconds']))
        for field in ['initial_signature','batch_sha256','parameters','train_feature_sha256','val_feature_sha256','steps','batch','config_sha256']:
            assert records['D'][field]==records['control'][field],field
    assert (OUT/'datasets/test.pt').stat().st_mtime_ns>(OUT/'selection_lock.json').stat().st_mtime_ns
    expected=3840
    tiny_steps=sum(len((OUT/'learnability_v1'/n/'steps.jsonl').read_text().splitlines()) for n in cfg['models'])
    assert formal_steps+tiny_steps==expected
    extra_model_dirs=[str(p) for p in (OUT/'formal').glob('seed_*/*') if p.is_dir() and p.name not in cfg['models']]
    assert not extra_model_dirs
    write(OUT/'fairness_review.json',dict(passed=True,rows=rows,dataset_checks=dscheck,test_support=supported,
        original_protocol_hashes_unchanged=True,training_source_lock_unchanged=True,
        identical_initialization_data_batch_optimizer_budget=True,selection_validation_only=True,
        test_generated_after_all_selection_locked=True,formal_optimizer_steps=formal_steps,tiny_optimizer_steps=tiny_steps,
        total_optimizer_steps=formal_steps+tiny_steps,trained_model_classes=['D','control'],
        no_test_hyperparameter_selection=True,SPD_frozen=True,device='cpu',dtype='float64',historical_checkpoints_deserialized=False,
        remaining_limits=['Three initialization/batch seeds share one dataset realization.',
          'D modal response and single radial pseudo-Huber cannot be identical away from matching points.',
          'Large true motion is not necessarily a large supervision residual.',
          'CPU wall timings include file writes and operating-system variability; profiling covers supported FLOPs only.']))
    print('FAIRNESS_REVIEW_PASS',formal_steps,tiny_steps,flush=True)
if __name__=='__main__':main()
