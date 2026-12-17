"""Run the seed101 smoke and continue the same optimizer to exactly 5000 updates."""
from collections import Counter
import csv
import json
import os
import subprocess
import time

from shared import *
from augmentation import orient_windows


def action_audit(m, train, settings):
    m = m.cpu().double().eval().requires_grad_(False)
    transforms = prior.chart_transforms(m.normalizer.center)
    eye = torch.eye(4,dtype=torch.double)
    identity = (transforms == eye).flatten(1).all(1)
    assert identity.sum()==1
    sampled = np.random.default_rng(101).choice(len(train['T']),128,replace=False)
    T = train['T'][sampled]
    H = transforms[~identity][torch.arange(len(T))%23]
    augmented = H @ T
    assert ((T-augmented).abs().amax(dim=(1,2))>1e-6).all()
    X = m.normalizer.features(T)
    X2 = m.normalizer.features(augmented)
    assert ((X-X2).abs().amax(dim=1)>1e-6).all()
    transformed_input = (m.normalizer.left(H) @ m.normalizer.pose(T))
    expected = torch.cat((transformed_input[:,:3,3],transformed_input[:,:3,:3].flatten(1)),dim=1)
    target = torch.cat((transformed_input[:,:3,3],transformed_input[:,:3,:2].flatten(1)),dim=1)
    assert torch.allclose(expected,X2,rtol=0,atol=1e-10)
    assert torch.allclose(target,m.normalizer.target(augmented),rtol=0,atol=1e-10)
    inverse_error = float((m.motion_matrix(inverse(H))@m.motion_matrix(H)-torch.eye(16,dtype=torch.double)).abs().max())
    assert inverse_error<=settings['evaluation']['smoke']['math_max_abs']
    tests = prior.check_augmentation(train,m,settings)
    return dict(tests, nonidentity_input_samples=len(T),identity_present=True,inverse_error=inverse_error,
                feature_target_audit='expected normalized homogeneous multiplication matched encoder features and decoder target')


def save_checkpoint(model,opt,rng,step,hashes,device,train):
    key = f'step{step:04d}.pt'
    path = OUT/'checkpoints'/key
    assert not path.exists()
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,seed=101,scene='office_0',method='C2',
                    chart_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None,
                    protocol_sha256=sha(CONFIG),schedule_sha256=hashes['sample_schedule.npz'],
                    initialization_sha256=hashes['C1/step0000.pt']),path)
    loaded, ck = model_from(path,train)
    restored = torch.optim.Adam(loaded.parameters(),lr=.001)
    restored.load_state_dict(ck['optimizer'])
    assert historic_run.digest_state(loaded.state_dict())==historic_run.digest_state(model.state_dict())
    assert restored.state_dict()['param_groups']==opt.state_dict()['param_groups']
    assert {int(v['step']) for v in restored.state.values()}=={step}
    return dict(step=step,path=str(path.relative_to(ROOT)),sha256=sha(path),standalone_reload=True)


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cfg = read(CONFIG)
    assert old.git('rev-parse','HEAD') == cfg['base_commit']
    start = time.perf_counter()
    prior_state = inventory()
    inputs = verify_inputs(cfg)
    write('historical_input_manifest.json',dict(sha256=inputs))
    write('history_metadata_before.json',prior_state)
    write('protocol_lock.json',cfg)
    train,val = usable_data(cfg)
    settings = read(old.A6/'protocol.json')
    assert sha(old.A6/'protocol.json')==sha(SIX/'configs/step6A_relative_sequence_v1/protocol.json')
    params = settings['training']
    assert (params['steps'],params['batch'],params['optimizer'],params['learning_rate'],params['clip'])==(5000,96,'Adam',.001,10)
    assert params['loss_weights']==dict(reconstruction=1,metric=.1,variance_floor=.1,lie_equivariance_C_only=1)
    model,init = model_from(BASE/'C1/step0000.pt',train)
    final = checkpoint(BASE/'C1/step5000.pt')
    for ck,step in ((init,0),(final,5000)):
        assert (ck['scene'],ck['seed'],ck['step'],ck['method'])==('office_0',101,step,'C1')
        assert ck['protocol_sha256']==sha(old.A6/'protocol.json') and ck['schedule_sha256']==cfg['assets']['sample_schedule.npz']
    info = read(BASE/'C1/summary.json')
    assert historic_run.digest_state(model.state_dict())==info['initial_digest']
    assert model.parameter_counts()==info['parameter_counts']
    assert not init['optimizer']['state']
    assert all(torch.equal(model.normalizer.state_dict()[k],v) for k,v in
               PoseRepresentation('C',**normalizer(train)).normalizer.state_dict().items())
    logs = [json.loads(line) for line in (BASE/'C1/training.jsonl').read_text().splitlines()]
    assert [v['step'] for v in logs]==list(range(1,5001))
    pools = window_pool(train,'train')
    val_pools = window_pool(val,'val')
    with np.load(BASE/'sample_schedule.npz',allow_pickle=False) as data:
        ids = {k:data[k] for k in data.files}
    assert {k:v.shape for k,v in ids.items()}==dict(adjacent_ids=(5000,96),long_k2_ids=(5000,16),
        long_k3_ids=(5000,16),long_k5_ids=(5000,16))
    for slot,k in enumerate((2,3,5)):
        assert np.array_equal(pools[k][0][ids[f'long_k{k}_ids'],0],pools[1][0][ids['adjacent_ids'][:,48+16*slot:64+16*slot],0])
    write('asset_hash_audit.json',dict(expected_hashes=cfg['assets'], all_match=True, history_input_count=len(inputs),
        steps_in_historical_log=len(logs),schedule_shapes={k:list(v.shape) for k,v in ids.items()},
        initial_state_digest=info['initial_digest'],params=model.parameter_counts(),training_from_historical_protocol=params))
    write('c2_augmentation_audit.json',action_audit(model_from(BASE/'C1/step0000.pt',train)[0],train,settings))
    torch.manual_seed(101)
    device = torch.device('cpu')
    resource_snapshot = dict(
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                                    '--format=csv,noheader'],text=True).splitlines(),
        compute_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
                                                  '--format=csv,noheader'],text=True).splitlines())
    model.to(device)
    opt = torch.optim.Adam(model.parameters(),lr=params['learning_rate'])
    assert opt.state_dict()==init['optimizer']
    tensors = historic_run.pack(pools,train['T'].to(dtype=torch.float32,device=device))
    # Historical checkpoints store the PoseNormalizer buffers in float32. The
    # transform pivot is computed from the same unrounded historical TRAIN center.
    H = prior.chart_transforms(normalizer(train)['center']).to(device=device,dtype=torch.float32)
    rng = np.random.default_rng(np.random.SeedSequence(101,spawn_key=(0,)))
    (OUT/'checkpoints').mkdir(exist_ok=False)
    counts = Counter()
    curves = []
    artifacts = []
    cols = ['step','loss','reconstruction','metric','variance_floor','mean_variance','base_eq','extra_eq','grad_norm']
    train_start = time.perf_counter()
    with (OUT/'training_log.csv').open('x',newline='') as log, (OUT/'augmentation_schedule.csv').open('x') as replay:
        writer = csv.writer(log,lineterminator='\n')
        writer.writerow(cols)
        tlog = csv.writer(replay,lineterminator='\n')
        tlog.writerow(['step',*(f'adjacent_slot_{j}_Q' for j in range(96))])
        for step, adj_ids in enumerate(ids['adjacent_ids'],1):
            unique, slots = np.unique(adj_ids,return_inverse=True)
            idx = rng.integers(24,size=len(unique))[slots]
            tlog.writerow([step,*idx])
            counts.update(map(int,idx.tolist()+idx[48:].tolist()))
            batch = orient_windows(tensors[1][adj_ids],H,idx)
            extra = {k:orient_windows(tensors[k][ids[f'long_k{k}_ids'][step-1]],H,idx[48+i*16:64+i*16])
                     for i,k in enumerate((2,3,5))}
            if step==1:
                assert not torch.equal(batch,tensors[1][adj_ids])
                for i,(k,seq) in enumerate(extra.items()):
                    assert torch.equal(seq[:,:2],batch[48+i*16:64+i*16])
            opt.zero_grad(set_to_none=True)
            loss,p,eq0,eq1 = historic_run.losses(model,'C1',batch,extra,params)
            vals = torch.stack([loss,p['reconstruction'],p['metric'],p['variance_floor'],p['mean_variance'],eq0,eq1])
            if not bool(torch.isfinite(vals).all()):
                raise FloatingPointError(f'Nonfinite losses at step {step}')
            if step==1:
                threshold = settings['evaluation']['smoke']['eq_gradient_min']
                for eq in (eq0,eq1):
                    grads = torch.autograd.grad(eq,list(model.encoder.parameters()),retain_graph=True)
                    assert float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())>threshold
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(),params['clip'],error_if_nonfinite=True)
            opt.step()
            if not all(bool(torch.isfinite(q).all()) for q in model.parameters()):
                raise FloatingPointError(f'Nonfinite parameters after step {step}')
            writer.writerow((step,*vals.detach().tolist(),float(gn)))
            if step==100 or step % params['validate_every']==0:
                curves.append(dict(step=step,**evaluate(model,train,val,val_pools,full=False)))
            if step in cfg['checkpoints']:
                artifacts.append(save_checkpoint(model,opt,rng,step,cfg['assets'],device,train))
                log.flush()
                replay.flush()
                print(f'C2 update {step}, loss {float(loss.detach()):.6f}',flush=True)
            if step==100:
                j = jacobian_audit(model,val['T'])
                a = action_audit(model_from(OUT/'checkpoints/step0100.pt',train)[0],train,settings)
                passed = not historic_run.eval_collapse(curves[-1],j) and j['fd_max']<=settings['evaluation']['smoke']['jacobian_fd_abs']
                write('smoke_report.json',dict(pass_gate=bool(passed),updates_consumed=100,jacobian=j,algebra=a,
                    checkpoint=artifacts[-1],finite_loss_gradients=True))
                assert passed,'Smoke numerical preconditions failed'
    write('checkpoint_manifest.json',dict(checkpoints=artifacts))
    write('augmentation_exposure.json',dict(q_counts={str(k):counts[k] for k in range(24)},total=sum(counts.values()),
        adjacent_exposures=5000*96,long_exposures=5000*48,schedule_sha256=sha(OUT/'augmentation_schedule.csv'),
        distinct_updates=5000,train_rng=rng.bit_generator.state))
    assert sum(counts.values())==5000*144 and len(counts)==24
    write('validation_curve.json',curves)
    assert inventory()==prior_state
    assert all(sha(ROOT/p)==h for p,h in inputs.items())
    write('execution_resources.json',dict(training_device='CPU',torch_threads=2, gpu_used=False,
        gpu_at_start=resource_snapshot,training_peak_gpu_mib=None,total_seconds=time.perf_counter()-start,
        training_seconds=time.perf_counter()-train_start, actual_optimizer_updates=5000))
    print('Exactly 5000 updates; history hashes unchanged.',flush=True)


if __name__=='__main__':
    run()
