"""Replay the preserved C2 Q schedule on the original Step6A GPU index."""
from collections import Counter
import csv
import os
import subprocess
import time

from gpu_common import BASE, CONFIG, OUT, ROOT, CPU, historical as h, verify_inputs, write, inventory
from shared import np, torch, old, read, sha, window_pool, normalizer, model_from, historic_run, evaluate, jacobian_audit
from train import action_audit
from augmentation import orient_windows


def nvidia(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True).strip()


def resource(cfg):
    gpu_uuid=cfg['gpu_uuid']
    desc=nvidia('-i',gpu_uuid,'--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version,uuid','--format=csv,noheader,nounits')
    idx,name,total,used,load,driver,uuid=[v.strip() for v in desc.split(',')]
    apps=nvidia('--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader')
    idle=not any(line.startswith(gpu_uuid+',') for line in apps.splitlines()) and int(load)==0 and int(used)<128
    return dict(physical_gpu=int(idx),name=name,total_mib=int(total),used_mib=int(used),
                utilization_pct=int(load),driver=driver,uuid=uuid,compute_processes=apps.splitlines(),
                historical_model_and_index_match=(name,int(idx))==(cfg['gpu_model'],cfg['physical_gpu_index']),
                eligible=idle and int(total)-int(used)>4096)


def save_checkpoint(model, opt, step, cfg, train):
    path=OUT/'checkpoints'/f'step{step:04d}.pt'
    assert not path.exists()
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,seed=101,scene='office_0',method='C2-GPU',
                    protocol_sha256=sha(CONFIG),cuda_rng=torch.cuda.get_rng_state(),torch_rng=torch.get_rng_state(),
                    schedule_sha256=cfg['asset_sha256']['window_schedule'],
                    augmentation_schedule_sha256=cfg['asset_sha256']['q_replay'],
                    initialization_sha256=cfg['asset_sha256']['C1_start']),path)
    loaded,ck=model_from(path,train)
    assert historic_run.digest_state(loaded.state_dict())==historic_run.digest_state(model.state_dict())
    assert {int(v['step']) for v in ck['optimizer']['state'].values()}=={step}
    restored=torch.optim.Adam(loaded.parameters(),lr=.001)
    restored.load_state_dict(ck['optimizer'])
    assert restored.state_dict()['param_groups']==opt.state_dict()['param_groups']
    return dict(step=step,path=str(path.relative_to(ROOT)),sha256=sha(path),standalone_reload=True)


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cfg=read(CONFIG)
    assert old.git('rev-parse','HEAD')==cfg['base_commit']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==cfg['gpu_uuid']
    initial=inventory()
    inputs,paths=verify_inputs(cfg)
    snapshot=resource(cfg)
    write('gpu_preflight_snapshot.json',snapshot)
    write('protocol_lock.json',cfg)
    assert snapshot['eligible'] and snapshot['historical_model_and_index_match'],'No eligible matching idle GPU'
    previous=read(CPU/'protocol_lock.json')
    settings=read(old.A6/'protocol.json')
    params=settings['training']
    assert params==read(CPU/'asset_hash_audit.json')['training_from_historical_protocol']
    assert cfg['budget']==params['steps']==5000 and previous['checkpoints']==[100,500,1000,2000,3000,4000,5000]
    train,val=h.usable_data(previous)
    pools=window_pool(train,'train')
    vp=window_pool(val,'val')
    with np.load(paths['window_schedule'],allow_pickle=False) as data:
        ids={k:data[k] for k in data.files}
    assert {k:v.shape for k,v in ids.items()}==dict(adjacent_ids=(5000,96),long_k2_ids=(5000,16),long_k3_ids=(5000,16),long_k5_ids=(5000,16))
    with paths['q_replay'].open(newline='') as f:
        reader=csv.reader(f)
        assert next(reader)==['step',*(f'adjacent_slot_{j}_Q' for j in range(96))]
        replay=np.asarray([list(map(int,row)) for row in reader])
    assert replay.shape==(5000,97) and np.array_equal(replay[:,0],np.arange(1,5001))
    q=replay[:,1:]
    assert q.min()==0 and q.max()==23
    for adj,Q in zip(ids['adjacent_ids'],q):
        assert len(np.unique(adj))==len(np.unique(np.column_stack((adj,Q)),axis=0))
    for i,k in enumerate((2,3,5)):
        assert np.array_equal(pools[k][0][ids[f'long_k{k}_ids'],0],pools[1][0][ids['adjacent_ids'][:,48+16*i:64+16*i],0])
    counts=Counter(map(int,np.concatenate((q,q[:,48:]),axis=1).ravel()))
    assert {str(k):counts[k] for k in range(24)}==read(CPU/'augmentation_exposure.json')['q_counts']
    write('augmentation_schedule_verification.json',dict(replayed_file=str(paths['q_replay'].relative_to(ROOT)),
        sha256=sha(paths['q_replay']),rows=len(q),q_exposures=sum(counts.values()),q_counts={str(k):counts[k] for k in range(24)},
        same_window_q_per_batch=True,long_prefix_alignment=True,source='direct CPU CSV replay'))
    model,init=model_from(paths['C1_start'],train)
    assert (init['scene'],init['seed'],init['step'],init['method'])==('office_0',101,0,'C1')
    assert init['schedule_sha256']==sha(paths['window_schedule']) and not init['optimizer']['state']
    initial_digest=historic_run.digest_state(model.state_dict())
    assert initial_digest==read(CPU/'asset_hash_audit.json')['initial_state_digest']
    write('asset_hash_audit.json',dict(all_hashes_match=True,sha256=inputs,initial_state_digest=initial_digest,
        optimizer_initial_empty=True,historical_training=params))
    write('history_metadata_before.json',initial)
    write('c2_augmentation_audit.json',action_audit(model_from(paths['C1_start'],train)[0],train,settings))
    final_snapshot=resource(cfg)
    assert final_snapshot['eligible'] and final_snapshot['historical_model_and_index_match'],'GPU became busy during preflight'
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==cfg['gpu_model']
    name=cfg['gpu_uuid']
    torch.manual_seed(101)
    device=torch.device('cuda:0')
    precision=dict(parameter_dtype=str(next(model.parameters()).dtype),amp_used=False,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        historical_C1='Float32; source does not set AMP or TF32. Runtime flags were not archived.',
        historical_C2_CPU='Float32; source does not set AMP. TF32 does not apply to CPU.')
    write('gpu_environment.json',dict(snapshot=final_snapshot,full_nvidia_smi=nvidia(),process_device='cuda:0',
         torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),precision=precision,
         cpu_threads=torch.get_num_threads()))
    model.to(device)
    opt=torch.optim.Adam(model.parameters(),lr=params['learning_rate'])
    assert opt.state_dict()==init['optimizer']
    tensors=historic_run.pack(pools,train['T'].to(device=device,dtype=torch.float32))
    H=h.prior.chart_transforms(normalizer(train)['center']).to(device=device,dtype=torch.float32)
    ids={key:torch.as_tensor(values,device=device) for key,values in ids.items()}
    draw=torch.as_tensor(q,device=device)
    torch.cuda.reset_peak_memory_stats(device)
    (OUT/'checkpoints').mkdir(exist_ok=False)
    checkpoints,curves=[],[]
    writer_fields=['step','loss','reconstruction','metric','variance_floor','mean_variance','base_eq','extra_eq',
                   'grad_norm','learning_rate','gpu_allocated_mib','gpu_reserved_mib','elapsed_seconds']
    start=time.perf_counter()
    with (OUT/'training_log.csv').open('x',newline='') as log,(OUT/'gpu_samples.csv').open('x',newline='') as samples:
        writer=csv.writer(log,lineterminator='\n')
        sw=csv.writer(samples,lineterminator='\n')
        writer.writerow(writer_fields)
        sw.writerow(['step','physical_used_mib','gpu_utilization_pct'])
        for step,adj in enumerate(ids['adjacent_ids'],1):
            idx=draw[step-1]
            batch=orient_windows(tensors[1][adj],H,idx)
            extra={k:orient_windows(tensors[k][ids[f'long_k{k}_ids'][step-1]],H,idx[48+i*16:64+i*16])
                   for i,k in enumerate((2,3,5))}
            if step==1:
                assert not torch.equal(batch,tensors[1][adj])
                for i,seq in enumerate(extra.values()):
                    assert torch.equal(seq[:,:2],batch[48+i*16:64+i*16])
            opt.zero_grad(set_to_none=True)
            loss,p,eq0,eq1=historic_run.losses(model,'C1',batch,extra,params)
            vals=torch.stack([loss,p['reconstruction'],p['metric'],p['variance_floor'],p['mean_variance'],eq0,eq1])
            if not bool(torch.isfinite(vals).all()):
                raise FloatingPointError(f'Nonfinite losses at step {step}')
            if step==1:
                for eq in (eq0,eq1):
                    grads=torch.autograd.grad(eq,list(model.encoder.parameters()),retain_graph=True)
                    assert float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())>settings['evaluation']['smoke']['eq_gradient_min']
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),params['clip'],error_if_nonfinite=True)
            opt.step()
            if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise FloatingPointError(f'Nonfinite weights at step {step}')
            writer.writerow((step,*vals.detach().tolist(),float(gn),opt.param_groups[0]['lr'],
                             torch.cuda.memory_allocated()/2**20,torch.cuda.memory_reserved()/2**20,time.perf_counter()-start))
            if step==1 or step%100==0:
                stats=nvidia('-i',name,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits').split(',')
                sw.writerow([step,*[s.strip() for s in stats]])
                samples.flush()
                log.flush()
            if step==100 or step%params['validate_every']==0:
                # Match CPU history's evaluation backend throughout.
                evaluated=model_from_state(model,train)
                curves.append(dict(step=step,**evaluate(evaluated,train,val,vp,full=False)))
            if step in previous['checkpoints']:
                checkpoints.append(save_checkpoint(model,opt,step,cfg,train))
                print(f'GPU update {step}, loss {float(loss.detach()):.8f}',flush=True)
            if step==100:
                j=jacobian_audit(evaluated,val['T'])
                a=action_audit(model_from(OUT/'checkpoints/step0100.pt',train)[0],train,settings)
                passed=not historic_run.eval_collapse(curves[-1],j) and j['fd_max']<=settings['evaluation']['smoke']['jacobian_fd_abs']
                write('smoke_report.json',dict(passed=bool(passed),updates_in_budget=100,jacobian=j,algebra=a))
                assert passed,'Smoke numerical checks failed'
    seconds=time.perf_counter()-start
    write('checkpoint_manifest.json',dict(checkpoints=checkpoints))
    write('validation_curve.json',curves)
    write('execution_resources.json',dict(updates=5000,seconds=seconds,device=cfg['gpu_model'],
        physical_gpu=cfg['physical_gpu_index'],peaked_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peaked_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    assert inventory()==initial and all(sha(ROOT/p)==d for p,d in inputs.items())
    print('GPU run complete: 5000 updates, protected input hashes verified',flush=True)


def model_from_state(model,train):
    m=h.PoseRepresentation('C',**normalizer(train))
    m.load_state_dict(model.state_dict(),strict=True)
    return m.eval().requires_grad_(False)


if __name__=='__main__':
    run()
