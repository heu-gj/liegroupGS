"""Check the six frozen C1 assets and existing C2 assets without any training."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
SOURCE=Path('/shares2/zhangqun/LiePoseGS')
SIX=SOURCE/'6dof'
A6=SIX/'outputs/MS_SE3_DeepLie/step6A_relative_sequence_v1'
PRE=SIX/'outputs/se3_deeplie_pretrain_v1'
OUT=ROOT/'6dof/results'/Path(__file__).resolve().parent.name
BASELINE='229f03b00edc138f18ca17e7ed33b582253fed80'
CELLS=[(scene,seed) for scene in ('office_0','office_1') for seed in (101,202,303)]
sys.path.insert(0,str(SIX/'scripts/step6A_relative_sequence_v1'))
import core

HASHES={}


def gate(value,reason):
    if not value:
        raise ValueError(reason)


def checked(path,expected):
    actual=core.sha(path)
    HASHES[str(path)]={'expected':expected,'observed':actual,'match':actual==expected}
    gate(actual==expected,f'SHA-256 mismatch: {path}')
    return path


def read(path):
    return json.loads(path.read_text())


def write(name,value):
    with (OUT/name).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def git(path,*args):
    return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()


def write_table(name,rows):
    with (OUT/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def receipt(path):
    return read(path)


def check_poses(index,manifest,probe):
    result={}
    for scene in ('office_0','office_1'):
        train,val=(index[scene,split] for split in ('train','val'))
        gate(not set(train['id'])&set(val['id']),f'{scene}: frame ID overlap')
        gate(not set(train['trajectory'])&set(val['trajectory']),f'{scene}: trajectory overlap')
        gate(tuple(sorted(set(val['trajectory'])))==('traj_005','traj_016','traj_019'),f'{scene}: unexpected validation')
        d={}
        for split,group in (('train',train),('val',val)):
            T=group['T']; R=T[:,:3,:3]
            gate(bool(torch.isfinite(T).all()),f'{scene} {split}: non-finite pose')
            orth=float((R.transpose(-1,-2)@R-torch.eye(3,dtype=T.dtype)).abs().max())
            det=float((torch.linalg.det(R)-1).abs().max())
            gate(max(orth,det)<1e-7 and bool((T[:,3]==T.new_tensor([0,0,0,1])).all()),f'{scene} {split}: invalid SE(3)')
            packed=core.window_pool(group,split)
            frozen=[r for r in probe if (r['scene'],r['split'])==(scene,split)]
            gate(core.manifest_rows(scene,split,group,packed)==frozen,f'{scene} {split}: probe window drift')
            d[split]=dict(poses=len(T),frame_ids=group['id'].tolist(),trajectories=sorted(set(group['trajectory'])),
                pose_fingerprint=hashlib.sha256(T.numpy().tobytes()).hexdigest(),orthogonality_error=orth,det_error=det)
        gate(not set(map(tuple,train['T'].flatten(1).tolist()))&set(map(tuple,val['T'].flatten(1).tolist())),
             f'{scene}: exact repeated train/val pose')
        n=core.normalizer(train)
        result[scene]=dict(d,source_provenance=manifest['sources'][scene],
            normalizer=dict(center=n['center'].tolist(),scale=float(n['scale'])),
            independent_trajectories=True,manifest_window_parity=True)
    gate(result['office_0']['train']['pose_fingerprint']!=result['office_1']['train']['pose_fingerprint'] and
         result['office_0']['val']['pose_fingerprint']!=result['office_1']['val']['pose_fingerprint'],
         'Identical pose arrays across scenes')
    return result


def ck_meta(path,expected,train):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    found=tuple(ck[k] for k in ('scene','seed','step','method'))
    gate(found==expected,f'Checkpoint identity mismatch: {path}: {found}')
    model=core.PoseRepresentation('C',**core.normalizer(train))
    normalizer={k:v.clone() for k,v in model.normalizer.state_dict().items()}
    model.load_state_dict(ck['model'],strict=True)
    gate(all(torch.isfinite(p).all() for p in model.state_dict().values()),f'Nonfinite checkpoint: {path}')
    gate(all(torch.equal(v,model.normalizer.state_dict()[k]) for k,v in normalizer.items()),f'TRAIN normalizer mismatch: {path}')
    groups=ck['optimizer']['param_groups']
    gate(len(groups)==1 and groups[0]['lr']==.001,f'Adam param group mismatch: {path}')
    states=ck['optimizer']['state']
    steps={int(s['step']) for s in states.values()}
    gate(steps==({found[2]} if found[2]>0 else set()),f'Adam update mismatch: {path}')
    return ck,model,dict(scene=found[0],seed=found[1],step=found[2],method=found[3],path=str(path),
        sha256=HASHES[str(path)]['observed'],train_normalizer_matches=True,cpu_load=True,adam_steps=sorted(steps))


def digest_model(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_c1(scene,seed,train,official,ref,protocol_digest):
    cell=f'{scene}/{seed}/C1'
    item=official['runs'][cell]
    stem=f'formal/{scene}/seed{seed}'
    gate(item['path']==f'{stem}/C1',f'{cell}: wrong run path')
    folder=A6/stem/'C1'
    summary=read(checked(folder/'summary.json',ref[f'{stem}/C1/summary.json']))
    gate(tuple(summary[k] for k in ('scene','seed','step','method'))==(scene,seed,5000,'C1'),f'{cell}: summary identity')
    gate(summary['checkpoint_hashes']==item['checkpoint_hashes'],f'{cell}: checkpoint manifest drift')
    schedule=checked(folder.parent/'sample_schedule.npz',ref[f'{stem}/sample_schedule.npz'])
    schedule_digest=HASHES[str(schedule)]['observed']
    gate(schedule_digest==item['schedule_sha256']==summary['schedule_sha256'],f'{cell}: schedule linkage')
    pools=core.window_pool(train,'train')
    # Regenerate only in memory as an identity check; the historical NPZ remains the asset.
    regen=core.schedule(pools,seed,scene,5000)
    with np.load(schedule,allow_pickle=False) as z:
        keys={'adjacent_ids':(5000,96),**{f'long_k{k}_ids':(5000,16) for k in (2,3,5)}}
        gate(set(z.files)==set(keys),f'{cell}: schedule arrays')
        for name,shape in keys.items():
            gate(z[name].shape==shape and np.array_equal(z[name],regen[name]),f'{cell}: schedule mismatch {name}')
        for i,k in enumerate((2,3,5)):
            long_starts=pools[k][0][z[f'long_k{k}_ids'],0]
            adj_starts=pools[1][0][z['adjacent_ids'][:,48+i*16:64+i*16],0]
            gate(np.array_equal(long_starts,adj_starts),f'{cell}: long prefix mismatch')
    with checked(folder/'training.jsonl',ref[f'{stem}/C1/training.jsonl']).open() as f:
        log=[json.loads(line) for line in f]
    gate([r['step'] for r in log]==list(range(1,5001)),f'{cell}: incomplete training log')
    gate(all(np.isfinite(r['loss']) and np.isfinite(r['grad_norm']) for r in log),f'{cell}: nonfinite log')
    records=[]
    gate({int(k) for k in item['checkpoint_hashes']}=={0,*range(250,5001,250)},f'{cell}: missing checkpoint record')
    for step in sorted(map(int,item['checkpoint_hashes'])):
        rel=f'{stem}/C1/step{step:04d}.pt'
        ck,model,record=ck_meta(checked(A6/rel,ref[rel]),(scene,seed,step,'C1'),train)
        gate(record['sha256']==item['checkpoint_hashes'][str(step)],f'{cell}: ck receipt mismatch')
        gate(ck['schedule_sha256']==schedule_digest and ck['protocol_sha256']==protocol_digest,f'{cell}: ck lineage mismatch')
        if step==0:
            digest=digest_model(ck['model'])
            gate(digest==item['initial_digest']==summary['initial_digest'],f'{cell}: initialization digest mismatch')
        records.append(record)
    return records,dict(scene=scene,seed=seed,path=str(schedule),sha256=schedule_digest,shape={k:list(v) for k,v in keys.items()},
                       regenerated_check_only_exact=True,long_prefixes_match=True,train_only=True,log_steps=len(log))


def q_rows(path):
    with path.open(newline='') as f:
        r=csv.DictReader(f)
        return [[int(x) for x in row.values()] for row in r]


def c2_archive(train,c1,schedule):
    c1_final=next(r for r in c1 if r['step']==5000)
    c1_init=next(r for r in c1 if r['step']==0)
    q_expected='6e3876e050b3db482db0aca7432f280d24e9c4630ef1cf76244c9599a17a89f5'
    results={}; metadata=[]
    for device,suffix in (('CPU','paired'),('GPU','gpu_reproduction')):
        name=f'step6B_C2_office0_seed101_{suffix}_v1'
        local=SIX/'outputs/MS_SE3_DeepLie'/name
        committed=ROOT/'6dof/results'/name
        verification=read(committed/'delivery_verification.json')
        index=verification['archived_sha256' if device=='CPU' else 'archive_sha256']
        for f in ('checkpoint_manifest.json','protocol_lock.json','training_log.csv','decision.json','smoke_report.json',
                  'c1_vs_c2_pose_recovery.csv' if device=='CPU' else 'c1_c2_cpu_gpu_comparison.csv'):
            rel=str((committed/f).relative_to(ROOT))
            checked(committed/f,index[rel])
            checked(local/f,index[rel])
        cfg=read(local/'protocol_lock.json')
        expected=cfg['assets'] if device=='CPU' else cfg['asset_sha256']
        a,b,c=(('C1/step0000.pt','C1/step5000.pt','sample_schedule.npz') if device=='CPU' else ('C1_start','C1_final','window_schedule'))
        gate([expected[key] for key in (a,b,c)]==[c1_init['sha256'],c1_final['sha256'],schedule['sha256']],
             f'{device}: C2 protocol pairing mismatch')
        log=q_rows_steps(local/'training_log.csv')
        gate(log==list(range(1,5001)),f'{device}: C2 training log gap')
        entries=read(local/'checkpoint_manifest.json')['checkpoints']
        gate([r['step'] for r in entries]==[100,500,1000,2000,3000,4000,5000],f'{device}: unexpected checkpoint steps')
        for r in entries:
            ck,m,rec=ck_meta(checked(SOURCE/r['path'],r['sha256']),
                             ('office_0',101,r['step'],'C2' if device=='CPU' else 'C2-GPU'),train)
            gate(ck['schedule_sha256']==schedule['sha256'] and ck['initialization_sha256']==c1_init['sha256'],f'{device}: C2 lineage')
            if device=='GPU':
                gate(ck['augmentation_schedule_sha256']==q_expected,f'{device}: replay lineage')
            metadata.append(rec)
        if device=='CPU':
            q=checked(local/'augmentation_schedule.csv',q_expected)
            Q=np.asarray(q_rows(q))
            gate(Q.shape==(5000,97) and np.array_equal(Q[:,0],np.arange(1,5001)) and Q[:,1:].min()==0 and Q[:,1:].max()==23,
                 'CPU: Q replay layout mismatch')
            with np.load(schedule['path'],allow_pickle=False) as z:
                gate(all(len(np.unique(ids))==len(np.unique(np.column_stack((ids,aug)),axis=0))
                         for ids,aug in zip(z['adjacent_ids'],Q[:,1:])), 'CPU: Q repeat identity mismatch')
        expected_final=({'CPU':'44851250353d4ba9f3c1de393399b85e2b9f72bd549f162b1bbd819241df79ed',
                         'GPU':'74f6ee31c44329fdc77f249ba72b5312a3731a3b0c1b6a306366bfaf7ea2b643'})[device]
        gate(entries[-1]['sha256']==expected_final,f'{device}: unrelated C2 final checkpoint')
        results[device]=dict(status='PASS',logged_steps=len(log),checkpoint_count=len(entries),final_sha256=expected_final)
    return dict(results=results,same_seed_pair=True,independent_cells=1,replay_sha256=q_expected),metadata


def q_rows_steps(path):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    gate(all(np.isfinite(float(r['loss'])) and np.isfinite(float(r['grad_norm'])) for r in rows),f'{path}: nonfinite C2 log')
    return [int(r['step']) for r in rows]


def snapshot():
    def command(*args):
        return subprocess.check_output(['nvidia-smi',*args],text=True).strip()
    try:
        cfg=read(ROOT/'6dof/configs/step6B_C2_office0_seed101_gpu_reproduction_v1/protocol_lock.json')
        devices=[]
        for row in csv.reader(command('--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,driver_version',
                                      '--format=csv,noheader,nounits').splitlines(),skipinitialspace=True):
            i,name,uuid,total,used,free,util,driver=row
            devices.append(dict(physical_index=int(i),name=name,uuid=uuid,total_mib=int(total),used_mib=int(used),
                                free_mib=int(free),utilization_pct=int(util),driver=driver))
        apps=[dict(gpu_uuid=r[0],pid=int(r[1]),memory_mib=int(r[2])) for r in csv.reader(
            command('--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits').splitlines(),skipinitialspace=True)]
        target=next((d for d in devices if d['physical_index']==cfg['physical_gpu_index']),None)
        owned=[r for r in apps if target and r['gpu_uuid']==target['uuid']]
        matching=bool(target and target['uuid']==cfg['gpu_uuid'] and target['name']==cfg['gpu_model'])
        eligible=matching and not owned and target['utilization_pct']==0 and target['used_mib']<128 and target['free_mib']>4096
        return dict(advisory_snapshot_only=True,physical_gpu_2=target,target_compute_processes=owned,all_devices=devices,
            compute_processes_all_gpus=apps,hardware_match=matching,eligible=eligible,
            eligibility_rule='Same UUID/model/index, zero compute processes, 0% utilization, <128 MiB used, >4096 MiB free (historical GPU replay preflight)',
            CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],torch_cuda_initialized=torch.cuda.is_initialized())
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        return dict(eligible=False,error=str(exc),advisory_snapshot_only=True,torch_cuda_initialized=torch.cuda.is_initialized())


def metadata():
    result={}
    for top in (SOURCE/'3dof',SIX):
        for folder,dirs,files in os.walk(top):
            dirs[:]=[d for d in dirs if d not in ('.git','__pycache__')]
            for name in files:
                p=Path(folder)/name
                if p.suffix!='.pyc':
                    s=p.lstat()
                    result[str(p.relative_to(SOURCE))]=(s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino)
    return result


def main():
    gate(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CUDA must be hidden')
    torch.set_num_threads(2)
    gate(git(ROOT,'rev-parse','HEAD')==BASELINE,'wrong experiment baseline')
    source_before=git(SOURCE,'status','--porcelain=v1')
    original=metadata()
    rows=[]; checkpoints=[]; schedules=[]
    data={}; c2={}; first=None
    errors=(ValueError,KeyError,RuntimeError,OSError,AssertionError)
    try:
        r=receipt(A6/'delivery_verification.json')
        gate(r['passed'] and r['test_files_opened']==0 and r['test_pose_records_decoded']==0,'Unverified Step6A archive')
        receipt_ref=read(ROOT/'6dof/results/step6C1_latent_scale_multistep_audit_v1/asset_hash_audit.json')['sha256']
        gate(str((A6/'delivery_verification.json').relative_to(SOURCE)) in receipt_ref,'Step6A receipt unanchored')
        checked(A6/'delivery_verification.json',receipt_ref[str((A6/'delivery_verification.json').relative_to(SOURCE))])
        ref=r['artifact_sha256']
        protocol=read(checked(A6/'protocol.json',ref['protocol.json']))
        gate(checked(A6/'protocol.sha256',ref['protocol.sha256']).read_text().strip()==ref['protocol.json'],'Protocol digest mismatch')
        gate(core.sha(SIX/'configs/step6A_relative_sequence_v1/protocol.json')==ref['protocol.json'],'Protocol tracked copy mismatch')
        checked(SIX/'configs/step6A_relative_sequence_v1/protocol.json',ref['protocol.json'])
        gate(protocol['scenes']==['office_0','office_1'] and protocol['seeds']==[101,202,303],'Unexpected protocol cells')
        gate(protocol['training']['steps']==5000 and protocol['training']['batch']==96 and
             protocol['training']['optimizer']=='Adam' and protocol['training']['learning_rate']==.001 and
             protocol['training']['clip']==10 and protocol['training']['loss_weights']==
             dict(reconstruction=1.,metric=.1,variance_floor=.1,lie_equivariance_C_only=1.),'Unexpected Step6A settings')
        official=read(checked(A6/'training_summary.json',ref['training_summary.json']))
        probe=read(checked(A6/'probe_manifest.json',ref['probe_manifest.json']))
        anchored=read(ROOT/'6dof/results/step6B_R2_remediation_v1/source_hashes.json')
        for name in ('protocol_freeze.json','data_sampling_manifest.json'):
            p=PRE/name
            checked(p,anchored[str(p.relative_to(SOURCE))])
        frozen=read(PRE/'protocol_freeze.json')['data_sha256']
        checked(PRE/'frozen_data.pt',frozen)
        _,index,manifest=core.load_data()
        data=check_poses(index,manifest,probe)
    except errors as err:
        first=err
    for scene,seed in CELLS:
        row=dict(scene=scene,seed=seed)
        if first is not None:
            row.update(status='BLOCKED' if isinstance(first,(FileNotFoundError,KeyError)) else 'INVALID',reason=str(first))
        else:
            try:
                ck,sch=check_c1(scene,seed,index[scene,'train'],official,ref,ref['protocol.json'])
                checkpoints.extend(ck); schedules.append(sch)
                if (scene,seed)==('office_0',101):
                    c2,h=c2_archive(index[scene,'train'],ck,sch)
                    checkpoints.extend(h)
                row.update(status='PASS',initial_step=0,final_step=5000,checkpoints_verified=len(ck),sample_steps=5000,
                           training_rows=sch['log_steps'],train_poses=210,val_poses=45,
                           C2='existing_CPU_and_GPU_verified' if (scene,seed)==('office_0',101) else 'awaiting_training',
                           reason='')
            except errors as err:
                row.update(status='BLOCKED' if isinstance(err,(FileNotFoundError,KeyError)) else 'INVALID',reason=str(err))
        rows.append(row)
        print(scene,seed,row['status'],row['reason'],flush=True)
    write_table('asset_availability.csv',rows)
    write('checkpoint_metadata_audit.json',dict(checkpoints=checkpoints,existing_C2=c2))
    write('sampling_schedule_audit.json',dict(schedules=schedules,original_files_reused=True,regeneration_used_for_verification_only=True))
    required=len(CELLS)
    passed=sum(r['status']=='PASS' for r in rows)
    write('scene_seed_pairing_audit.json',dict(scene_data=data,cells=rows,frozen_pose_bundle_scope='TRAIN and VAL only',
         no_raw_test_pose_records_decoded=True,no_test_files_read=True))
    gpu=snapshot()
    write('gpu_resource_snapshot.json',gpu)
    gate(source_before==git(SOURCE,'status','--porcelain=v1') and original==metadata(),'Historical metadata/status changed')
    stable=all(core.sha(Path(p))==r['observed'] for p,r in HASHES.items())
    gate(stable and not torch.cuda.is_initialized(),'Inputs changed or CUDA initialized')
    write('asset_hash_audit.json',dict(files=HASHES,checked_count=len(HASHES),reverified_after_audit=stable,
         protected_historical_file_metadata=len(original),original_git_status_before_after_same=True))
    write('preflight_decision.json',dict(baseline=BASELINE,required=required,passed=passed,
         blocked=sum(r['status']=='BLOCKED' for r in rows),invalid=sum(r['status']=='INVALID' for r in rows),
         all_six_assets_passed=passed==required,historical_C2_verified=bool(c2),
         five_cells_strictly_paired=passed==required,physical_gpu_2_ready_at_snapshot=gpu['eligible'],
         next_action='Wait for user confirmation and recheck the historical GPU before any training',
         test_opened=False,cuda_context_initialized=False,optimizer_updates=0,training_started=False))


if __name__=='__main__':
    main()
