"""Build the Chinese diagnosis and archive lightweight verified outputs."""
import csv
import json
from shutil import copy2

from gpu_common import CPU, NAME, OUT, ROOT, SIX, CONFIG, read, sha

REQUIRED=('protocol_lock.json','gpu_environment.json','asset_hash_audit.json',
          'augmentation_schedule_verification.json','training_log.csv','checkpoint_manifest.json',
          'c1_c2_cpu_gpu_comparison.csv','multistep_equivariance.csv','global_chart_equivariance.csv',
          'pose_recovery.csv','jacobian_audit.json','decision.json','diagnosis.md')
DETAIL=('training_log.csv','checkpoint_progression.csv','equivariance_per_window.csv','global_chart_per_pose.csv',
        'execution_resources.json','validation_curve.json','protection_verification.json','gpu_samples.csv',
        'smoke_report.json','c2_augmentation_audit.json')
LABELS=('C1-GPU','C2-CPU','C2-GPU')


def rows(folder,file):
    with (folder/file).open(newline='') as f:
        return list(csv.DictReader(f))


def diagnosis(decision):
    m=decision['metrics']
    env=read(OUT/'gpu_environment.json')
    res=read(OUT/'execution_resources.json')
    history=read(OUT/'protection_verification.json')
    q=read(OUT/'augmentation_schedule_verification.json')
    changes=decision['gpu_vs_cpu_relative_delta']
    header = '| 指标 | C1-GPU | C2-CPU | C2-GPU |'
    divider = '|---|---:|---:|---:|'
    fields = [('translation_rmse_m','平移 RMSE（mm）',1000,3),
              ('rotation_rmse_deg','旋转 RMSE（°）',1,4)]
    fields.extend((f'k{k}',f'k={k} 归一化等变 RMSE',1,6) for k in (1,3,5,8,10))
    fields.extend((f'chart_{k}',f'24 朝向误差 {k}',1,6) for k in ('mean','median','p95','maximum'))
    summary=[header,divider]
    for key,label,scale,digits in fields:
        summary.append('| '+label+' | '+' | '.join(f'{scale*m[x][key]:.{digits}f}' for x in LABELS)+' |')
    chart=['| 轨迹 | C1-GPU Mean | C2-CPU Mean | C2-GPU Mean |',divider]
    for tid in ('traj_005','traj_016','traj_019'):
        chart.append('| '+tid+' | '+' | '.join(f"{m[x]['chart_mean_'+tid]:.6f}" for x in LABELS)+' |')
    jac=[header,divider]
    for key,label in (('jacobian_rank','最小 Jacobian 秩'),('condition_max','最大条件数'),('singular_min','最小奇异值'),
                      ('jacobian_fd_max','有限差分最大误差'),('motion_composition_max','组合对直接作用误差'),
                      ('validation_effective_rank','验证有效秩')):
        jac.append('| '+label+' | '+' | '.join(f'{m[x][key]:.6g}' for x in LABELS)+' |')
    cpu=rows(CPU,'training_log.csv')
    gpu=rows(OUT,'training_log.csv')
    assert [int(r['step']) for r in cpu]==[int(r['step']) for r in gpu]==list(range(1,5001))
    mean_loss={k:sum(float(r['loss']) for r in b[-100:])/100 for k,b in {'CPU':cpu,'GPU':gpu}.items()}
    largest=max(changes,key=lambda x:abs(changes[x]))
    dec=decision['outcome']
    conclus=decision['C2_GPU_vs_C1']
    pose='恢复精度仍优于 GPU C1' if conclus['pose_improves'] else '恢复优势未完整复现'
    temporal='k=3 和 k=5 的归一化误差仍高于 C1' if conclus['both_k3k5_degrade'] else '双窗口退化未完整复现'
    chart_trend='总体均值和 P95 均改善' if conclus['chart_global_mean_and_p95_improve'] else '整体尾部与均值改善未完整复现'
    chart_gate='三轨均通过' if conclus['chart_each_trajectory_improves'] else '未通过三轨均值一致改善'
    evaluation=('在该单种子、相同物理 GPU 型号及编号的复现中，切换训练设备没有改变此前的主要结论。'
                if dec=='A' else '设备切换后出现较大数值差异或结论变化。单次配对无法把差异拆分为后端、数值精度与非确定性。')
    resource_samples=rows(OUT,'gpu_samples.csv')
    usage=max(int(r['gpu_utilization_pct']) for r in resource_samples)
    lines=[
        '# Step6B-C2 GPU 硬件复现',
        '',
        f'**决策 {dec}。** {evaluation}',
        '',
        f'C2-GPU 的{pose}，{temporal}。24 种离散朝向误差{chart_trend}，{chart_gate}。',
        '',
        *summary,'',
        *chart,'',
        '多步轨迹汇总、窗口级误差、逐朝向及逐姿态指标分别保存在 CSV。朝向结果只涵盖 24 个离散变换，未外推到连续 SO(3)。',
        '',
        '## CPU 与 GPU C2 的配对复核',
        '',
        f'开始状态、空 Adam、历史窗口序列、{len(LABELS)} 组共用验证协议及逐步 Q 文件均已核对。'
        f'直接回放 {q["rows"]:,} 行历史 Q 分配、{q["q_exposures"]:,} 次窗口曝光。'
        f'末 100 步平均损失为 CPU {mean_loss["CPU"]:.8g}、GPU {mean_loss["GPU"]:.8g}。'
        f'六个复现主指标里最大绝对相对差出现在 `{largest}`（{changes[largest]:+.4%}）。',
        '',
        '在训练前锁定，决策 A 同时要求原结论方向复现，且两项位姿 RMSE、k=3、k=5、朝向均值及 P95 '
        '的 CPU/GPU 相对差均不超过 5%。这个阈值只用于判别硬件复现，沿用之前实验的多步与位姿指标定义。',
        '',
        *jac,'',
        '## 资源、资产与停止条件',
        '',
        f'历史 C1 与本轮复现均使用 RTX 4090 D，物理索引 {res["physical_gpu"]}。历史记录保留了型号和索引，没有保存历史板卡 UUID。'
        f'本轮 torch {env["torch"]}、CUDA {env["cuda"]}、cuDNN {env["cudnn"]}。无 AMP，保留 PyTorch 默认 TF32 设置。'
        f'历史 C1 和 C2 的训练源码使用 FP32，历史环境未记录所有后端运行时标志。所有 checkpoint 使用相同历史评价代码在 CPU 上重评，'
        f'两组历史结果的逐轨迹及逐朝向摘要通过数值交叉核对。',
        '',
        f'实际进行 {res["updates"]:,} 次更新，含前 100 次 smoke，共 {res["seconds"]:.1f} 秒。'
        f'PyTorch 峰值显存 allocated {res["peaked_allocated_mib"]:.1f} MiB，reserved {res["peaked_reserved_mib"]:.1f} MiB。'
        f'每 100 步的设备利用率采样峰值 {usage}%。七个 checkpoint 均独立加载通过。'
        f'{history["sha256_verified"]} 项历史 SHA-256、{history["history_metadata_verified"]:,} 项历史文件状态前后相符。',
        '',
        'C2 的位姿恢复结果值得保留，但本轮未给出将 C2 替换为多步几何基线的依据。'
        '仍是单场景单种子的硬件复现，不进入模型改进或后续训练。测试集保持封存。',
        '',
        '[三组比较](c1_c2_cpu_gpu_comparison.csv) · [逐轨多步结果](multistep_equivariance.csv) · [朝向结果](global_chart_equivariance.csv) · [各检查点指标](checkpoint_progression.csv)',
        ''
    ]
    with (OUT/'diagnosis.md').open('x') as stream:
        stream.write('\n'.join(lines))


def main():
    report=SIX/'results'/NAME
    figures=SIX/'figures'/NAME
    summary=read(OUT/'decision.json')
    diagnosis(summary)
    for name in set(REQUIRED+DETAIL):
        if name=='gpu_environment.json':
            # Archive resource counts while keeping other users' process paths local.
            gpu=read(OUT/name)
            gpu.pop('full_nvidia_smi')
            def omit_command(row):
                uuid,pid,_,memory=row.split(', ',3)
                return dict(gpu_uuid=uuid,pid=int(pid),used_memory=memory)
            gpu['snapshot']['compute_processes']=[omit_command(row) for row in gpu['snapshot']['compute_processes']]
            gpu['full_nvidia_smi_local_only']=True
            with (report/name).open('x') as stream:
                json.dump(gpu,stream,indent=2)
                stream.write('\n')
        else:
            copy2(OUT/name,report/name)
    for img in (OUT/'figures').glob('*.png'):
        assert img.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        copy2(img,figures/img.name)
    assert len(list(figures.glob('*.png')))==5
    assert len(rows(report,'global_chart_per_pose.csv'))==3*24*45
    assert len(rows(report,'multistep_equivariance.csv'))==3*5*4
    for ck in read(OUT/'checkpoint_manifest.json')['checkpoints']:
        assert sha(ROOT/ck['path'])==ck['sha256']
    payload={str(p.relative_to(ROOT)):sha(p) for d in (report,figures,CONFIG.parent,SIX/'scripts'/NAME) for p in sorted(d.iterdir())
             if p.is_file()}
    assert not any(p.endswith(('.pt','.pth','.npz','.npy')) for p in payload)
    result=dict(required_readable=list(REQUIRED),figures=5,archive_sha256=payload,updates=5000,
                outcome=summary['outcome'],history_verified=True,test_opened=False)
    for path in (OUT,report):
        with (path/'delivery_verification.json').open('x') as f:
            json.dump(result,f,indent=2)
            f.write('\n')


if __name__=='__main__':
    main()
