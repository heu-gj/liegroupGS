"""Verify the blocked preflight archive and plot the train-side support gate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from preflight import OUT, HERE, SEEDS, pilot


def main():
    verify=OUT/'delivery_verification.json'
    old=pilot.read_json(verify)
    assert old['passed']
    for name,digest in old['local_artifacts'].items():
        assert pilot.sha256(OUT/name)==digest,name
    manifest=pilot.read_json(OUT/'match_split_manifest.json')
    sizes=[0,0]
    for row in manifest['tracks']:
        file=OUT/row['local_match_array_path']
        assert pilot.sha256(file)==row['local_match_array_sha256']
        A=set()
        B=set()
        with np.load(file,allow_pickle=False) as data:
            for edge in row['edges']:
                p=edge['array_prefix']
                mask=data[p+'_maskA']
                hashes=data[p+'_component_hash']
                a=data[p+'_A_geom']
                used=data[p+'_A_pnp_inliers']
                b=data[p+'_B_eval']
                depth=data[p+'_depth_valid']
                assert len(mask)==len(hashes) and len(mask)==edge['A_matches']+edge['B_matches']
                assert mask[used].all() and mask[a].all() and not mask[b].any()
                assert depth[a].all() and depth[b].all()
                assert len(a)==edge['A_geometry'] and len(b)==edge['B_evaluation']
                assert not set(np.flatnonzero(mask))&set(b) and not set(used)&set(b)
                A.update(hashes[mask])
                B.update(hashes[~mask])
                sizes[0]+=len(a)
                sizes[1]+=len(b)
        assert not A&B and len(A)==row['A_components'] and len(B)==row['B_components']
    assert len(manifest['tracks'])==34
    assert pilot.sha256(pilot.OBS)==pilot.EDGE_SHA
    for k,v in pilot.read_json(OUT/'source_hashes.json').items():
        assert pilot.sha256(HERE.parents[2]/k)==v,k
    domain=pilot.read_json(OUT/'input_distribution_audit.json')['entries']
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,scene in zip(axs,('office_0','office_1')):
        for i,m in enumerate(('B','C0','C1','2B-C')):
            for j,endpoint in enumerate(('source','initial_target','observed_target')):
                arr=[domain[f'{scene}/{seed}/{m}']['rows'][f'A/train/pooled/{endpoint}']['support'] for seed in SEEDS]
                ax.scatter(i+(j-1)*.20+np.linspace(-.025,.025,len(arr)),arr,
                           color=('0.4','#4279aa','#ae4d5b')[j],s=25,label=endpoint if i==0 else None)
        ax.axhline(.9,color='k',ls=':',label='Frozen minimum support')
        ax.set(xticks=range(4),xticklabels=('B','C0','C1','2B-C'),
               ylabel='Pooled train joint NN support',title=scene,ylim=(.8,1.01))
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/'figures/train_chart_support.png',dpi=165)
    plt.close(fig)
    text=OUT/'diagnosis.md'
    with text.open('a',encoding='utf-8') as f:
        f.write("""
office_1 的 traj_005 有 39 个候选帧对。全量 PnP 仅接受 1 条边（82→83），图最大分量只有 2 帧。最初三个相邻帧对的双向 ORB 匹配数为 0，A-only 没有接受边。此缺口在独立划分前已存在。全量 PnP 结果仅用于这一诊断，从未作为新实验的初值或约束，也未以它筛选 B。A-only 初始化、RANSAC 内点及三维优化候选均只来自 A。

在仍有 Chain 可评分的验证轨迹上，固定 chart 的初始输入在本轮近邻门槛内。office_0 pooled train 的 C1 初始目标和观测目标端点支持率分别为 89.96% 与 89.53%，低于 90%。该差距较小，应理解为这份预注册合同下的阻断，不能解读为大幅分布退化。office_1 训练端点通过相应比例检查，验证却缺少 traj_005 的可用端点。历史 2B-C 也未达到本轮端点和覆盖要求。三个方法的前向有限与近邻结果不等于优化全过程的输入可用性。

建议下一步只做预检修复。先在独立协议下解决 office_1 缺纹理的观测覆盖，再检验不依赖验证 GT 的输入参考系能否覆盖实际优化端点。保留当前失败图和阈值，继续使用独立特征轨迹划分。不依据 ATE 或验证几何结果重新筛选对应点。
""")
    old['independent_partition_verification']={'trajectories':34,'overlapping_connected_components':0,
        'A_geometry_instances':sizes[0],'B_evaluation_instances':sizes[1]}
    old['scripts_sha256']={p.name:pilot.sha256(p) for p in HERE.glob('*.py')}
    old['local_artifacts']['diagnosis.md']=pilot.sha256(text)
    old['local_artifacts']['figures/train_chart_support.png']=pilot.sha256(OUT/'figures/train_chart_support.png')
    verify.write_text(json.dumps(old,indent=2)+'\n')
    print('Independent track and asset verification passed',sizes)


if __name__=='__main__':
    main()
