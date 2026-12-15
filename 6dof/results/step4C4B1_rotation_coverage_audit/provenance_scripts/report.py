import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parents[1]
def load(p):return pd.read_csv(OUT/p)
def write(p,x):
 with (OUT/p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def table(h,rs):return '|'+ '|'.join(h)+'|\n|'+'|'.join(['---']*len(h))+'|\n'+'\n'.join('|'+ '|'.join(map(str,r))+'|' for r in rs)+'\n'
d=load('rotation_direction_statistics.csv');a=load('rotation_magnitude_statistics.csv');t=load('trajectory_rotation_statistics.csv');e=load('training_exposure_by_stage.csv');cv=load('train_validation_comparison.csv')
scenes=['office_0','office_1'];axes=['X','Y','Z','Composite','Undefined_zero'];bins=['0-5','5-15','15-30','30-60','60-90','90-120','120-180'];colors=['#3978b9','#e89839','#50a278','#9a6bb3','#c4c4c4']
def sub(f,**kw):
 mask=np.ones(len(f),dtype=bool)
 for k,v in kw.items():mask &= f[k].eq(v).to_numpy()
 return f[mask]
def record(**kw):
 f=sub(e,**kw);assert len(f)==1;return f.iloc[0]
def dist(scene,population,source,stage='not_applicable',kind='direction',nonzero=False):
 f=sub(d if kind=='direction' else a,scene=scene,population=population,source=source,stage=stage)
 col='direction' if kind=='direction' else 'angle_bin_deg';labels=axes[:4] if kind=='direction' and nonzero else axes if kind=='direction' else bins
 return f.set_index(col).loc[labels,'fraction_nonzero' if nonzero else 'fraction_all'].to_numpy()*100
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
fig,axs=plt.subplots(1,3,figsize=(16,4.7))
for ax,(pop,src,stage,title) in zip(axs,[('candidate_pool','real','not_applicable','Frozen REAL train pool (43,890 / scene)'),('training_exposure','all','101-400','Recorded exposure: nonzero rotations (10,800 / scene)'),('training_exposure','synthetic_rotation','101-400','Recorded synthetic rotation exposure')]):
 for i,scene in enumerate(scenes):ax.bar(np.arange(4)+(i-.5)*.35,dist(scene,pop,src,stage,nonzero=True),width=.35,label=scene)
 ax.plot(np.arange(4),[20,20,20,40],'k_x'.replace('_',''),label='Isotropic-axis reference');ax.set_xticks(range(4),axes[:4]);ax.set_title(title,fontsize=9);ax.set_ylabel('% of nonzero rotations');ax.legend(fontsize=8)
fig.suptitle('Camera-i local SO(3) Log axes; |axis component| >= 0.8 (not Euler angles)');fig.tight_layout();fig.savefig(OUT/'figures/rotation_direction_comparison.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(14,4.8))
for ax,scene in zip(axs,scenes):
 for i,(pop,src,stage,label) in enumerate([('candidate_pool','real','not_applicable','REAL train pool'),('training_exposure','all','101-400','Recorded ALL exposure'),('training_exposure','synthetic_rotation','101-400','Synthetic rotation exposure')]):
  ax.bar(np.arange(7)+(i-1)*.25,dist(scene,pop,src,stage,kind='magnitude'),width=.25,label=label)
 ax.set_xticks(range(7),bins,rotation=25);ax.set_title(scene);ax.set_xlabel('Relative rotation angle (degrees)');ax.set_ylabel('% of each source, including zero');ax.legend(fontsize=8)
fig.suptitle('25% of ALL exposures are pure translations (zero rotation)');fig.tight_layout();fig.savefig(OUT/'figures/rotation_angle_distribution.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(2,1,figsize=(14,8))
for ax,scene in zip(axs,scenes):
 f=sub(t,scene=scene,population='training_exposure',stage='101-400',source='all').sort_values('source_trajectory');bottom=np.zeros(len(f))
 for cat,c in zip(axes,colors):
  y=f[cat+'_count'].to_numpy();ax.bar(f.source_trajectory,y,bottom=bottom,label=cat,color=c);bottom+=y
 ax.set_title(scene+' recorded steps101-400, anchor/source attribution once per Pair');ax.set_ylabel('Pair exposures');ax.tick_params(axis='x',rotation=30);ax.legend(ncol=5,fontsize=8)
fig.tight_layout();fig.savefig(OUT/'figures/trajectory_rotation_distribution.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13,4.8))
for ax,scene in zip(axs,scenes):
 stages=['1-100','101-200','201-300','301-400'];vals=np.stack([dist(scene,'training_exposure','all',stage) for stage in stages]);bottom=np.zeros(4)
 for k,(cat,c) in enumerate(zip(axes,colors)):ax.bar(stages,vals[:,k],bottom=bottom,label=cat,color=c);bottom+=vals[:,k]
 ax.set_ylim(0,100);ax.set_title(scene+' (4,800 Pair exposures / stage)');ax.set_ylabel('% of all Pair exposures');ax.legend(fontsize=8)
fig.suptitle('1-100: recovered stored schedule, not independent per-step log; 101-400: ID records verified',fontsize=10);fig.tight_layout();fig.savefig(OUT/'figures/stage_rotation_exposure.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(14,9))
for col,scene in enumerate(scenes):
 for row,kind in enumerate(['direction','magnitude']):
  ax=axs[row,col];labs=axes[:4] if kind=='direction' else bins
  for i,(pop,stage,label) in enumerate([('candidate_pool','not_applicable','REAL train pool'),('training_exposure','101-400','Recorded REAL train exposure'),('frozen_validation_pairs','not_applicable','Frozen REAL validation pairs')]):
   ax.bar(np.arange(len(labs))+(i-1)*.25,dist(scene,pop,'real',stage,kind,nonzero=kind=='direction'),width=.25,label=label)
  ax.set_xticks(range(len(labs)),labs,rotation=20);ax.set_title(scene+' '+kind);ax.set_ylabel('% within REAL source');ax.legend(fontsize=7)
fig.suptitle('Train/validation comparison using existing pair lists; no new validation pairs');fig.tight_layout();fig.savefig(OUT/'figures/train_validation_rotation.png',dpi=160);plt.close(fig)

direction_table=[];facts={};stagefacts=[];providers=[];comparison=[]
for scene in scenes:
 real=record(scene=scene,population='candidate_pool',source='real');actual=record(scene=scene,population='training_exposure',stage='101-400',source='all')
 nonzero=int(actual.N_nonzero);pct={axis:float(actual[axis+'_count']/nonzero*100) for axis in axes[:4]}
 counts={axis:int(actual[axis+'_count']) for axis in axes[:4]}
 direction_table.append([scene,'真实候选池',int(real.N_all)]+[f"{int(real[axis+'_count'])} ({100*real[axis+'_count']/real.N_nonzero:.2f}%)" for axis in axes[:4]])
 direction_table.append([scene,'101–400实际曝光',nonzero]+[f"{counts[axis]} ({pct[axis]:.2f}%)" for axis in axes[:4]])
 near=int(sub(d,scene=scene,population='training_exposure',source='all',stage='101-400').near_pi_ambiguous_sign.sum())
 facts[scene]={'recorded_pair_exposures':int(actual.N_all),'nonzero_rotation_exposures':nonzero,'zero_rotation_exposures':int(actual.Undefined_zero_count),'directions':counts,'direction_percent_nonzero':pct,'candidate_real_Y_percent':float(100*real.Y_count/real.N_all),'ge60deg_count':int(actual.ge60deg_count),'ge60deg_fraction_all':float(actual.ge60deg_count/actual.N_all),'ge60deg_nonY_count':int(actual.nonY_ge60deg_count),'ge60deg_X_count':int(sub(a,scene=scene,population='training_exposure',source='all',stage='101-400').query("angle_bin_deg in ['60-90','90-120','120-180']").X_count.sum()),'ge60deg_Z_count':0,'near_pi_signed_ambiguous_exposures':near,'trajectory_count_CV':float(actual.source_trajectory_count_CV),'top1_trajectory_percent':float(actual.top1_source_trajectory_fraction*100),'top3_trajectory_percent':float(actual.top3_source_trajectory_fraction*100)}
 for source in ['synthetic_rotation','synthetic_coupled']:facts[scene][source+'_max_angle_deg']=float(record(scene=scene,population='training_exposure',source=source,stage='101-400').angle_max_deg)
 stages=['1-100','101-200','201-300','301-400'];vv=[]
 for stage in stages:
  r=record(scene=scene,population='training_exposure',stage=stage,source='all');vv.append(np.array([r[ax+'_count'] for ax in axes[:4]])/r.N_nonzero)
  stagefacts.append([scene,stage]+[f'{v*100:.2f}%' for v in vv[-1]]+[int(r.ge60deg_count),r.evidence])
 facts[scene]['max_stage_direction_total_variation_distance']=float(max(.5*np.abs(x-y).sum() for x in vv for y in vv))
 for cat in axes[:4]:
  f=sub(t,scene=scene,population='training_exposure',source='all',stage='101-400').nlargest(3,cat+'_count');providers.append([scene,cat,'；'.join(f"{r.source_trajectory}: {getattr(r,cat+'_count')}" for r in f.itertuples())])
 r=sub(cv,scene=scene,source='real',kind='direction');poolval=.5*np.abs(r.train_pool_fraction-r.val_frozen_fraction).sum();expval=.5*np.abs(r.train_recorded_exposure_fraction-r.val_frozen_fraction).sum();facts[scene]['real_axis_pool_vs_val_TV']=float(poolval);facts[scene]['real_axis_exposure_vs_val_TV']=float(expval)
 comparison.append([scene,f'{poolval:.4f}',f'{expval:.4f}'])
conclusion='E：方向与幅度的联合覆盖不均衡。真实候选池强Y偏置，但实际曝光的总体轴分布已明显改善；核心缺口是大角度非Y/复合旋转，不是所有幅度下都Y过多。'
answers=[
'不完全均衡。真实候选池Y主导约80.32%/77.94%；实际非零旋转曝光的X/Y/Z/Composite分别20.57/23.09/16.51/39.82%和18.73/24.83/18.18/38.26%。',
'存在差异，但实际曝光远小于候选池的偏差。office_0 Z较少，office_1 Y较多；不能把真实候选池分布直接当训练曝光。',
'整体Composite不缺（约38%–40%，与各向同性轴参考40%接近），大角度Composite和X/Z明显缺。>=60°实际859/804次中非Y仅4/5次，X/Z为0；合成旋转/耦合全部小于48°。',
'轨迹曝光有偏差，但没有少数轨迹贡献大多数整体样本。14条train轨迹的Top1为9.34%/7.93%，Top3为25.65%/23.31%，整体CV为0.133/0.066。分来源的偏差更明显，尤其office_0 synthetic_coupled；不能将其认定为主因。',
'不能判定office_1整体更差：两场景共享大角度非Y缺口；office_1大角度曝光略少、Y比例略高，但轨迹曝光更均匀、Z覆盖更好。真实候选池对val方向差距office_1更大，实际real曝光对val差距反而更小。不能据此解释office_1的有效秩未过2。']
next_exp='预注册仅改变合成Pair的旋转幅度支持：以train真实Pair已存在的大角度范围补充原合成角度，固定anchor、物理平移、旋转轴方向、Pair类型比例、曝光预算、模型与损失。保留ID/OOD标注，使用几何合成数据，不冒充RGB。先小预算验证；本次不实施。单独重加权现有池不能创造当前为零的大角度X/Z样本。'
summary={'stage':'Step4C4B-1','status':'completed_CPU_readonly','classification':'E','conclusion':conclusion,'answers_to_five_questions':answers,'scenes':facts,'primary_evidence_scope':'101-400 recorded IDs; 1-100 reconstructed from stored historical schedule, not newly generated and not independently logged','pair_list_counts':{'train_candidate_per_scene':45042,'real_train_pairs_per_scene':43890,'validation_frozen_per_scene':2268,'real_validation_pairs_per_scene':1980},'axis_reference':'X/Y/Z in source camera local frame; not Euler/world axes. Uniform sphere reference under |a_k|>=.8 gives20%/20%/20%/40%, not four equal quarters.','next_single_factor_experiment':next_exp,'limitations':['覆盖审计不建立旋转重建回升、有效秩与覆盖之间的因果关系。','角度直方图不均匀本身不证明采样错误；有辨识力的证据是axis×angle联合支持缺口。','1–100独立逐步Pair日志缺失，序列恢复与101–400证据等级不同。','轨迹统计按source/anchor计一次，synthetic target没有真实轨迹ID；原始真实target另存，不重复加总。','近pi正负不解释；零旋转轴未定义，不归Composite。','训练与验证只作诊断，不选新样本或调整阈值。','训练包含几何合成目标；不是RGB重建或跨场景泛化结果。'],'no_test_loaded':True,'no_network_or_Gaussian_training':True,'no_pair_sampler_executed':True,'no_GPU_used':True,'server_output':str(OUT),'source_verification':'audit/source_verification.json','history_protection':'audit/protection_verification.json','new_stage_started':False}
write('summary.json',summary)
text='# Step4C4B-1：Replica训练旋转覆盖审计\n\n'+conclusion+'\n\n'
text+='## 五个问题\n\n'+'\n\n'.join(str(i+1)+'. '+ans for i,ans in enumerate(answers))+'\n\n'
text+='## 方向统计及分母\n\n'+table(['场景','来源','非零旋转N','X','Y','Z','Composite'],direction_table)
text+='\n实际曝光每场景14400对，其中3600是纯平移，旋转为0，轴方向未定义。上表实际方向比例分母为10800；CSV同时保存全部Pair和非零旋转两种分母。不能把零旋转划为Composite。按abs(axis)>=0.8分类时，各向同性球面参考为20%/20%/20%/40%，并非每类25%。源坐标是camera-i局部坐标，不是世界轴或Euler roll/pitch/yaw。\n\n'
text+='真实候选池每场景43890个有向Pair（210×209），其中同轨迹2940个，其余跨轨迹40950个；每场景另有1152个几何合成Pair。原sampler每批2场景×3联合尺度×4类型各取4个，故实际每场景每步48对。它不在所有候选Pair中均匀抽样，更没有直接均衡旋转轴。真实Pair实际仅占25%，纯平移25%、纯旋转25%、耦合25%。合成旋转轴接近各向同性，且原分层降低大量跨轨迹大Y旋转的曝光，因此实际总体轴分布比候选池均衡得多。\n\n'
text+='## 幅度与联合缺口\n\n'
am=[]
for bn in bins:
 rs=[sub(a,scene=s,population='training_exposure',source='all',stage='101-400',angle_bin_deg=bn).iloc[0] for s in scenes];am.append([bn]+[f"{int(r['count'])} ({100*r.fraction_all:.2f}%)" for r in rs])
text+=table(['角度区间°（左闭右开，末档含180）','office_0实际曝光','office_1实际曝光'],am)
text+='\n0–5°档包含25%的纯平移零旋转。>=60°占全部Pair的5.97%/5.58%，不能简单称没有大运动；关键在方向：859/804次大旋转里Y为855/799，Composite仅4/5，X和Z均为0。>=90°全部Y主导。原合成旋转的幅度来自train同轨迹运动，而真实候选池包含跨轨迹大转角；合成纯旋转上限45.38°/47.39°，耦合上限42.89°/45.38°。所以全局Composite约40%掩盖了大角度Composite的缺口。上述是支持范围事实，未证明其导致模型误差。\n\n'
text+='## 轨迹贡献与阶段曝光\n\n按源/anchor轨迹归属，每个Pair只计一次；真实target轨迹保留在逐Pair表，合成target不伪造轨迹。以下为实际101–400步各方向Top3来源：\n\n'+table(['场景','方向','轨迹:曝光数'],providers)
text+='\n完整每轨迹、每来源、每阶段见trajectory_rotation_statistics.csv。真实全Pair候选池的源轨迹数完全均匀（每条3135个），不意味着经过尺度分层后曝光仍相等；合成anchor有限样本也产生偏差。实际总曝光office_0各轨迹776–1345次，office_1为868–1142次，没有证据显示少数轨迹贡献大多数。\n\n'
text+=table(['场景','阶段','X%','Y%','Z%','Composite%','>=60°数量','证据'],stagefacts)
text+='\n阶段方向比例分母每场景每100步3600个非零旋转，另有1200纯平移。各阶段分布总体稳定；大角度非Y缺口长期存在，并非只在301–400步突然出现。没有依据将300→400旋转重建回升直接归因于后期采样分布突变。\n\n'
text+='## 训练与验证\n\n使用2B已经冻结的验证Pair：每场景1980真实+288合成，禁止重新生成验证Pair。真实来源的方向总变差距离TV=0.5 sum|p−q|：\n\n'+table(['场景','真实train候选池 vs 真实val','真实train实际曝光 vs 真实val'],comparison)
text+='\n验证原始轨迹只有3条，训练14条；全部Pair的来源混合比例不同，因此同时按real/synthetic来源分层比较，不能只比较混合直方图。office_1候选池到val差距更大，但采样后real曝光到val更小，故不能声称office_1覆盖全面更差。验证GT仅用于本次已冻结列表的统计，没有用于采样、调阈值或模型选择。\n\n'
text+='## 曝光证据与只读边界\n\n101–400：逐步pair_sequence.json的28800个ID及Pair tensor SHA，与原schedule对应行、training_log.csv行号、200/300/400 checkpoint内完整schedule和游标全部核对一致。1–100：旧checkpoint保存model/Adam step100，但没有逐步Pair日志；本次仅索引已冻结的schedule前100行，结合历史实际执行代码恢复，没有运行sampler或重新生成Pair，不能称独立逐步观测。旧smoke被丢弃的101–200以及恢复检验分支101/102不叠加到本次400步谱系。\n\n读取的数值数据是frozen_data.pt中的train/val两块，该文件不含test。未打开包含test标签的transforms文件，split路径/版本引用4C4A已有审计；历史完整性SHA把文件当不透明字节校验，不用于数据分析。所有checkpoint只读取字典和hash；不执行网络forward/backward或optimizer。\n\n'
text+='SO(3) Log调用项目原接口；O=inv(T_i)T_j，phi=Log(O.R)。旋转分量与归一化轴逐对保存。角度<1e-4°按数值零旋转单列；>=179°标记近pi符号歧义，保留无符号方向但不解释正负。这两个规则在统计前写入protocol并哈希冻结，未按结果修改。正负/Composite八象限统计见raw/signed_axis_statistics.csv；完整Pair和曝光表仅留服务器。\n\n'
text+='## 最值得做的单因素实验（本次不执行）\n\n'+next_exp+'\n\n优先补运动幅度与方向的联合支持，而非仅把当前X/Y/Z边际计数强制拉平；原池中缺失的样本无法靠重加权产生。下一次也要保持仅train数据设计幅度、验证只诊断、预算匹配，并分别报告ID/OOD及方向×角度桶。当前不修改任何网络、损失、采样概率或训练配置，不开始4C4B-2。\n\n'
text+='## 交付位置\n\n完整结果：`6dof/outputs/MS_SE3_DeepLie/step4C4B1_rotation_coverage_audit/`。轻量报告/CSV：`6dof/results/step4C4B1_rotation_coverage_audit/`；五张图：`6dof/figures/step4C4B1_rotation_coverage_audit/`。历史4C4A报告只做原样复制，不重算、不改写；复制哈希另存。保护校验见delivery_verification.json及服务器audit/protection_verification.json。\n'
(OUT/'diagnosis.md').write_text(text)
print(json.dumps({'classification':'E','scene_facts':facts},indent=2))
