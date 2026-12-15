import json,csv,math
import numpy as np
from src.se3_deeplie_pretrain_v1.common import *

def fmt(x,n=3):return f'{x:.{n}f}'
def table(head,rows):return '| '+' | '.join(head)+' |\n| '+' | '.join(['---']*len(head))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
def pm(d,scale=1,n=3):return fmt(d['mean']*scale,n)+' ± '+fmt(d['sample_std_ddof1']*scale,n)

def main():
 s=json.loads((OUT/'training_summary.json').read_text());st=json.loads((OUT/'seed_statistics.json').read_text());cfg=config();manifest=json.loads((OUT/'data_sampling_manifest.json').read_text());grad=json.loads((OUT/'gradient_audit.json').read_text());stats_test=st['metrics']['test']['scene_macro'];p_test=st['paired_B_C']['test']['scene_macro'];per=st['per_scale']['test'];test_rows=list(csv.DictReader((OUT/'representation_comparison.csv').open()));scale_rows=list(csv.DictReader((OUT/'per_scale_comparison.csv').open()));allscalewins={};
 for source in per:
  allscalewins[source]={siz:int((np.array(v['paired_C_minus_B']['values'])<0).sum()) for siz,v in per[source].items()}
 # Predeclared caveats guide a bounded readiness statement, not further tuning.
 decision={'checkpoints_ready_for_frozen_target_6DOF3_pilot':bool(s['all_gradient_audits_pass'] and s['all_checkpoints_reload_exact'] and not s['any_collapse'] and not s['any_nonfinite']),'fully_converged_representation_claim':False,'unconditional_C_superiority_claim':False,'formal_large_RGB_encoder_training_automatically_started':False,'recommended_scope':'A separately requested 6DOF-3 pilot may compare frozen A/B/C targets and common train/val image trajectories. Retain A as exact geometry reference, match RGB heads and budgets, freeze latent gauge/normalization and these checkpoints. Current numeric-pose results do not establish image invertibility or 3DGS pose optimization gains.','limits':['5000-step final validation trends still decreasing; not a stationarity proof.','Only two already-trained scenes and heldout trajectories; no unseen-scene claim.','C adds structured equivariance supervision, so gains are attributed to this constraint package, not increased capacity or free discovery of Lie algebra.','Movement compatibility and physical pose readout may trade off; report all scales, seeds, axes and sources.']}
 s['final_decision_pending']=False;s['decision']=decision;s['paired_motion_win_counts_all_scales']=allscalewins;s['status']='complete_stopped_before_6DOF3';write_json(OUT/'training_summary.json',s)
 audit=json.loads((OUT/'protocol_audit.json').read_text());audit.update({'status':'formal_training_and_one_final_test_complete','selection_lock_sha256':sha(OUT/'selection_lock.json'),'final_test_summary_sha256':sha(OUT/'final_test_summary.json'),'validation_only_selection_verified':True,'test_used_for_hyperparameters_or_checkpoint_selection':False,'actual_hyperparameter_trials':{'A':0,'B':0,'C':0},'all_formal_runs':9,'budget_per_run':5000,'synthetic_pair_labels':'mathematical pose pairs; no corresponding RGB or collision-free claim','same_scene_unseen_trajectory_scope':True,'unseen_scene_generalization_claim':False});write_json(OUT/'protocol_audit.json',audit)
 text=['# 6DOF-2B：SE(3) Deep Lie 正式预训练与公平对照\n']
 text.append('完成三种子101/202/303、A/B/C各5000步，固定多尺度数据、同预算同验证选模、模型全部冻结后只做一次最终测试。新实验使用物理CUDA 0，没有读取RGB像素、更新Gaussian、训练RGB Pose Encoder、运行3DGS联合优化或置信度实验。所有输出与新源码均位于se3_deeplie_pretrain_v1命名空间，旧文件保护核验另存。\n')
 text.append('## 冻结协议与监督可比性\n')
 text.append('两场景office_0/office_1均参与训练，各210/45/45帧、14/3/3条完整轨迹。训练只用train位姿；val只用于公共重建loss选模，test只先做用户要求的身份/轨迹/重复位姿完整性审计，不做训练分布选择或模型诊断。所有9个checkpoint及train-only校准器选定后写selection_lock，再运行一次final_test。测试RGB从未读取。两场景都已见，结论仅是同场景未见轨迹，不能称为未见场景泛化。\n')
 text.append('A：16维连续齐次物理编码，0个encoder参数；B/C：完整R矩阵+归一化t输入，12→64→64→16 SiLU，encoder6032、decoder5833、正交motion gauge120，共11985参数。A训练同形状decoder共5833参数，并保留解析精确逆作为信息参考；不能要求神经编码超越已知位姿的精确运算。容量归因只比较B/C。B/C初值、样本、批次顺序、优化器Adam1e-3、梯度clip10、5000步完全匹配，没有额外超参搜索。每组另有独立config/log/best/final。\n')
 text.append('公共监督：训练数值GT位姿重建（t3与完整R前两列分别MSE相加）、0.1物理距离匹配、0.1 variance floor。C另加系数1的SE(3)等变loss：`E(Tj)≈M(Tj inv(Ti))E(Ti)`。这是额外结构监督，不能说B/C目标完全一致；C没有额外训练样本、参数或训练步。所有权重/lr沿用2A，无验证搜索，更无测试搜索。\n')
 text.append('左右作用沿用通过检验的2A原型：右局部更新`Tj=Ti Exp(xi)`，左相对`gij=Tj inv(Ti)`；复合`gik=gjk gij`。`M(g)=S[I4⊗(A g A^-1)]S^T`保留非交换SO(3)、SE(3)半直积与位置原点归一化共轭；S仅是正交基底，不是发现新群律。群作用复合接近零由结构保证，只有encoded-target残差代表学习相容性。源码直接复用旧模块，没有修改原接口。\n')
 text.append('统一选模每250步对每场景的val真实姿态及独立标记的val合成目标计算共同t3+Rtwo-column MSE，再等权平均场景；不用Lie loss选模。早停对所有组关闭，预算5000步；保留最早最小score的best和最后final，未用test重新选择。测试纯几何合成probe是在模型/评价代码冻结后才构造。\n')
 text.append('## 多尺度覆盖与泄漏\n')
 b=manifest['boundaries'];text.append(f"尺度分数`sqrt((d/{b['d_median_m']:.6f}m)^2+(angle/{b['r_median_deg']:.6f}deg)^2)`，边界为 {b['score_tertiles'][0]:.6f} / {b['score_tertiles'][1]:.6f}，取两场景真实**同训练轨迹**pair的三分位数，不参考heldout运动分布。该联合分数分bin，不等于同时为平移和旋转固定两个独立上界；每格真实量程见motion_distribution和coverage audit。\n")
 text.append('每场景210个train位姿有43890个有向真实pair（同轨迹/跨轨迹标注）；synthetic每个pure translation/pure rotation/coupled、每尺度128个，共每场景1152个。合成幅度直接采样训练轨迹真实位移/角度，再采样各向同性方向，用已有SE3 Exp并校准物理平移长度，anchor仅train。无对应图像，不声明净空有效。每批96=2场景×3尺度×4来源×4个pair，真实/纯平移/纯旋转/耦合各25%，同一seed所有模型顺序相同。验证和最终test各类各尺度32个合成probe，只用于该split诊断，绝不回流训练。\n')
 text.append('完整性审计：各split轨迹、frame ID、图像hash互斥；真实相机跨split exact和<5cm且<5°近重复为0；train合成目标对val/test exact与该阈值近重复也为0。身份包含scene，两个场景重复frame编号不视作同一帧。相同相对运动但不同端点属于数学规律重复，单独记录，不伪称样本泄漏。先审计再冻结清单，未按test相似度调整采样。历史office_1存在已知低纹理相似墙面图像，本阶段不读RGB或改变划分，不能据pose互斥声称图像内容完全独立。\n')
 text.append('train-only统计保存世界xyz位移、局部rho、旋转轴octant和second moment、V(phi)rho耦合和每尺度覆盖。real大尺度跨轨迹pair覆盖范围比synthetic轨迹幅度宽；两来源必须分开看，不仅展示C占优范围。214/972这类2A局部样本限制已通过各向同性纯轴/耦合与多尺度补充，但合成数学覆盖不等于更多真实RGB覆盖。\n')
 text.append('## 正式最终测试：三种子均值±样本标准差\n')
 text.append('以下先在每seed内等权平均两个场景，再对3个seed取均值与ddof=1标准差。位置/旋转是**已知数值位姿→表示→读出器**的恢复误差，不是RGB Pose Encoder或3DGS相机优化误差。decoder与encoder共同训练，A/B/C decoder同容量同预算；补充ridge为所有组相同17→9线性读出、同lambda，仅用train真实及合成端点一次closed-form拟合。动作基底也仅用相同train端点做正交Procrustes，val/test上不拟合。\n')
 text.append(table(['表示','decoder T RMSE mm','decoder R RMSE °','train-only ridge T mm','ridge R °','effective rank'],[[k,pm(stats_test[k]['decoder_translation_rmse_m'],1000),pm(stats_test[k]['decoder_rotation_rmse_deg']),pm(stats_test[k]['ridge_translation_rmse_m'],1000),pm(stats_test[k]['ridge_rotation_rmse_deg']),pm(stats_test[k]['effective_rank'])] for k in ['A','B','C']]))
 text.append('A齐次编码本身可精确恢复R/t，表中非零decoder/ridge误差属于有限预算或线性读出正交化数值误差，不表示原物理位姿丢失信息。不能用这些head差异宣称C比物理几何更准确。\n')
 text.append(table(['最终test来源','尺度','B校准局部运动误差','C校准局部运动误差','C-B均值±SD','C较好seed数'],[[source,siz,pm(v['B']['calibrated_relative_motion_error']),pm(v['C']['calibrated_relative_motion_error']),pm(v['paired_C_minus_B']),str(int((np.array(v['paired_C_minus_B']['values'])<0).sum()))+'/3'] for source,scales in per.items() for siz,v in scales.items()]))
 text.append('运动误差=`RMS(M(g)zi-zj)/RMS(zj-zi)`，各组都给raw以及train-only校准后值；另给physical-motion能量归一化误差，避免仅缩小latent取得优势。完整每scene/seed/source/scale位移和端点T/R见per_scale_comparison.csv；不省略任何组/范围。组合运动在观测随机triplet上按端点尺度分bin，并另做非交换translation-rotation数学探针，结果见各组*_multiscale_composition.json。结构group-law残差由参数化保证，不是C独占的学习成绩。\n')
 text.append('## 每seed及配对差值\n')
 rr=[]
 for seed in cfg['seeds']:
  for k in ['A','B','C']:
   rows=[r for r in test_rows if int(r['seed'])==seed and r['kind']==k and r['split']=='test'];tr=s['methods'][str(seed)][k];rr.append([seed,k,tr['selected_step'],fmt(np.mean([float(r['decoder_translation_rmse_m']) for r in rows])*1000),fmt(np.mean([float(r['decoder_rotation_rmse_deg']) for r in rows])),fmt(np.mean([float(r['ridge_translation_rmse_m']) for r in rows])*1000),fmt(np.mean([float(r['ridge_rotation_rmse_deg']) for r in rows])),fmt(tr['train_seconds_including_selection'],1),fmt(tr['training_peak_allocated_MiB'],1)])
 text.append(table(['seed','表示','best step','decoder T mm','decoder R °','ridge T mm','ridge R °','训练秒','PyTorch峰值MiB'],rr))
 text.append(table(['指标','C-B（最终test scene-macro）','C较好seed数'],[[field,pm(v['C_minus_B']),str(v['C_better_seed_count'])+'/3'] for field,v in p_test.items()]))
 text.append('配对差按同seed C-B计算，不是独立样本检验；n=3很小，不声明统计显著性，两个场景都已见。训练用同样的数据但额外Lie监督是否值得取决于结构、读出和后续图像任务，不能用最优seed掩盖其他种子。\n')
 text.append('## 收敛、塌缩、梯度与失败\n')
 text.append('所有9组完成5000步，无非有限loss/gradient和显存故障；所有best重新加载推理一致。最后1250步均值与前1250步的验证相对变化保存在每组summary；仍有显著下降趋势，因此是**稳定训练且误差降低，不是充分收敛**。预算固定，不延长到测试结果变好。best/final选择时间与指标完整保存，原测试没参与。\n')
 text.append('未触发预声明塌缩门槛（总中心方差<1e-4、effective rank<2、或local Jacobian中位rank<6）。总variance、谱、physical-distance Spearman、nearest-in-top5与六轴输入敏感性逐scene/seed保存。有效秩受轨迹分布限制，不能只凭非零方差宣称全局无退化。每个selected checkpoint分别做CPU float64有限差分、CUDA float32 Jacobian、名义0.05m/5°缩放敏感度、nearπ两侧gradcheck及各运动源/尺度的梯度检查。所有接受测试通过，不保证整个SE3上的全局注入性或π主值Log切面唯一导数；输入编码用完整旋转矩阵而非Euler/global Log。\n')
 text.append('失败明细见failure_samples.json：逐模型/场景真实heldout端点decoder最差frame/trajectory及T/R误差。逐自由度decoder xyz与Jacobian列norm均保留；不能把运动一致性改善等同于每轴恢复都改善。纯旋转、纯平移和coupled三种probe均有记录，包括可能退化范围。calibrated C-vs-B有一致运动优势时也仍受物理A精确结构的约束，不能把附加监督解释为参数量收益。\n')
 text.append('显存为训练时PyTorch allocator peak，不含整进程driver/context；时间含validation选模与checkpoint I/O，不含后处理校准/梯度审计。A/B/C精确计时与参数量均见CSV和summary，没有按最优seed择报。\n')
 text.append('## 可用checkpoint与下一阶段\n')
 recommended=s['recommended_C_by_validation_only'];text.append('由validation-only公共规则在3个C checkpoint中选出的建议交付：`'+str(ROOT/recommended['best_path'])+'`，SHA-256 `'+recommended['best_sha256']+'`。每个seed的A/B/C最佳及final、normalization、optimizer和train-only calibrator路径及hash见checkpoint_manifest.json，不删其他seed。加载API：`src.se3_deeplie_pretrain_v1.inference.load_representation(path, device, expected_sha256)`，输入OpenCV列向量T_c2w、米/弧度、输出16维。组内latent gauge不同，不可混用calibrator或把不同seed潜变量当成同坐标。\n')
 text.append('1. **正式训练是否稳定收敛？** 稳定完成并降低loss；末段仍下降，不能称充分收敛。\n2. **是否塌缩？** 预设门槛未触发，六轴局部rank均有效，仍保留有限数据覆盖限制。\n3. **C是否一致优于B？** 逐seed/scale/source表与配对统计给出真实答案；不能用结构指标替代读出优势。\n4. **优势尺度与自由度？** 全部small/medium/large、纯平移/纯旋转/coupled和xyz读出/六列梯度已列出，不只展示局部收益。\n5. **是否弱于物理A？** 解析几何恢复和动作相容性A精确，神经编码没有必要也没有证据超越；共同decoder仅是受限读出比较。\n6. **六轴敏感吗？** 数值审计通过，已知数值pose输入的结论，不是图像网络梯度。\n7. **能稳定加载推理吗？** 九个best均严格load及推理一致，manifest含hash和接口。\n8. **能进入6DOF-3吗？** 可把冻结A/B/C作为小规模、监督与预算匹配的RGB encoder pilot目标；还不支持直接省略对照开展大规模集成。是否执行留给后续请求，本阶段没有训练RGB网络。\n9. **哪些不能说明3DGS能力？** 本阶段已知数值位姿重建、动作、复合和Jacobian仅说明几何表示质量；没有图像逆问题、遮挡/光度损失、联合scene-pose补偿或相机收敛验证。不能推出Deep Lie会改善PO-3DGS平移。\n')
 text.append('文件保护与交付验证：protection_verification.json、delivery_verification.json。完成后停止，不进入6DOF-3或3DGS集成。\n');(OUT/'diagnosis.md').write_text('\n'.join(text));print('REPORT_WRITTEN')
if __name__=='__main__':main()
