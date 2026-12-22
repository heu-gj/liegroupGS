from common import *

def main():
    setup();eq=read(OUT/'structural_equivalence_audit.json');de=read(OUT/'multiscale_decision_lock.json');sm=read(OUT/'equivalence_summary.json');gr=read(OUT/'graph_information_audit.json');rc=read(OUT/'se3_residual_numeric_audit.json');cv=read(OUT/'curvature_validation.json');old=read(OUT/'historical_evidence_extract.json')
    values='|输入范围|样本数|A与P平均绝对评分差|A与匹配Aeq平均绝对评分差|A/Aeq平均相对差|\n|---|---:|---:|---:|---:|\n'
    for split,scope in [('fixed','mechanism_not_ID_OOD'),('val','ID'),('test','ID'),('test','OOD')]:
        a=next(r for r in sm['by_scope'] if (r['split'],r['scope'],r['object_a'],r['reference_b'])==(split,scope,'A','P'));b=next(r for r in sm['by_scope'] if (r['split'],r['scope'],r['object_a'],r['reference_b'])==(split,scope,'A','Aeq'))
        values+=f"|{split}/{scope}|{a['n']}|{a['absolute_error']['mean']:.6g}|{b['absolute_error']['mean']:.6g}|{100*b['relative_error']['mean']:.4f}%|\n"
    h=next(r for r in sm['hessians'] if (r['split'],r['object_a'],r['reference_b'])==('fixed','A','P'));heq=next(r for r in sm['hessians'] if (r['split'],r['object_a'],r['reference_b'])==('fixed','A','Aeq'))
    text('step1D1_report.md',f'''# MS-SE3-DeepLie Step 1D.1：多尺度最终验证与观测驱动研究准备

2026-11-27，Asia/Singapore。状态：**本阶段完成并停止。正式关闭当前多尺度结构路线，保留原单非线性SPD主基线；下一主线转向无GT观测筛选、SE(3)物理相对约束及异常图边处理。观测驱动pilot仅设计，未运行。**

所有新结果在本目录，新代码在`/data1/users/zhangqun/projects/LiePoseGS/6dof/scripts/ms_se3_deeplie/step1D1/`。根scripts/outputs/src仍链接3dof，不在其下写文件。没有新训练、网络/相机图优化、checkpoint覆盖、Gaussian更新、3DGS、下载或GPU工作。

## 1. A的恢复与三个对象

完整读取Step1D.0指定六份报告/JSON及实际candidates.py、SE3代码。A是三个固定非共线虚拟点p=(.05,0,0),(0,.2,0),(0,0,.8)m的联合轨道：phi_A(T)=stack[(Rpk+t-pk)/.2]，loss=PH(||phi_A||²)，仅一个I9。左作用是标准齐次点作用的仿射输出；单点不能独立定义完整右动作，联合忠实轨道可解析恢复T后右作用。

统一T_c2w、列向量、xi=[omega(rad),v(m)]，t=V(omega)v，右相机扰动T Exp(delta)。P为原历史control PH(||Log(T)/D||²)，D=(15deg,.2m)；Aeq为PH(u^T G_Au)，G_A=J_A(I)^T J_A(I)。没有改变任何旧模型/公式/尺度。本轮P历史公式复现误差 **{eq['P_historical_formula_reproduction_error']:.3g}**。

原输出维度不同，不能直接用9×6与6×6 Jacobian相减。固定U=J0G_A^-1/2（U^TU=I），将P嵌入Uu、Aeq嵌入J0u，才在共同R9比较Frobenius；scalar评分、六奇异值和输入row-space含义另外独立报告。所有比较都使用相同SE3输入，误差不是估计任务精度。

## 2. 局部与全局等价的严格结论

A的右体J_k=R[-(theta/d)hat(pk),I]，因此J_A(T)^T J_A(T)=G_A对所有T成立，实测最大变化 **{eq['constant_body_pullback_G_max_error']:.3g}**。A的方向互补来自非共线点不同约束核；它是一个固定六维body SPD的全域pullback几何，不是新增空间观测。

A与**固定Log-SPD Aeq**仅小量等价：原点feature J完全匹配、loss Hessian同为2G_A，误差分别 **{cv['origin_identities']['origin_feature_J_A_Aeq_max_error']:.3g}/{cv['origin_identities']['origin_Hessian_A_Aeq_max_error']:.3g}**。P原点Hessian2I，A对P不是常数倍；有限旋转的弦几何使A与Aeq确实不同，不能谎称全局相等。

更精确地，phi_A(Exp(xi))=(I3⊗V(omega))J0u，故q_A=u^T M_A(omega)u，M_A=J0^T[I3⊗V^TV]J0。principal chart内M_A严格SPD，(4/pi²)G_A≤M_A≤G_A，本轮精确评分恒等最大误差 **{eq['global_variable_SPD_identity_max_error']:.3g}**。所以A也可以精确写成**一个状态相关SPD6评分**，或原本就等价单I9非线性映射；不要求多尺度分支。该评分矩阵不是测地距离，不能与df pullback混称。

## 3. 同输入数值比较与ID/OOD边界

483个固定输入=原467+6解析边界+3已保存A错误驻点+7个同一coupled twist的确定性Taylor缩放；未生成新随机数据。先在这些输入上锁定10项判定和源码SHA，再只读原Step1C保存的384 val与1920 test **target矩阵**做描述性复核，没有运行预测器，没有用标签改变结构。

{values}
这些是函数/评分差异，不能叫ID/OOD位姿误差提升。relative差定义abs(a-b)/max(abs(reference),1e-12)，零值与近零问题明确。fixed不是ID/OOD；test ID576、OOD1344沿用旧标签，只在停止判定后描述。

全部固定输入计算P/A/Aeq两种坐标的feature J、scalar梯度、Hessian、谱、主角度、秩、能量/奇异值熵秩和condition；另对val/test每个原组按原顺序前4个输入作同样导数诊断，总535个位姿，1605组pair比较。原始矩阵与向量在raw_derivatives.pt，三个必需CSV逐行可复算。

A全部右体J rank6、condition约9.96285、能量熵秩约4.16343；P原点rank6/condition1/熵秩6。非cut固定输入中A熵秩低于P的例数为 **{de['gates'][3]['decreased_smooth_cases']}/{de['gates'][3]['total_smooth_cases']}**。所有满rank输入row space都为R6，不能把它们的零主角度包装成新增方向；输出column tangent差异是嵌入/运动几何差异。latent分布有效秩与这些J谱不同，沿用Step1D.0已分开记录的解释。

477个非cut固定输入的完整右扰动Hessian出现负曲率：A **{h['negative_curvature_count_a']}**、P **{h['negative_curvature_count_b']}**、Aeq **{heq['negative_curvature_count_b']}**。这些不是GN信息rank或全局凸性；Hessian与正谱condition、近零方向在CSV单列。不能从Aeq加性Log坐标下的性质推到非零误差右重参数化。

光滑区feature/gradient FD全部通过；另60项Hessian差分通过。P/Aeq跨principal pi的导数明确标cut，不给全域可微通过。A矩阵映射近pi光滑，但在三组非恒等pi主轴转动配t=(I-R)pbar的保存输入处loss非零、scalar梯度约机器精度且有负曲率；rank6并不能消除驻点。左右精确作用/复合最大误差 **{max(eq['A_actions'].values()):.3g}**。

## 4. 多尺度停止判定

十项条件必须同时满足。A通过非constant-rescaling、完整六轴、合理工程condition、复合/动作数值稳定；未建立相对Aeq的独立多尺度能力或明确相机收益，熵秩不下降门槛失败、近pi驻点门槛失败，也没有全范围优势。

**关闭当前路线。** 保留原D历史对照、固定均衡D消融、A数学结果及P主基线；不删除失败、不再新增尺度/分支/gate，不建议多尺度Step1D.2训练。A有限运动差异真实，但仅靠不等价函数不能推出任务更好。该判定不否认所有未来运动映射或度量研究。

## 5. 真实6DOF历史证据

只读指定五个目录及实际执行脚本，完整阅读清单177项；来源/字段/SHA见artifact_inventory与historical_evidence_extract，详细分级见historical_6dof_evidence_audit。

已证实：4A B/C初始latent proximity不提供外部运动观测。4B RGB-D相邻192边事后GT误差中位约3.186mm/.09887deg，但18分量无跨轨环；4C增至1347边，其中768跨轨，最大分量207节点、另3孤立，1141基本环/2075三角环。

4C基本环虽中位13.472mm、p90 39.862mm，仍42/1141超过150mm、最大1.277m；跨轨61/768边超过5cm或3deg，最大平移误差1.270m。GT只用于历史离线评分，未用于旧观测筛选，也不用于本轮新权重。

同4噪声锚点/60步原训练相机诊断中，P绝对平移16.590mm优于B20.437mm/C24.976mm，但B旋转.83072deg优于P.87330deg；不能说P所有指标全面更好。C没有已验证优势。旧群矩阵组合正确，编码器闭合不足，几何满足处仍有虚假force。近似编码偏差与图异常并存，不能把相关性当最终相机误差的因果份额。

重复结构导致伪匹配、曝光/方向不足加重闭合等属于有证据支持的假设；“修图后C会胜P”“增加网络层可解决”均未验证。当前观测最有价值的是**从RGB、深度和K独立估计的相对Oij**，不是从初始latent或GT派生的目标。

## 6. 新的GT-free图信息审计

本轮没有重估观测、删边、调旧权或求解图，只用保存inlier对应点构造局部点到点GN信息近似。1347条边全部rank6，信息condition中位 **{gr['local_information_condition']['median']:.3f}**、最大 **{gr['local_information_condition']['max']:.3f}**；经验sigma和独立点假设未校准，rank6可以出现在错误对应上，不能据此保证观测可靠。

210节点H维数1260，未锚定rank1236、nullity24；只固定frame0仍nullity18；按[0,72,73,74]每分量固定后1236维满rank，正谱condition约 **{gr['spectra']['one_anchor_per_component_geometry']['positive_condition']:.6g}**。三个孤立点被固定不等于被观测，全图跨分量相对gauge不可观测。明确检查了完整6N矩阵而非仅标量Laplacian。

历史float32旋转有约1.15e-7非正交误差，严格gauge数值检查因此失败。新审计副本作一次性double polar精度适配，最大旋转元素改5.55e-8、平移不变，最终HV相对误差 **{gr['gauge_HV_relative_residual']:.3g}**。源相机文件未改，未优化相机；原始精度结果和失败日志均保留。

保存的shared_initialization.pt包含Gaussian数组，本轮为读取noisy camera而只读反序列化该bundle后立即丢弃Gaussian字段；没有渲染、梯度或更新Gaussian，不能声称从未加载这个bundle。网络teacher权重没有加载/执行。

## 7. 新物理残差、鲁棒与图设计

r=Log(Oij^-1 Ti^-1 Tj)，omega_v，残差位于j参考误差切空间；Ti/Tj右扰动。解析Ji=-Jr^-1(r)Ad_(H^-1)，Jj=Jr^-1(r)，归一化后左右乘S^-1/S；14组两端点解析/autograd/FD通过，最大解析误差 **{max(r['analytic_auto_max_error'] for r in rc['records']):.3g}**。信息矩阵随噪声切空间、坐标换序和单位正确变换。

无GT质量应来自深度支持、对应覆盖/残差、局部信息、独立几何验证及排除本边的多路径。现有inlier ratio不等于dense overlap，小RMSE也不能排除重复结构伪对应。闭环共享图像、深度和边，不能当独立统计重复。用统一Huber/Cauchy评估同观测，匹配过滤与鲁棒权重分开、冻结公共图并检查过滤后分量和弱模，禁止事后按GT误差挑边。

Deep Lie可以退回辅助局部度量、非线性残差、可验证不确定性或预条件的候选；它本身不产生新的观测。原C动作残差=同teacher重编码残差+编码闭合缺陷，第二项不能算有效外部信息，也可能虚假惩罚gauge。

## 8. 最小下一pilot与当前readiness

next_pilot_protocol仅设计E0带噪起点、E1物理Log、E2固定SPD、E3单非线性SPD、E4冻结原Deep Lie。共享节点/观测/初值/锚点、60步LM及总评估预算、同Huber/Cauchy和尺度搜索、同无GT held-out观测validation；训练GT只在锁定输出后的离线评价进程读取。相同teacher重编码仅为机制诊断，不另换teacher或增加新模型。

先做无GT观测预检/信息与分割锁，再纯相机图求解；不调用renderer，Gaussian不进入目标。E4若几何满足force/gauge门槛不满足，应降级为带偏负对照，不假装增加物理可观测性。新验证/重权/求解/渲染全部 **not_run**。

工程上已有观测、SE3约定、Jacobian和图谱基础；**尚不具备直接放行正式可靠pilot的充分条件**：米级异常尾部、dense overlap/独立验证/信息校准及公共验证划分仍未完成。下一次人工确认后应先跑限定无GT preflight，不能直接进入3DGS。没有自动执行任何下一阶段。

## 9. 最终12问

1. A只是局部重标定吗？其body pullback全域等价固定SPD；相对固定Log-SPD评分仅原点局部等价，有限映射确有差异。
2. 独立增量吗？有非线性有限运动差异，没有建立独立多尺度观测/能力或任务收益；可由单映射/状态SPD精确表达。
3. 停止多尺度吗？是，十项并未同时满足，正式关闭当前结构路线。
4. 主基线？保持原单非线性SPD。
5. 最有价值外部观测？RGB-D直接相对运动Oij和跨视图对应几何。
6. 质量足够吗？局部相邻和中心分位数较好，但全跨轨图长尾严重，不能整体视为可靠。
7. 最大图问题？重复/异常边与闭环尾部、三个孤立节点、方向条件和误匹配置信不足。
8. 如何避免污染？无GT独立几何/多路径验证、公共图冻结、统一鲁棒核、隔离歧义并重查信息，禁止GT筛边。
9. gauge？每分量6自由度，固定同一带噪锚点；孤立/跨分量不可观测单列，Oracle对齐只离线。
10. Deep Lie角色？待验证的辅助度量/预条件或诊断对照，不是外部观测。
11. 最小实验？先无GT preflight，再同预算E0–E4纯相机图；本轮只有设计。
12. 能开展冻结Gaussian pilot吗？接口与资产基础具备，可靠性放行尚未通过；需先完成上述预检并等待人工确认。

## 10. 修正、核验与交付

首轮control参考在float64 setup前实例化而生成float32尺度buffer，严格公式复现assert停止；修正为setup后构造，未改历史公式/输入/阈值，失败文件保留。图gauge初版及补充定位原始精度的失败同样保留，使用明确记录的一次性精度适配副本通过，未放宽容差。所有初版/负例可在development复核。

13项要求文件齐全，另有A完整推导、原始导数、评分与导数分组摘要、停止锁、残差解析数值验证、逐边信息/全图谱、来源SHA、附图及代码说明。最终diagnostic_validation和protection_verification分别验证数学结果与 **41,910个历史文件** 的SHA256/size/mtime_ns/symlink；交付新文件SHA在delivery_manifest。

完成即停止：optimizer steps=0，网络参数更新=0，相机图求解=0，Gaussian更新=0，GPU/3DGS=0，下一pilot=not_run。

![固定输入及图谱审计](figures/step1D1_audit.png)
''')
    text('README.md','Step1D.1完成并停止。主报告step1D1_report.md，停止判定multi_scale_stop_decision.md，下一pilot仅见next_pilot_protocol.md（not_run）。新代码独立位于 '+str(CODE)+'。所有CSV为函数/导数/图信息审计，不能解释为新训练或位姿优化成绩。\n')
    print('FINAL REPORT GENERATED',flush=True)
if __name__=='__main__':main()
