# 加权物理 SE(3) 求解器

每条边的残差是 r = Log(inv(Z) inv(X_i) X_j) / D，D = [0.05 m × 3, 5° × 3]。第一帧是锚点，初值使用原 offset-1 Chain，更新为 X_init Exp(delta)。SciPy 复用 TRF、2-point Jacobian、500 次函数预算、1e-10 的三项终止公差和 f_scale=1。分量顺序与 Step5A 一致。

对每个分量，令 z=r²。z≤1 时 rho(z)=z、rho′=1、rho″=0。z>1 时 rho(z)=2√z−1、rho′=1/√z、rho″=−0.5/z^(3/2)。回调把这三行分别乘以该边的同一正权重，SciPy 内置的 1/2 因子给出标准 Huber 代价之和。w=1 时严格还原原目标。鲁棒阈值在原每分量归一化残差上判断。权重在过滤断链外的边之前全部校验，零、负数、非有限或缺失值会被拒绝。

原 Step5A 的 edge_weight 只存于清单。Step5B 的固定 GRAPH_WEIGHT 只影响额外的 latent 项。历史求解器均未改动。
