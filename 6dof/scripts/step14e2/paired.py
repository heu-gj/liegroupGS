"""Step14E-2B endpoint and convergence contrasts, exclusively after the global seal."""

import numpy as np
import pandas as pd
from .common import R, RUNS, STEPS, read, sealed, sha, table

PROTOCOLS = ("P2_shared", "P2", "P1", "P0")
WIDTHS = (160, 640)
QUALITY = ("psnr", "ssim", "lpips")
LAGS = (1, 2, 3, 5, 8, 10)
POSE = ("ate_m", "rot_deg") + tuple(
    f"rpe{k}_{kind}" for k in LAGS for kind in ("t", "r")
)
PAIRS = [(3, 0), (3, 1), (3, 2), (3, 4), (3, 5), (2, 1)]
CONTRASTS = [
    (f"S{i}-{mode}", f"S{j}-{mode}") for mode in ("F", "J") for i, j in PAIRS
] + [(f"S{i}-J", f"S{i}-F") for i in range(6)]
INDEX = ["protocol", "width", "run"]


def read_table(name, checkpoints=False):
    x = pd.read_csv(R / (name + ".csv"))
    x = x[x.run.isin(RUNS)].copy()
    if not checkpoints:
        if "step" in x:
            x = x[x.step == 3000]
        else:
            x["step"] = 3000
    assert set(x.protocol) == set(PROTOCOLS) and set(x.width) == set(WIDTHS)
    assert set(x.run) == set(RUNS) and len(x.groupby(INDEX)) == 96
    assert np.isfinite(x[list(QUALITY)].to_numpy()).all()
    return x


def normalized_auc(vals):
    # Integrate on the original irregular step grid, no extrapolation to step 0.
    return float(
        np.trapz(np.asarray(vals, dtype=float), x=STEPS) / (STEPS[-1] - STEPS[0])
    )


def costs(frozen):
    data = read(R / "compatibility.json")["costs"]
    corrections = {
        f"S{i}": data[f"U-{k}1-V4"]["whole"]["ms"]
        for i, k in [(1, "G"), (2, "M"), (3, "D"), (4, "D")]
    }
    corrections["S0"] = 0.0
    corrections["S5"] = read(R / "S5_refine.json")["duration_s"] * 1e3
    rows = {}
    for run in RUNS:
        name = run.split("-")[0]
        meta = read(R / f"{run}_fit.json")
        path = R / f"{run}_curve.csv"
        assert sha(path) == meta["curve_sha"] == frozen["runs"][run]["curve"]
        train = pd.read_csv(path)
        assert len(train) == 3000 and set(train.run) == {run}
        np.testing.assert_array_equal(train.step, np.arange(1, 3001))
        moves = meta["movement"]
        rows[run] = dict(
            correction_ms=corrections[name],
            init_s=read(R / f"{name}_init.json")["duration_s"],
            train_s=meta["train_s"],
            peak_mib=meta["peak_mib"],
            camera_shift_units=moves["translation_rms"],
            camera_rotation_deg=moves["rotation_rms_deg"],
            changed_cameras=moves["changed_cameras"],
            first_loss=train.loss.iloc[0],
            loss_1_100=train.loss.iloc[:100].mean(),
            loss_1_600=train.loss.iloc[:600].mean(),
            loss_last500=train.loss.iloc[-500:].mean(),
            loss_1_3000=train.loss.mean(),
        )
    return rows


def changes(a, b, metrics):
    return {"delta_" + k: float(a[k] - b[k]) for k in metrics}


def interaction_table(endpoints):
    rows = []
    for w in WIDTHS:
        for p in PROTOCOLS:
            for i, j in PAIRS:
                a, b = f"S{i}", f"S{j}"
                fixed = endpoints[a + "-F", b + "-F", p, w]
                joint = endpoints[a + "-J", b + "-J", p, w]
                entry = dict(candidate=a, reference=b, protocol=p, width=w, step=3000)
                for k in (*QUALITY, *POSE, "ate_mm", "train_psnr", "time_mean_psnr"):
                    key = "delta_" + k
                    f, t = fixed[key], joint[key]
                    entry["fixed_" + key] = f
                    entry["joint_" + key] = t
                    entry["interaction_" + k] = t - f
                    # Cross-check against the two independent within-arm comparisons.
                    u = endpoints[a + "-J", a + "-F", p, w][key]
                    v = endpoints[b + "-J", b + "-F", p, w][key]
                    np.testing.assert_allclose(t - f, u - v, atol=1e-9)
                rows.append(entry)
    assert len(rows) == 48
    table("paired_interactions.csv", rows)
    return rows


def paired_frames(a, b, labels):
    assert len(a) == len(b) == 45 and a.index.equals(b.index) and a.index.is_unique
    assert a.trajectory.equals(b.trajectory)
    assert len(set(a.trajectory)) == 3 and a.groupby("trajectory").size().eq(15).all()
    d = a[list(QUALITY)] - b[list(QUALITY)]
    means = d.groupby(a.trajectory).mean()
    frames = []
    tracks = []
    for i in a.index:
        frame = dict(**labels, frame=int(i), trajectory=a.at[i, "trajectory"])
        for key in QUALITY:
            frame["candidate_" + key] = a.at[i, key]
            frame["reference_" + key] = b.at[i, key]
            frame["delta_" + key] = d.at[i, key]
        frames.append(frame)
    for traj, g in d.groupby(a.trajectory):
        entry = dict(**labels, trajectory=traj, n=len(g))
        for key in QUALITY:
            direction = -1 if key == "lpips" else 1
            entry.update(
                {
                    "delta_" + key: g[key].mean(),
                    key + "_wins": int((direction * g[key] > 0).sum()),
                    key + "_ties": int((g[key] == 0).sum()),
                }
            )
        tracks.append(entry)
    row = dict(views=len(d), trajectories=len(means))
    for key in QUALITY:
        direction = -1 if key == "lpips" else 1
        gain = direction * d[key]
        lo = gain.idxmin()
        hi = gain.idxmax()
        reduced = (means[key].sum() - means[key]) / (len(means) - 1)
        worst_a = (direction * a[key]).idxmin()
        worst_b = (direction * b[key]).idxmin()
        row.update(
            {
                key + "_wins": int((gain > 0).sum()),
                key + "_win_fraction": float((gain > 0).mean()),
                key + "_ties": int((gain == 0).sum()),
                key + "_losses": int((gain < 0).sum()),
                key + "_traj_wins": int((direction * means[key] > 0).sum()),
                key + "_traj_ties": int((means[key] == 0).sum()),
                key + "_leave_one_min": reduced.min(),
                key + "_leave_one_max": reduced.max(),
                key + "_worst_frame": int(lo),
                key + "_worst_delta": float(d.at[lo, key]),
                key + "_best_frame": int(hi),
                key + "_best_delta": float(d.at[hi, key]),
                key + "_candidate_worst_frame": int(worst_a),
                key + "_reference_worst_frame": int(worst_b),
                key
                + "_difference_of_worst": float(
                    a.at[worst_a, key] - b.at[worst_b, key]
                ),
            }
        )
    return row, frames, tracks


def compare():
    frozen = sealed()
    summary = read_table("summary").set_index(INDEX, verify_integrity=True).sort_index()
    views = (
        read_table("per_view")
        .set_index(INDEX + ["frame"], verify_integrity=True)
        .sort_index()
    )
    curve = (
        read_table("convergence", checkpoints=True)
        .set_index(INDEX + ["step"], verify_integrity=True)
        .sort_index()
    )
    assert (
        len(summary) == 96 and len(views) == 96 * 45 and len(curve) == 96 * len(STEPS)
    )
    costs_by_run = costs(frozen)
    metrics = list(QUALITY) + ["train_psnr"] + list(POSE)
    assert np.isfinite(summary[metrics].to_numpy()).all()
    assert np.isfinite(curve[metrics].to_numpy()).all()
    rows = []
    frames = []
    tracks = []
    steps = []
    for width in WIDTHS:
        for protocol in PROTOCOLS:
            start = (protocol, width)
            by_run = {}
            for m in RUNS:
                loc = start + (m,)
                s, v, c = summary.loc[loc], views.loc[loc], curve.loc[loc]
                assert c.index.tolist() == STEPS
                for step in (300, 600):
                    np.testing.assert_allclose(
                        c.loc[step, list(POSE)].astype(float),
                        c.loc[100, list(POSE)].astype(float),
                        atol=1e-9,
                    )
                np.testing.assert_allclose(
                    c.loc[3000, metrics].astype(float),
                    s[metrics].astype(float),
                    atol=1e-7,
                    rtol=1e-7,
                )
                np.testing.assert_allclose(
                    v[list(QUALITY)].mean(),
                    s[list(QUALITY)].astype(float),
                    atol=1e-7,
                    rtol=1e-7,
                )
                by_run[m] = (s, v, c)
            for a, b in CONTRASTS:
                sa, va, ca = by_run[a]
                sb, vb, cb = by_run[b]
                labels = dict(candidate=a, reference=b, protocol=protocol, width=width)
                measured, vrows, trows = paired_frames(va, vb, labels)
                row = dict(
                    **labels,
                    step=3000,
                    **changes(sa, sb, metrics),
                    **measured,
                    **changes(costs_by_run[a], costs_by_run[b], costs_by_run[a]),
                )
                row["delta_ate_mm"] = row["delta_ate_m"] * 1000
                row["delta_train_val_gap"] = row["delta_train_psnr"] - row["delta_psnr"]
                for k in POSE:
                    # Step 100 has the exact starting cameras in every run.
                    row["initial_delta_" + k] = ca.at[100, k] - cb.at[100, k]
                for step in STEPS:
                    delta = changes(ca.loc[step], cb.loc[step], metrics)
                    steps.append(dict(**labels, step=step, **delta))
                    row["delta_psnr_s" + str(step)] = delta["delta_psnr"]
                for k in (*QUALITY, "train_psnr"):
                    row["delta_time_mean_" + k] = normalized_auc(ca[k] - cb[k])
                for prefix in ("candidate", "reference"):
                    costs_row = costs_by_run[labels[prefix]]
                    for k in (
                        "correction_ms",
                        "train_s",
                        "init_s",
                        "camera_shift_units",
                        "camera_rotation_deg",
                    ):
                        row[prefix + "_" + k] = costs_row[k]
                rows.append(row)
                frames.extend(vrows)
                tracks.extend(trows)
    assert (
        len(rows) == 144
        and len(frames) == 6480
        and len(tracks) == 432
        and len(steps) == 1152
    )
    for name, data in [
        ("paired", rows),
        ("paired_views", frames),
        ("paired_trajectories", tracks),
        ("paired_checkpoints", steps),
    ]:
        table(name + ".csv", data)
    endpoints = {
        (r["candidate"], r["reference"], r["protocol"], r["width"]): r for r in rows
    }
    consistency = []
    for w in WIDTHS:
        for a, b in CONTRASTS:
            shared = endpoints[a, b, "P2_shared", w]
            own = endpoints[a, b, "P2", w]
            rec = dict(candidate=a, reference=b, width=w)
            for key in [*QUALITY, "ate_mm", "rot_deg", "time_mean_psnr"]:
                u = shared["delta_" + key]
                v = own["delta_" + key]
                rec[key + "_shared_delta"] = u
                rec[key + "_P2_delta"] = v
                rec[key + "_same_sign"] = bool(np.sign(u) == np.sign(v))
            rec["same_all_nvs_directions"] = all(rec[k + "_same_sign"] for k in QUALITY)
            consistency.append(rec)
    table("paired_protocols.csv", consistency)
    report(rows, tracks, consistency, interaction_table(endpoints))
    print(
        len(rows),
        "pairs,",
        len(steps),
        "checkpoint rows,",
        len(tracks),
        "trajectory rows,",
        len(frames),
        "views",
    )


def report(rows, tracks, consistency, interactions):
    lines = [
        "# Step14E-2B · 预登记方法配对比较",
        "",
        "**Replica office_2 / seed 401，探索性 Pilot。** 主要比较使用 P2_shared、160×120 和第 3000 步。每个对照都使用相同的 45 个 VAL 相机，无筛选。每轨 15 帧，仅有 3 条验证轨迹，不将相邻帧作为独立统计样本。",
        "",
        "差值全部按左减右计算。PSNR、SSIM 越高越好，LPIPS、位姿误差、损失越低越好。帧与轨迹胜负均按未舍入均值严格比较，零差记平局。三元数列始终按 PSNR / SSIM / LPIPS 排列。",
        "",
        "S0 为全局 VGGT，S1 为几何网络，S2 为 16 维 MLP，S3 为 DeepLie，S4 只替换相机，S5 为纯视觉优化。S1 到 S4 均使用 C1。F 表示固定相机，J 在第 601 步开始进行联合优化。",
        "",
        "[端点与逐项胜率](paired.csv) · [逐轨迹](paired_trajectories.csv) · [逐帧](paired_views.csv) · [固定检查点](paired_checkpoints.csv) · [两协议一致性](paired_protocols.csv) · [联合优化影响](paired_interactions.csv)",
        "",
        "## P2_shared 与 P2 方向一致性",
        "",
        "P2_shared 使用原始 E5a 的共享变换，P2 按各自的 210 个 TRAIN 中心拟合全场景变换。两个协议都使用封存后的 TRAIN GT。下表“同向”按三项未舍入差值的符号分别判断，均为零也记同向。方向一致不代表显著改善。",
        "",
    ]

    def add(header, series):
        lines.extend(
            [
                "|" + "|".join(header) + "|",
                "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
            ]
        )
        for fields in series:
            assert len(fields) == len(header)
            lines.append("|" + "|".join(map(str, fields)) + "|")
        lines.append("")

    def label(r):
        return r["candidate"] + " − " + r["reference"]

    def triple(v, pattern):
        return " / ".join(
            f"{v[pattern.format(k)]:+.{p}f}" for k, p in zip(QUALITY, [4, 5, 5])
        )

    def rates(v):
        return " / ".join(f"{v[k+'_win_fraction']*100:.1f}" for k in QUALITY)

    def wins(v):
        return " / ".join(str(v[k + "_traj_wins"]) for k in QUALITY)

    def lag(v, k):
        return f"{1000*v[f'delta_rpe{k}_t']:+.2f} / {v[f'delta_rpe{k}_r']:+.4f}"

    def pts(r):
        return r["candidate"], r["reference"], r["width"], r["protocol"]

    def worst(r, k):
        return f"#{r[k+'_worst_frame']} {r[k+'_worst_delta']:+.5f}"

    by_id = {(pts(t), t["trajectory"]): t for t in tracks}
    names = sorted({t["trajectory"] for t in tracks})
    for w in WIDTHS:
        lines.extend([f"### {w}×{w*3//4}", ""])
        add(
            ["比较", "P2_shared 差值", "P2 差值", "同向"],
            (
                [
                    label(t),
                    triple(t, "{}_shared_delta"),
                    triple(t, "{}_P2_delta"),
                    " / ".join("是" if t[k + "_same_sign"] else "否" for k in QUALITY),
                ]
                for t in consistency
                if t["width"] == w
            ),
        )
    lines.extend(
        [
            "## 联合优化前后的方法差异",
            "",
            "两种训练模式均使用第 3000 步。以 S3 − S2 为例，最后一列为 (S3-J − S2-J) − (S3-F − S2-F)。PSNR 和 SSIM 为正表示候选方法的相对表现上升，LPIPS 为负表示相对表现上升。若候选在 Fixed 时落后，差距缩小仍可能落后。其余协议与分辨率见 [联合优化影响](paired_interactions.csv)。",
            "",
        ]
    )
    add(
        ["比较", "协议", "Fixed 差值", "Joint 差值", "Joint 差值 − Fixed 差值"],
        (
            [
                label(t),
                t["protocol"],
                triple(t, "fixed_delta_{}"),
                triple(t, "joint_delta_{}"),
                triple(t, "interaction_{}"),
            ]
            for t in interactions
            if t["width"] == 160 and t["protocol"] in {"P2_shared", "P2"}
        ),
    )
    lines.extend(
        [
            "## TRAIN 收敛与开销",
            "",
            "光度损失取同一图像采样顺序下的第 1 步、前 100 步、末 500 步与全部 3000 步均值。位姿更新是相对各自起点的调整量，平移以场景单位计。修正耗时为 210 帧的额外前向或求解耗时，S0 记零，S4 按同一份 DeepLie 预测的调用成本列示。S5 含缓存加载和 650 步几何优化，复用的匹配提取未计时。共享主机耗时用于描述成本，不能作为硬件加速比。",
            "",
        ]
    )
    add(
        [
            "比较",
            "Δ初始单步",
            "Δ前100",
            "Δ末500",
            "Δ全程",
            "Δ平移调整",
            "Δ转角调整 °",
            "Δ修正 ms",
            "Δ训练 s",
        ],
        (
            [
                label(t),
                *[
                    f"{t['delta_'+k]:+.6f}"
                    for k in (
                        "first_loss",
                        "loss_1_100",
                        "loss_last500",
                        "loss_1_3000",
                        "camera_shift_units",
                        "camera_rotation_deg",
                    )
                ],
                f"{t['delta_correction_ms']:+.2f}",
                f"{t['delta_train_s']:+.2f}",
            ]
            for t in rows[: len(CONTRASTS)]
        ),
    )
    lines.extend(
        [
            "## 端点、轨迹稳定性与检查点",
            "",
            "位姿误差来自 210 个 TRAIN 建图相机。ATE 和各跨度平移以 mm 表示，旋转以度表示，P0 的场景单位仅作 1 单位 = 1 米的数值假设。六列 RPE 均按平移 / 旋转显示，只在真实轨迹内部取帧对。初始位姿取第 100 步相机，当时全部相机仍冻结。",
            "",
            "最差配对帧按每项指标对候选最不利的同帧差值选取，正号保留数学方向。另在 CSV 报告两方法各自最差帧的分数之差。删轨范围取依次删除一条验证轨迹后剩余两轨的平均差。",
            "",
            "时间均值使用第 100 至 3000 步八个固定检查点的梯形积分除以 2900。它同时反映早期和后期性能。与第 100、600、1500 步以及终点差值一起阅读，不把最终水平的变化直接解释为收敛速度变化。所有检查点均在终点封存后统一评分。",
            "",
        ]
    )
    for w in WIDTHS:
        for protocol in PROTOCOLS:
            group = [r for r in rows if r["width"] == w and r["protocol"] == protocol]
            lines.extend([f"### {protocol} · {w}×{w*3//4}", ""])
            add(
                [
                    "比较",
                    "ΔPSNR / SSIM / LPIPS",
                    "帧胜率 %",
                    "轨胜数 / 3",
                    "ΔATE mm",
                    "Δ旋转 °",
                    "ΔTRAIN PSNR",
                ],
                (
                    [
                        label(t),
                        triple(t, "delta_{}"),
                        rates(t),
                        wins(t),
                        f"{t['delta_ate_mm']:+.3f}",
                        f"{t['delta_rot_deg']:+.4f}",
                        f"{t['delta_train_psnr']:+.4f}",
                    ]
                    for t in group
                ),
            )
            lines.extend(
                ["<details><summary>逐轨迹、最差帧、六跨度及收敛差值</summary>", ""]
            )
            add(
                ["比较", *names, "删轨 ΔPSNR 范围"],
                (
                    [
                        label(t),
                        *[triple(by_id[pts(t), n], "delta_{}") for n in names],
                        f"{t['psnr_leave_one_min']:+.4f} 至 {t['psnr_leave_one_max']:+.4f}",
                    ]
                    for t in group
                ),
            )
            add(
                ["比较", "PSNR 最差帧 Δ", "SSIM 最差帧 Δ", "LPIPS 最差帧 Δ"],
                ([label(t), *[worst(t, k) for k in QUALITY]] for t in group),
            )
            add(
                ["比较", *[f"ΔRPE {i}" for i in LAGS]],
                ([label(t), *[lag(t, k) for k in LAGS]] for t in group),
            )
            add(
                [
                    "比较",
                    "Δ初始ATE mm",
                    "Δ初始角 °",
                    "Δ100 dB",
                    "Δ600 dB",
                    "Δ1500 dB",
                    "Δ时间均值 dB",
                    "Δ3000 dB",
                ],
                (
                    [
                        label(t),
                        f"{1000*t['initial_delta_ate_m']:+.3f}",
                        f"{t['initial_delta_rot_deg']:+.4f}",
                        *[
                            f"{t[k]:+.4f}"
                            for k in [
                                "delta_psnr_s100",
                                "delta_psnr_s600",
                                "delta_psnr_s1500",
                                "delta_time_mean_psnr",
                                "delta_psnr_s3000",
                            ]
                        ],
                    ]
                    for t in group
                ),
            )
            lines.extend(["</details>", ""])
    (R / "paired.md").write_text("\n".join(lines))


if __name__ == "__main__":
    compare()
