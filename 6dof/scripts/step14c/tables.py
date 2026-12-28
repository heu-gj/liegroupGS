"""Export descriptive tables without selecting or retraining any model."""

from .run import OUT, MAIN, pd, np
from step14as.scoring import T, R, S, MT, MR, MS


def df(name):
    return pd.read_csv(OUT / f"{name}.csv")


def table(f, cols, rows):
    print("\n| " + " | ".join(cols) + " |", file=f)
    print("|" + "---|" * len(cols), file=f)
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |", file=f)
    print(file=f)


def scale_pairs():
    """Signed MSE changes in mm squared for each prespecified comparison."""
    d = (
        df("scale_decomposition")
        .set_index(["split", "method", "trajectory"])
        .sort_index()
    )
    keys = ["split", "group", "candidate", "reference"]
    pairs = df("paired_comparison")[keys].drop_duplicates()
    rows = []
    for split, group, candidate, reference in pairs.itertuples(index=False):
        a = d.loc[(split, candidate), :]
        b = d.loc[(split, reference), :]
        fields = [T, "removable_rms_mm", "residual_rms_mm"]
        gains = b[fields].pow(2) - a[fields].pow(2)
        for path, (total, scale, residual) in zip(gains.index, gains.values):
            np.testing.assert_allclose(total, scale + residual, atol=1e-6)
            rows.append(
                dict(
                    split=split,
                    group=group,
                    candidate=candidate,
                    reference=reference,
                    trajectory=path,
                    gain_mm2=total,
                    scale_gain_mm2=scale,
                    residual_gain_mm2=residual,
                    scale_percent=100 * scale / total if abs(total) > 1e-7 else None,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "paired_scale_mse.csv", index=False)


def main():
    scale_pairs()
    with (OUT / "tables.md").open("w") as f:
        print(
            "# Step14C 完整表格\n\n仅限 Replica office_2 / seed401。所有误差越小越好，增益越大越好。位置及位移 RPE 单位为 mm，角度为度，ATE 为 m。形状误差无量纲。",
            file=f,
        )
        for split in ["val", "train"]:
            d = df(split + "_pose_metrics").set_index("method")
            print("##", split.upper(), "绝对与相对误差", file=f)
            table(
                f,
                [
                    "方法",
                    "位置",
                    "旋转",
                    "ATE",
                    "形状",
                    "位移 RPE",
                    "旋转 RPE",
                    "相对形状",
                    "位置中位",
                    "位置最差",
                    "旋转中位",
                    "旋转最差",
                ],
                [
                    [a]
                    + [
                        f"{r[k]:.5f}"
                        for k in [
                            T,
                            R,
                            "ate_m",
                            S,
                            MT,
                            MR,
                            MS,
                            "median_" + T,
                            "worst_" + T,
                            "median_" + R,
                            "worst_" + R,
                        ]
                    ]
                    for a, r in d.iterrows()
                ],
            )
        d = df("val_pose_metrics").set_index("method")
        print(
            "## 模型规模与代价\n\n耗时含并发训练及梯度记录。单轨迹推理排除 VGGT 和 R0。执行参数计入固定屏蔽下仍然计算的权重，连通参数剔除被遮蔽头列和不影响输出的编码分支。",
            file=f,
        )
        table(
            f,
            [
                "方法",
                "训练参数",
                "执行参数",
                "连通参数",
                "训练秒",
                "峰值 MB",
                "推理 ms",
                "前向额外 MB",
            ],
            [
                [
                    a,
                    r.parameters,
                    r.inference_parameters,
                    r.connected_parameters,
                    f"{r.train_s:.2f}",
                    f"{r.train_peak_MB:.3f}",
                    f"{r.inference_ms:.3f}",
                    f"{r.forward_extra_MB:.3f}",
                ]
                for a, r in d.iterrows()
            ],
        )
        print("## VAL 分轨迹误差\n\n每格按位置 / 旋转 / 形状排列。", file=f)
        paths = df("per_trajectory_metrics").query("split=='VAL'")
        table(
            f,
            ["方法", *sorted(paths.trajectory.unique())],
            [
                [
                    a,
                    *[
                        f"{r[T]:.2f} / {r[R]:.4f} / {r[S]:.5f}"
                        for _, r in g.sort_values("trajectory").iterrows()
                    ],
                ]
                for a, g in paths.groupby("method", sort=False)
            ],
        )
        print("## VAL 不同跨度的 RPE\n\n每格为位移 / 旋转。仅 k=1 用于训练。", file=f)
        h = df("multihorizon_rpe").query("split=='VAL' and trajectory=='ALL'")
        table(
            f,
            ["方法", "1", "2", "3", "5", "8", "10"],
            [
                [
                    a,
                    *[
                        f"{r.translation_rpe_mm:.2f} / {r.rotation_rpe_deg:.4f}"
                        for r in g.sort_values("k").itertuples()
                    ],
                ]
                for a, g in h.groupby("method", sort=False)
            ],
        )
        print(
            "## VAL 尺度与形状\n\n末列为相对 R0 的可缩放项 MSE 降幅占总位置 MSE 降幅的有符号比值。两项变化方向不同时比例可能超过 100%。负的总改善表示退化。",
            file=f,
        )
        z = df("scale_decomposition").query("split=='VAL' and trajectory=='ALL'")
        table(
            f,
            [
                "方法",
                "位置",
                "可缩放项",
                "残差",
                "位置 MSE 改善",
                "可缩放项 MSE 改善",
                "残差 MSE 改善",
                "比例 %",
            ],
            [
                [
                    r.method,
                    *[
                        f"{x:.3f}"
                        for x in [
                            r.translation_rmse_mm,
                            r.removable_rms_mm,
                            r.residual_rms_mm,
                            r.gain_mse,
                            r.scale_gain_mse,
                            r.residual_gain_mse,
                        ]
                    ],
                    "—" if np.isnan(r.scale_share_pct) else f"{r.scale_share_pct:.2f}",
                ]
                for r in z.itertuples()
            ],
        )
        print(
            "## VAL 全部配对分析\n\n每格依次为参照减候选的增益、相对百分比、改善轨迹数、删除任一轨迹后仍有改善的次数。两种计数各以 3 为分母。最后一列依次表示汇总位置和旋转是否同时改善、形状是否改善。",
            file=f,
        )
        p = df("paired_comparison").query("split=='VAL'")
        stability = (
            df("trajectory_stability")
            .groupby(["group", "candidate", "reference", "metric"])
            .improves.sum()
        )
        for group, tab in p.groupby("group", sort=False):
            print("###", group, file=f)
            rows = []
            for (a, b), g in tab.groupby(["candidate", "reference"], sort=False):
                record = [a, b]
                for k in [T, R, S, MT, MR, MS]:
                    r = g[g.metric == k].iloc[0]
                    record.append(
                        f"{r.gain:+.5f} / {r.percent:+.2f}% / {r.improved} / {stability.loc[group,a,b,k]}"
                    )
                record.append(
                    ("是" if r.both else "否") + " / " + ("是" if r["shape"] else "否")
                )
                rows.append(record)
            table(
                f,
                [
                    "候选",
                    "参照",
                    "位置",
                    "旋转",
                    "形状",
                    "位移 RPE",
                    "旋转 RPE",
                    "相对形状",
                    "同时改善 / 形状",
                ],
                rows,
            )
    report = OUT / "tables.md"
    report.write_text(report.read_text().rstrip() + "\n")
    with (OUT / "factorial.tex").open("w") as f:
        print(r"\begin{tabular}{llrrrrrr}", file=f)
        print(
            r"\hline Model & Loss & Pos. & Rot. & Shape & RPE-T & RPE-R & Rel. shape \\ \hline",
            file=f,
        )
        for a in MAIN:
            print(
                " & ".join(
                    [{"G": "Geometry", "M": "Latent MLP", "D": "DeepLie"}[a[2]], a[-2:]]
                    + [f"{d.at[a,k]:.4f}" for k in [T, R, S, MT, MR, MS]]
                )
                + r" \\",
                file=f,
            )
        print(r"\hline\end{tabular}", file=f)


if __name__ == "__main__":
    main()
