"""Publish data feasibility, without implying any downstream pilot ran."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SPLITS = ("train", "val")
COLORS = {"train": "#227989", "val": "#AF693F"}


def archive_feasibility(results, figures, receipts, masks, paths, ready):
    figures.mkdir(parents=True, exist_ok=True)
    plot_edges(figures, receipts, masks)
    plot_graph(figures, masks)
    plot_paths(figures, paths)

    lines = ["# Step10A 长基线 RGB-D 可行性审计", "",
             "本轮仅涉及 office_2 / seed401，复用 Step9 冻结划分和局部观测。"
             "同轨迹相隔五帧的两端单独做 ORB 双向匹配、深度反投影和 PnP。"
             "沿用 Step5A 的 2 px RANSAC 重投影阈值、至少 15 个内点和 25% 内点率。", "",
             "| 划分 | offset5 候选 | 有效边 | 覆盖轨迹 | 接受率 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for split in SPLITS:
        r = receipts[split]
        lines.append(f"| {split.upper()} | {r['candidates']} | {r['count']} | "
                     f"{r['trajectories_covered']}/{len(r['trajectories'])} | {r['accepted_rate']:.1%} |")
    if ready:
        lines.extend(["", "TRAIN 数据达到两项门槛。以下是下游实验之前的图和观测审计。"])
    else:
        lines.extend(["", "**BLOCKED**。TRAIN 达到的边数和轨迹覆盖均低于预设的 20 条、8 条门槛。"
                      "只保留观测可行性结果，不启动梯度标定、Smoke 或正式训练。"])
    lines += ["", "## 有效边质量与路径组合差异", "",
              "| 划分 | 内点中位数 | 重投影 RMSE 中位数 (px) | 完整路径对 | 平移差异中位数 / P90 (m) | 旋转差异中位数 / P90 (°) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for split in SPLITS:
        r = receipts[split]
        t, rot = r["path_difference"].values()
        geometry = ["—", "—"] if not t else [f"{x['median']:.3f} / {x['p90']:.3f}" for x in (t, rot)]
        median = [f"{r['pnp_quality'][key]['median']:.2f}" if key in r["pnp_quality"] else "—"
                  for key in ("inliers", "rmse")]
        lines.append(f"| {split.upper()} | {median[0]} | {median[1]} | {r['path_overlap']} | {geometry[0]} | {geometry[1]} |")
    lines += ["", "路径差异来自直接 PnP 观测与五段相邻观测的组合。两者都含测量噪声，该差异无法判定哪一种观测更接近真实运动。"
              "路径组合只用于诊断。边文件、候选记录和报告都未使用 GT 参与匹配或筛选。", "",
              "## 图连通性", "",
              "| 划分 | 条件 | 总边 | offset5 边 | 有边相机 | 轨迹覆盖 | 分量数（含孤立相机） |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for split in SPLITS:
        for condition in ("full", "sparse"):
            g = masks[split][condition]
            components = sum(len(v["components"]) for v in g["trajectories"].values())
            lines.append(f"| {split.upper()} | {condition} | {g['count']} | {g['by_offset'].get(5, 0)} | "
                         f"{g['cameras_with_edges']} | {g['trajectories_covered']}/{len(g['trajectories'])} | {components} |")
    lines += ["", "在 TRAIN 和 VAL 内分别用固定种子生成稀疏掩码，保留全部通过筛选的 offset5 边。"
              "TRAIN 删除 118/295 条局部观测，VAL 删除 33/82 条。边的 ID、SHA-256、每条轨迹的边数和分量大小均已归档。", "",
              "## 科研判断", ""]
    if not ready:
        lines += ["当前冻结观测在长基线下覆盖不足，因此本轮无法判断 C1 是否改善长距离位姿、"
                  "是否在稀疏条件下更稳定，也无法比较两种 VAL 模式。结果 A–D 保持未判定。"
                  "本轮没有新增位姿、渲染、梯度标定或训练指标。", ""]
    lines += ["Step9 历史数据和结果保留原样。TEST 未访问。", ""]
    (results / "diagnosis.md").write_text("\n".join(lines))


def plot_edges(figures, receipts, masks):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.4), layout="constrained")
    offsets = [1, 2, 3, 5]
    for ax, split in zip(axes, SPLITS):
        counts = [masks[split]["full"]["by_offset"].get(k, 0) for k in offsets]
        bars = ax.bar([str(k) for k in offsets], counts, color=["#6E7B89"]*3 + [COLORS[split]])
        ax.bar_label(bars, padding=3)
        ax.set(title=f"{split.upper()} · offset5 accepted {counts[-1]}/{receipts[split]['candidates']}",
               xlabel="Temporal offset", ylim=(0, max(counts) * 1.23), ylabel="Accepted edges")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "edges_by_offset.png", dpi=170)
    plt.close(fig)


def plot_graph(figures, masks):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6), layout="constrained")
    for ax_row, split in zip(axes, SPLITS):
        f = masks[split]["full"]["trajectories"]
        s = masks[split]["sparse"]["trajectories"]
        x = np.arange(len(f))
        labels = [track.split("_")[-1] for track in f]
        for ax, key, name in zip(ax_row, [lambda t: t["edges"], lambda t: len(t["components"])],
                                 ("Edges", "Connected components")):
            ax.bar(x - .17, [key(t) for t in f.values()], width=.34, label="Full", color="#227989")
            ax.bar(x + .17, [key(t) for t in s.values()], width=.34, label="Sparse", color="#AF693F")
            ax.set(xticks=x, xticklabels=labels, xlabel=f"{split.upper()} trajectory ID", ylabel=name)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.savefig(figures / "full_sparse_connectivity.png", dpi=170)
    plt.close(fig)


def plot_paths(figures, paths):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.3), layout="constrained")
    keys = ("translation_difference_m", "rotation_difference_deg")
    for ax, key, label in zip(axes, keys, ("Translation difference (m)", "Rotation difference (°)")):
        for split in SPLITS:
            values = sorted(r[key] for r in paths if r["split"] == split)
            if values:
                ax.ecdf(values, color=COLORS[split], label=f"{split.upper()} (n={len(values)})")
        ax.set(xlabel=label, ylabel="Fraction of complete paths")
        ax.spines[["top", "right"]].set_visible(False)
    if paths:
        axes[0].legend(frameon=False)
    fig.savefig(figures / "path_vs_direct_motion.png", dpi=170)
    plt.close(fig)
