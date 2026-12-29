"""Descriptive paired diagnostics only. Never call training or choose an endpoint."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from step14e2d2.experiment import GROUPS, PROTOCOLS, CONTRASTS

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "results/step14E2D2"
G = R / "gpu"
W = ROOT / "outputs/step14E2D2"
F = ROOT / "figures/step14E2D2"
METRICS = ["psnr", "ssim", "lpips"]
LABEL = ["VGGT", "R4 · original", "R4 · rebuilt", "R4 · fused", "VGGT · fused"]
COLORS = ["#173552", "#a94830", "#006c86", "#187356", "#875ba8"]


def read(p):
    return json.loads(p.read_text())


def cloud_table():
    audit = read(R / "input_audit.json")
    rows = []
    with np.load(W / "clouds.npz", allow_pickle=False) as bank:
        for g, base in zip(GROUPS, ["G0", "G0", "G1", "G2", "G0"]):
            d = read(G / f"{g}_init.json")
            assert d["xyz_sha"] == audit["cloud_sha256"][g]
            delta = np.linalg.norm(bank[g].astype(float) - bank[base], axis=1)
            curve = pd.read_csv(G / f"{g}-F_curve.csv")
            report = read(G / f"{g}-F_fit.json")
            row = dict(
                group=g,
                relative_to=base,
                count=len(delta),
                changed=int((delta > 0).sum()),
                median_displacement=np.median(delta),
                p90_displacement=np.percentile(delta, 90),
                source_px_median=d["source_px_median"],
                source_px_p90=d["source_px_p90"],
                source_behind=d["source_behind"],
                smoke_empty=len(d["initial_empty_train"]),
                mean_initial_loss=d["mean_initial_loss"],
                last100_mean_loss=curve.loss.tail(100).mean(),
                train_s=report["train_seconds"],
                peak_MiB=report["peak_mib"],
            )
            if "held_offsets" in d:
                diag = d["held_offsets"]
                pre, post = diag["median_abs_log_z_before_after"]
                p90a, p90b = diag["p90_abs_log_z_before_after"]
                row.update(
                    supported=sum(d["support_histogram"][2:]),
                    common=diag["common"],
                    lost=diag["lost"],
                    gained=diag["gained"],
                    median_before=pre,
                    median_after=post,
                    median_reduction_pct=100 * (1 - post / pre),
                    p90_before=p90a,
                    p90_after=p90b,
                )
                assert row["changed"] == d["points_changed"]
            rows.append(row)
    pd.DataFrame(rows).to_csv(R / "initialization.csv", index=False)


def frame_tables():
    allrows = pd.concat(
        [pd.read_csv(G / f"{g}-F_frames.csv") for g in GROUPS], ignore_index=True
    )
    out, paired = [], []
    hist = pd.read_csv(R.parent / "step14E1/E5a-F_frames.csv")
    for protocol in PROTOCOLS:

        def scores(df):
            sel = df[(df.protocol == protocol) & (df.resolution == "160x120")]
            assert len(sel) == 45 and sel.status.eq("ok").all()
            return sel.set_index(["trajectory", "frame"])[METRICS].sort_index()

        scores_by = {g: scores(allrows[allrows.method == f"{g}-F"]) for g in GROUPS}
        differences = {f"{a}-{b}": scores_by[a] - scores_by[b] for a, b in CONTRASTS}
        differences["fusion_interaction"] = differences["G3-G2"] - differences["G4-G0"]
        differences["G0-E5a"] = scores_by["G0"] - scores(hist)
        for name, d in differences.items():
            assert np.isfinite(d.to_numpy()).all()
            win = d * np.array([1, 1, -1]) > 0
            paired.append(d.reset_index().assign(protocol=protocol, contrast=name))
            rows = d.groupby(level=0).mean()
            loo = (rows.sum() - rows) / 2
            row = dict(
                protocol=protocol,
                contrast=name,
                pairs=len(d),
                simultaneous_wins=int(win.all(axis=1).sum()),
                simultaneous_losses=int(
                    (d * np.array([1, 1, -1]) < 0).all(axis=1).sum()
                ),
            )
            for k in METRICS:
                row.update(
                    {
                        f"{k}_mean": d[k].mean(),
                        f"{k}_median": d[k].median(),
                        f"{k}_wins": win[k].sum(),
                        f"{k}_track_wins": int(
                            ((rows[k] if k != "lpips" else -rows[k]) > 0).sum()
                        ),
                        f"{k}_drop1_min": loo[k].min(),
                        f"{k}_drop1_max": loo[k].max(),
                    }
                )
            out.append(row)
    frame = pd.concat(paired, ignore_index=True)
    frame.to_csv(R / "frame_deltas.csv", index=False)
    pd.DataFrame(out).to_csv(R / "sensitivity.csv", index=False)
    pd.concat([pd.read_csv(G / f"{g}-F_trajectory.csv") for g in GROUPS]).query(
        'split=="val"'
    ).to_csv(R / "trajectories.csv", index=False)


def md_tables():
    s = pd.read_csv(G / "summary.csv")
    p = pd.read_csv(G / "paired.csv")
    tr = pd.read_csv(R / "trajectories.csv")
    lines = [
        "# Step14E-2D-2 完整指标",
        "",
        "所有组均为 3,000 步 Fixed 终点。PSNR（dB）与 SSIM 越高越好，LPIPS 越低越好。轨迹用编号后缀标识。表中保留小数，完整精度见 [汇总](gpu/summary.csv)、[逐轨迹](trajectories.csv) 和 [配对](gpu/paired.csv)。",
        "",
    ]

    def table(head, body):
        lines.extend(
            ["| " + " | ".join(head) + " |", "|:---|" + "---:|" * (len(head) - 1)]
        )
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in body)
        lines.append("")

    lines.extend(["## 210 个建图视角", ""])
    table(
        ["组", "PSNR", "SSIM", "LPIPS", "平均 α", "空白", "α 均值 < 0.1"],
        [
            [
                x.method[:2],
                f"{x.train_psnr:.4f}",
                f"{x.train_ssim:.6f}",
                f"{x.train_lpips:.6f}",
                f"{x.train_alpha_mean:.5f}",
                x.train_blank,
                x.train_low,
            ]
            for x in s[s.protocol == PROTOCOLS[0]].itertuples()
        ],
    )
    for prot in PROTOCOLS:
        lines.extend(
            [
                f"## {prot} · 45 个留出视角",
                "",
                "位姿列为同协议对齐后 210 个建图相机与参考值的 RMSE。像素覆盖率按 α > 0.5 计算。",
                "",
            ]
        )
        table(
            [
                "组",
                "PSNR",
                "SSIM",
                "LPIPS",
                "覆盖率",
                "空白",
                "低覆盖",
                "中心 mm",
                "旋转 °",
            ],
            [
                [
                    x.method[:2],
                    f"{x.psnr:.4f}",
                    f"{x.ssim:.6f}",
                    f"{x.lpips:.6f}",
                    f"{x.alpha_gt_half:.2%}",
                    x.blank,
                    x.low,
                    f"{x.t_rmse*1000:.2f}",
                    f"{x.rot_rmse:.3f}",
                ]
                for x in s[s.protocol == prot].itertuples()
            ],
        )
        lines.extend(["### 各轨迹的 15 帧均值", ""])
        table(
            ["组", "轨迹", "PSNR", "SSIM", "LPIPS", "平均 α", "空白", "失败"],
            [
                [
                    x.method[:2],
                    x.trajectory[-3:],
                    f"{x.psnr:.4f}",
                    f"{x.ssim:.6f}",
                    f"{x.lpips:.6f}",
                    f"{x.alpha_mean:.5f}",
                    x.blank,
                    x.failures,
                ]
                for x in tr[tr.protocol == prot]
                .sort_values(["trajectory", "method"])
                .itertuples()
            ],
        )
        lines.extend(
            [
                "### 配对比较",
                "",
                "左组减右组。胜帧数按各指标有利方向严格比较，持平不计胜。",
                "",
            ]
        )
        table(
            ["比较", "轨迹", "帧数", "ΔPSNR", "胜", "ΔSSIM", "胜", "ΔLPIPS", "胜"],
            [
                [
                    x.contrast,
                    x.trajectory[-3:],
                    x.pairs,
                    f"{x.delta_psnr:+.5f}",
                    x.wins_psnr,
                    f"{x.delta_ssim:+.6f}",
                    x.wins_ssim,
                    f"{x.delta_lpips:+.6f}",
                    x.wins_lpips,
                ]
                for x in p[p.protocol == prot].itertuples()
            ],
        )
    (R / "tables.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    assert read(R / "verification.json")["passed"]
    cloud_table()
    frame_tables()
    md_tables()
