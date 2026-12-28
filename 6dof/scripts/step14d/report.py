"""Produce publication tables and numerical audits from the frozen run."""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from PIL import Image
from .common import W, OUT, FIG, ROOT, METHODS, RUNS, table, write, read, sha
from .collect import sealed


def records(name):
    return pd.read_csv(OUT / (name + ".csv"))


def publication():
    tex = []
    md = [
        "# office_2 / 401 可复核对照表",
        "",
        "每行三项依次为 PSNR（dB）、SSIM、LPIPS。越高越好的是前两项。所有数值均计入 45 帧，包括空画面。A 主协议只是单位错配诊断，不能据此主张方法有效性。括号内给出非空帧数。",
        "",
    ]
    correlations = []
    for file, suffix, label, caption in [
        (
            "summary",
            "",
            "主协议",
            "Primary queries. A assumes one visual unit per metre and is dominated by background. B uses estimated metric units.",
        ),
        (
            "sensitivity",
            "_sensitivity",
            "TRAIN 首轨基线敏感性",
            "Query translation converted by the predeclared first TRAIN trajectory after freezing. All models remain unchanged.",
        ),
    ]:
        x = records(file).set_index("method")
        md.extend(
            [
                "## " + label,
                "",
                "|初值|Fixed PSNR / SSIM / LPIPS|Joint PSNR / SSIM / LPIPS|",
                "|---|---|---|",
            ]
        )
        tex.extend(
            [
                r"\begin{table*}[t]",
                r"\centering\small",
                r"\caption{Replica office\_2, seed 401, exploratory pilot. "
                + caption
                + " Scores include all 45 views. $N$ counts nonempty views.}",
                r"\label{tab:step14d" + file + "}",
                r"\begin{tabular}{lrrrrrrrr}",
                r"\hline",
                r" & \multicolumn{4}{c}{Fixed} & \multicolumn{4}{c}{Joint} \\",
                r"ID & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & $N$ & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & $N$ \\ \hline",
            ]
        )
        for m in METHODS:
            row = [m]
            fields = [m]
            for p in "FJ":
                r = x.loc[p + "-" + m]
                scores = [f"{r.psnr:.4f}", f"{r.ssim:.5f}", f"{r.lpips:.5f}"]
                row.append(" / ".join(scores) + f" ({r.valid_views})")
                fields.extend([*scores, str(r.valid_views)])
            md.append("|" + "|".join(row) + "|")
            tex.append(" & ".join(fields) + r" \\")
        tex.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
        for group, rows in x.groupby(x.index.str[:3]):
            corr = rows.corr(numeric_only=True, method="spearman").psnr
            correlations.append(
                dict(
                    protocol=file,
                    group=group,
                    n=4,
                    **corr[
                        "t_rmse rot_rmse local_t local_r shape rpe1_t rpe1_r rpe10_t rpe10_r reprojection_px cloud_px alpha_mean loss_auc".split()
                    ].to_dict(),
                )
            )
        md.extend(
            [
                "",
                "所有差值均为左减右。帧胜数和轨胜数均按 PSNR / SSIM / LPIPS 顺序，分别以 45、3 为分母，平局不计胜。最差帧给出 PSNR 差值最小的全局帧号。位姿差列是两端对应 TRAIN 相机中心和方向的 RMS 间距，单位是本组场景单位与度。跨组平移单位不同，留空。",
                "",
                "|比较|ΔPSNR|ΔSSIM|ΔLPIPS|帧胜数|轨胜数|位姿差|最差帧 ΔdB|",
                "|---|---:|---:|---:|---|---|---|---|",
            ]
        )
        for r in records("paired_comparisons" + suffix).itertuples():
            gap = "—" if pd.isna(r.pose_gap_units) else f"{r.pose_gap_units:.4f}"
            md.append(
                f"|{r.candidate} vs {r.reference}|{r.delta_psnr:+.5f}|{r.delta_ssim:+.6f}|{r.delta_lpips:+.6f}|{r.psnr_wins}/{r.ssim_wins}/{r.lpips_wins}|{r.psnr_traj_wins}/{r.ssim_traj_wins}/{r.lpips_traj_wins}|{gap} / {r.pose_gap_deg:.3f}°|#{r.psnr_worst_frame} {r.psnr_worst_delta:+.4f}|"
            )
        md.append("")
    (OUT / "paper_tables.tex").write_text("\n".join(tex))
    (OUT / "comparisons.md").write_text("\n".join(md))
    table("descriptive_spearman.csv", correlations)


def audit():
    f = sealed()
    tests = {}
    for name in "step14a step14as step14b direct14b step14c step14cu step14d".split():
        p = W / ("test-" + name + ".log")
        lines = p.read_text().strip()
        assert lines.endswith("OK")
        count = int(re.search(r"Ran (\d+) tests", lines)[1])
        tests[name] = dict(
            count=count,
            passed=True,
            tests=[
                line.split(" ...")[0]
                for line in lines.splitlines()
                if line.startswith("test_")
            ],
            log=str(p),
            sha256=sha(p),
        )
    write(OUT / "regression.json", tests)
    fig = []
    for p in sorted(FIG.glob("*.png")):
        pdf = p.with_suffix(".pdf")
        assert pdf.read_bytes().startswith(b"%PDF-")
        with Image.open(p) as im:
            assert abs(im.info["dpi"][0] - 300) < 0.1
            im.verify()
        fig.append(dict(name=p.stem, png_sha256=sha(p), pdf_sha256=sha(pdf), dpi=300))
    assert len(fig) == len(list(FIG.glob("*.pdf"))) >= 17
    table("figure_index.csv", fig)
    meta = read(OUT / "score_audit.json")
    assert (
        not meta["failures"]
        and sha(OUT / "frozen_manifest.json") == meta["seal_sha256"]
    )
    for item in f["runs"].values():
        assert sha(item["log"]["path"]) == item["log"]["sha256"]
    for file, h in read(OUT / "historical_audit.json")["sha256"].items():
        assert sha(ROOT / file) == h
    for row in read(OUT / "input_manifest.json")["train"].values():
        assert sha(row["cache"]) == row["sha256"]
    x = records("training_curves")
    assert x.groupby("method").size().eq(3000).all() and len(x) == 48000
    z = np.load(W / "renders.npz")
    gt = z["GT"].astype(float)
    bg = float(np.mean(-10 * np.log10(np.mean((gt - 0.03) ** 2, axis=(1, 2, 3)))))
    diff = []
    views = records("per_view_nvs")
    for m in RUNS:
        rgb = z[m].astype(float)
        ps = -10 * np.log10(np.mean((rgb - gt) ** 2, axis=(1, 2, 3)))
        diff.extend(
            abs(ps - views[views.method == m].sort_values("index").psnr.to_numpy())
        )
    assert max(diff) < 1.0e-4
    train = records("run_status")
    write(
        OUT / "verification.json",
        dict(
            tests=sum(q["count"] for q in tests.values()),
            figure_pairs=len(fig),
            training_steps=len(x),
            total_train_loop_gpu_seconds=train.train_seconds.sum(),
            independent_fp64_psnr_max_abs=max(diff),
            background_rgb_0p03_posthoc_mean_psnr_db=bg,
            posthoc_note="Analytic PSNR reference for the fixed background against all real targets. No extra training or data selection.",
            primary_views=len(views),
            primary_and_sensitivity_replays=len(records("render_ledger")),
            fixed_warmup_vs_joint_max_abs_difference={
                m: float(
                    abs(
                        x[x.method == "F-" + m].loss.to_numpy()[:600]
                        - x[x.method == "J-" + m].loss.to_numpy()[:600]
                    ).max()
                )
                for m in METHODS
            },
        ),
    )


if __name__ == "__main__":
    audit()
    publication()
