"""Publish endpoint tables directly from the audited CSV outputs."""

import pandas as pd
from .common import R, sealed


def documents():
    sealed()
    pose = pd.read_csv(R / "pose_summary.csv")
    image = pd.read_csv(R / "summary.csv")
    latex = [
        r"% Step14E-2. Include with \input. No extra packages required.",
        r"% P2s = P2 shared, F = Fixed, J = Joint. All endpoints: step 3000.",
    ]
    lines = [
        "# Step14E-2 全部终点表",
        "",
        "Replica office_2，种子 401。位姿表使用 210 帧 TRAIN 建图相机。图像指标取 45 个已知相机视角的算术均值。F 固定相机，J 联合优化。P2s 表示 P2_shared。位姿与重建协议相同，统一以第 3000 步为终点。",
        "",
        "R0 为原始 VGGT。R1、R2、R3 分别为 Geometry、16 维 MLP、16 维 DeepLie。S0 到 S3 对应原始和 C1 的三种修正。S4 只改 DeepLie 相机。S5 使用纯视觉几何优化。",
        "",
        "ATE 与首帧相对平移 RMSE 单位为 mm，旋转 RMSE 单位为度。重投影误差以 160 × 120 网格计算，跨协议共用。PSNR 和差距单位为 dB，差距为 TRAIN 减 VAL。覆盖列是 alpha 大于 0.5 的像素占比，低覆盖是平均 alpha 低于 0.1 的视图数。",
        "",
    ]

    def md(title, header, rows):
        lines.extend(
            [
                "## " + title,
                "",
                "| " + " | ".join(header) + " |",
                "|:--|" + "--:|" * (len(header) - 1),
            ]
        )
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        lines.append("")

    def tex(label, caption, header, rows):
        latex.extend(
            [
                r"\begin{table*}[t]",
                r"\centering\small",
                r"\caption{" + caption + "}",
                r"\label{tab:e2-" + label + "}",
                r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
                r"\hline",
                " & ".join(header) + r" \\",
                r"\hline",
            ]
        )
        latex.extend(" & ".join(row) + r" \\" for row in rows)
        latex.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])

    for p in ("P2_shared", "P2", "P0", "P1"):
        tag = "P2s" if p == "P2_shared" else p
        a = pose[pose.protocol == p]
        rows = [
            [
                r.method,
                f"{r.t_mm:.2f}",
                f"{r.r_deg:.3f}",
                f"{r.local_mm:.2f}",
                f"{r.local_deg:.3f}",
                f"{r.shape:.4f}",
                f"{r.direction_deg:.2f}",
                f"{r.median_px:.3f}",
                f"{r.within5_fraction:.4f}",
            ]
            for r in a.itertuples()
        ]
        md(
            p + " 建图位姿",
            [
                "方法",
                "ATE",
                "旋转",
                "相对平移",
                "相对旋转",
                "形状",
                "方向",
                "重投影 px",
                "小于 5 px",
            ],
            rows,
        )
        if tag.startswith("P2"):
            tex(
                "pose-" + tag,
                "Mapping poses on Replica office 2 (seed 401), "
                + tag
                + ". P2s uses one common baseline alignment. RMSE translations in mm and rotations in degrees. Shape is radius normalized. Held matches use the training grid.",
                [
                    "Arm",
                    "ATE",
                    "Rot.",
                    "Local T",
                    "Local R",
                    "Shape",
                    "Dir.",
                    "Reproj. (px)",
                    r"$<5$ px",
                ],
                rows,
            )
        for w in (160, 640):
            sub = image[(image.protocol == p) & (image.width == w)]
            rows = [
                [
                    v.run,
                    f"{v.psnr:.4f}",
                    f"{v.ssim:.5f}",
                    f"{v.lpips:.5f}",
                    f"{v.train_psnr:.3f}",
                    f"{v.gap_db:.3f}",
                    f"{1000*v.ate_m:.2f}",
                    f"{v.rot_deg:.3f}",
                    f"{v.alpha_mean:.4f}",
                    f"{v.alpha_gt_half:.4f}",
                    str(v.blank),
                    str(v.low),
                ]
                for v in sub.itertuples()
            ]
            md(
                f"{p} · {w} × {w*3//4}",
                [
                    "组别",
                    "PSNR",
                    "SSIM",
                    "LPIPS",
                    "TRAIN",
                    "差距",
                    "ATE",
                    "旋转",
                    "alpha",
                    "覆盖",
                    "空白",
                    "低覆盖",
                ],
                rows,
            )
            if tag.startswith("P2"):
                tex(
                    f"nvs-{tag}-{w}",
                    f"Known-camera rendering on Replica office 2, {tag} at \\({w} \\times {w*3//4}\\). All methods use seed 401 and train for 3,000 steps at \\(160 \\times 120\\). F fixes the poses. J updates poses from step 601. Coverage measures the fraction of pixels above 0.5 opacity.",
                    [
                        "Run",
                        r"PSNR $\uparrow$",
                        r"SSIM $\uparrow$",
                        r"LPIPS $\downarrow$",
                        "Train",
                        "Gap",
                        "ATE (mm)",
                        r"Rot. ($^\circ$)",
                        r"$\alpha$",
                        "Coverage",
                    ],
                    [r[:10] for r in rows],
                )
    (R / "tables.tex").write_text("\n".join(latex).rstrip() + "\n")
    (R / "tables.md").write_text("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    documents()
