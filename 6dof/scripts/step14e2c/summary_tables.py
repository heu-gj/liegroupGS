"""Rebuild the Chinese result tables using only released files and Python's stdlib."""

import csv
import hashlib
import json
import math
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results" / "step14E2C"
LABELS = {
    "A0": "VGGT 原始位姿",
    "A1": "历史 C1-R3 直接迁移",
    "S5": "历史视觉几何优化",
    "A2": "几何特征",
    "A3": "普通 MLP",
    "A4": "DeepLie（E4，H4）",
    "B1": "连续恒等约束",
    "B2": "修正幅度惩罚",
    "B3": "保持轨迹半径",
    "B4": "连续恒等 + 半径",
    "B5": "B4 + 形状",
    "U1": "均匀恒等约束",
    "C1": "平移、旋转共用门",
    "C2": "平移、旋转分别门控",
    "C3": "双门 + 连续恒等",
    "C4": "C3 + 半径",
    "C5": "视觉特征双门",
    "G2M": "MLP + C2 双门",
    "V1": "MLP + C5 视觉双门",
    "D1": "仅旋转",
    "D1M": "MLP 仅旋转",
    "D2": "仅平移",
    "D3": "平移、旋转分头",
    "D4": "分头 + 双门",
    "E1": "跨度 1",
    "E2": "跨度 1、2、3 等权",
    "E3": "六跨度等权",
    "E5": "H5 短、长跨度 7∶3",
    "X1": "取消限幅",
    "X2": "自适应限幅",
    "X3": "无量纲相对轨迹",
    "X4": "微调预训练编码器",
    "F1": "完整配置 · 几何特征",
    "F2": "完整配置 · MLP（F4）",
    "F3": "完整配置 · DeepLie",
    "N2": "F2 换随机冻结编码器",
    "N3": "F3 换随机冻结编码器",
    "M0": "F3 仅高分辨率训练",
    "M1": "F3 高 + 低",
    "M2": "F3 高 + 局部",
    "M3": "F3 高 + 低 + 局部",
}
HEADER = """# Step14E-2C 全结果表

[14 折主结果](#oof) · [全量拟合](#full) · [三折初筛](#pilot) · [混合域](#mix) · [步数稳定性](#stability) · [数据与复现](#data)

Office 2 的 14 条 TRAIN 轨迹各有 15 帧。每行汇总 210 帧的平移和旋转 RMSE，数值越小越好。固定比较 1000 步，另列稳定性检查。A0、A1、S5 是静态参照。全程未使用 VAL。

- **折内对齐**（`fold_train`）为主评价。每折仅用当前输入域未修正的训练轨迹相机中心和对应真值拟合一个 Sim(3)，同一变换用于该折所有留出预测。合并各折逐帧误差后计算 RMSE。
- **共享对齐**（`P2_shared`）沿用全部 210 帧高分辨率 E5a 原始中心与 TRAIN 真值的固定映射，仅用于封存后的历史对照。各输入域共用同一映射。
- **重投影**列给出中位数与第 90 百分位，单位为像素。使用 522 个有序图像对中的 13,453 个独立留出匹配，在 160 × 120 网格做双向检查。跨折相机可能来自不同模型，指标描述拼接后的场景几何。
- **半径倍数**为各轨迹相对首帧的均方根半径修正后与修正前之比的中位数。小于 1 代表收缩。重投影和半径均在视觉坐标中计算，两套协议共用。

单域消融默认以 A4 为基础。六个跨度为 1、2、3、5、8、10 帧，H4 按训练折各跨度的平移、旋转运动量分别归一化。H5 另将短跨度总权重设为 70%，长跨度设为 30%。F 组共用视觉双门、连续恒等、修正幅度、半径和形状约束以及 H4。

**别名**为 E4 = A4、F4 = F2、M0 = F3。F4 关闭显式输运，等价于普通 MLP 对照 F2。各别名只对应一次训练。实验编号 D1 表示仅旋转消融，与历史 D1 预训练编码器分开理解。历史编码器已接触全部 TRAIN 标签，全局 VGGT 输入也共享图像上下文。留出结果用于同场景诊断，N2、N3 另检验去除预训练的影响。
"""
FOOTER = """## Data

- [全部指标](pose_summary.csv) · [逐轨迹](pose_trajectory.csv) · [逐帧](pose_frames.csv) · [子集](pose_subsets.csv) · [误差分箱](pose_bins.csv) · [六跨度 RPE](pose_rpe.csv)
- [半径](pose_radius.csv) · [几何](pose_geometry.csv) · [门控](pose_gates.csv) · [配对差值与区间](paired.md) · [稳定性](stability.csv)
- 训练记录分为 [Smoke](training_smoke.csv)、[Pilot D](training_pilotD.csv)、[Pilot E](training_pilotE.csv)、[OOF](training_oof.csv)、[FULL](training_full.csv) 和 [混合域](training_mix.csv)。
- [预登记](protocol.md) · [计划](plan.json) · [方法配置](registry.csv) · [划分](folds.json) · [预测封存](prediction_seal.json) · [评价核验](pose_audit.json) · [模型导出](exports.json) · [效率](efficiency.csv) · [结构](structure.csv)
- 在 `6dof` 目录执行 `python scripts/step14e2c/summary_tables.py` 可用 [生成脚本](../../scripts/step14e2c/summary_tables.py) 离线重建本表。脚本先核验原始指标文件 SHA-256、协议配对与各阶段配置覆盖。"""


def load_rows():
    audit = json.loads((R / "pose_audit.json").read_text(encoding="utf-8"))
    src = R / "pose_summary.csv"
    info = audit["files"][src.name]
    if hashlib.sha256(src.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("pose_summary.csv digest differs from pose_audit.json")
    data = {}
    with src.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["phase"], row["domain"], int(row["step"]), row["method"])
            protocol = row["protocol"]
            if row["frames"] != "210" or protocol in data.setdefault(key, {}):
                raise ValueError((key, protocol, row["frames"]))
            values = tuple(
                float(row[k]) for k in ("t_mm", "r_deg", "median_px", "p90_px", "ratio")
            )
            if not all(map(math.isfinite, values)):
                raise ValueError(key)
            data[key][protocol] = values
    if len(data) != audit["states"] or sum(map(len, data.values())) != info["rows"]:
        raise ValueError("Unexpected state or protocol count")
    for key, rows in data.items():
        expected = {"P2_shared"} if key[0] == "full" else {"P2_shared", "fold_train"}
        if rows.keys() != expected or len({v[2:] for v in rows.values()}) != 1:
            raise ValueError((key, rows))
    return data


def main():
    data = load_rows()
    out = [HEADER]
    used = set()

    def table(keys, *, stability=False, full=False):
        cols = ["编号", "方法"]
        if stability:
            cols.append("步数")
        if not full:
            cols.extend(["折外 mm", "折外 °"])
        cols.extend(["共享 mm", "共享 °", "重投影中位 px", "P90 px", "半径倍数"])
        out.extend(["|" + "|".join(cols) + "|", "|:--|:--|" + "--:|" * (len(cols) - 2)])
        for key in keys:
            phase, domain, step, method = key
            rows = data[key]
            used.add(key)
            fields = [method, LABELS[method]]
            if stability:
                fields.append(str(step))
            if not full:
                t, r = rows["fold_train"][:2]
                fields.extend([f"{t:.2f}", f"{r:.4f}"])
            t, r, med, p90, radius = rows["P2_shared"]
            fields.extend(
                [f"{t:.2f}", f"{r:.4f}", f"{med:.4f}", f"{p90:.4f}", f"{radius:.4f}"]
            )
            out.append("|" + "|".join(fields) + "|")
        out.append("")

    def section(name, description):
        out.extend(["## " + name, "", description, ""])

    static = {"A0", "A1", "S5"}
    with (R / "registry.csv").open(encoding="utf-8", newline="") as f:
        models = {r["method"] for r in csv.DictReader(f)}
    if (static | models | {"M0"}) != LABELS.keys():
        raise ValueError("Method label coverage differs from registry")
    mixed = {"M1", "M2", "M3"}
    high = static | (models - mixed)
    for phase, methods, title, desc in [
        (
            "oof",
            high - {"X4"},
            "OOF",
            "主实验每折用 13 条轨迹训练，留出 1 条。高分辨率全局输入，共 33 个学习配置与 3 个参照。X4 只在 Pilot 和 FULL 评估。",
        ),
        (
            "full",
            static | models,
            "FULL",
            "37 个配置分别用全部 14 条轨迹重新训练，再用高分辨率输入在原训练集回评。只报告共享对齐。此处衡量拟合能力，泛化分析请看 OOF。",
        ),
        (
            "pilot",
            high,
            "Pilot",
            "高分辨率输入，按完整轨迹分三折，分别留出 5、5、4 条。34 个学习配置和 3 个参照均展示。",
        ),
    ]:
        section(title, desc)
        table(
            ((phase, "high", 1000, m) for m in LABELS if m in methods),
            full=phase == "full",
        )

    section(
        "Mix",
        "14 折逐轨迹留一，同一轨迹在所有输入域的折号相同。方法列标注训练域，各小节标注评价域。A0 为该域原始输入。M0 用同一组高分辨率模型跨域推理，高分辨率结果复用 OOF 的 F3。",
    )
    for domain, title in [
        ("high", "高分辨率全局输入（E5a）"),
        ("low", "低分辨率全局输入（E2）"),
        ("local", "每轨 15 帧局部输入，以高分辨率预测首帧为锚点"),
    ]:
        out.extend(["### " + title, ""])
        table(("mix", domain, 1000, m) for m in ("A0", "M0", "M1", "M2", "M3"))

    section(
        "Stability",
        "高分辨率输入，14 折留一。1000 步直接引用 OOF 主结果。其余步数用于诊断训练变化，未用于选择报告终点。",
    )
    table(
        (
            ("oof" if step == 1000 else "stability", "high", step, m)
            for step in (100, 300, 600, 1000, 3000)
            for m in ("F2", "F3")
        ),
        stability=True,
    )
    if used != data.keys():
        raise ValueError(("Unreported states", data.keys() - used))
    (R / "tables.md").write_text("\n".join(out + [FOOTER, ""]), encoding="utf-8")
    print(
        f"tables.md covers {len(used)} evaluated states, including two repeated OOF endpoints in Stability"
    )


if __name__ == "__main__":
    main()
