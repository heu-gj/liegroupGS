"""Matched whole-trajectory diagnostics on sealed Step14E-2C score tables only.

The unit of resampling is a 15-camera path. Both methods always receive
the same resample; their frame errors and lag-pair errors are pooled *before*
the RMS operation. No model, alignment or label generation is run here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED, N_BOOT, N_TRACK, N_FRAME = 401, 10000, 14, 15
KEY = ["phase", "domain", "step", "protocol"]
ARM = [*KEY, "method"]
ABS = ["t_mm", "r_deg"]
EPS = np.array([1.0e-4, 1.0e-6])  # Same numerical tie tolerance as Step14E-2
LAGS = (1, 2, 3, 5, 8, 10)
RPE = [f"rpe{k}_{v}" for k in LAGS for v in "tr"]
SIDE = (
    "local_mm",
    "local_deg",
    "shape",
    "direction_deg",
    "incoming_reverse_steps",
    "ratio",
    "median_px",
    "p90_px",
    "within5_fraction",
    "positive_fraction",
    "median_abs_log_z",
    "camera_coverage_fraction",
    "scene_scale_drift",
    "change_mm",
    "change_deg",
)
# Each contrast has one direction. E4 = A4, F4 = F2, M0 = high-only F3.
# A1 is descriptive only (historical head previously exposed to this TRAIN set).
CONTRASTS = {
    "adapt": "A4:A1 A4:A0 A3:A0 A2:A0",
    "architecture": "A4:A3 A4:A2 A3:A2 F3:F2 F3:F1 F2:F1",
    "protection": "B1:A4 U1:A4 B1:U1 B2:A4 B3:A4 B4:B1 B4:B3 B5:B4 B5:A4",
    "gate": "C1:A4 C2:A4 C2:C1 C3:C2 C3:B1 C4:C3 C4:B4 C5:C2 C5:A4 C2:G2M C5:V1 G2M:A3 V1:G2M",
    "decouple": "D1:A0 D1:D1M D1:A4 D1M:A3 D2:A0 D2:A4 D3:A4 D4:C2 D4:D3",
    "span": "E2:E1 E3:E1 A4:E1 E5:E1 A4:E3 E5:A4",
    "control": "X1:A4 X2:A4 X3:A4 X4:A4 N3:N2 N3:F3 N2:F2 N3:A0 N2:A0",
    "complete": "F3:A0 F3:A1 F3:A4 F3:S5 F3:C5 F3:B5 F2:A0 F2:A3 F1:A0 S5:A0",
}
MIX = {"mixture": "M1:M0 M2:M0 M3:M0 M0:A0 M3:A0"}
STABILITY = {"step": "F3:F2"}
FULL = {**CONTRASTS, "mixture": "M1:F3 M2:F3 M3:F3"}
PROTOCOLS = ("fold_train", "P2_shared")


def comparisons(phase, names):
    design = {"mix": MIX, "stability": STABILITY, "full": FULL}.get(phase, CONTRASTS)
    seen = set()
    for family, pairs in design.items():
        for item in pairs.split():
            a, b = item.split(":")
            if a in names and b in names:
                assert (a, b) not in seen and (b, a) not in seen and a != b
                seen.add((a, b))
                yield family, a, b
    assert seen, (phase, names)


def rms(a, axis=0):
    return np.sqrt(np.mean(np.square(a), axis=axis))


def draws():
    # Store multiplicities instead of copying every frame 10,000 times.
    rng = np.random.default_rng(SEED)
    idx = rng.integers(N_TRACK, size=(N_BOOT, N_TRACK))
    c = np.zeros((N_BOOT, N_TRACK))
    np.add.at(c, (np.arange(N_BOOT)[:, None], idx), 1)
    assert (c.sum(axis=1) == N_TRACK).all()
    return c / N_TRACK


def pct(a, b):
    return np.divide(
        (b - a) * 100, b, out=np.full(np.shape(a), np.nan), where=b > 1e-12
    )


def differences(a, b):
    """Two-column [position in mm, orientation in deg] arrays or row vectors."""
    result = {}
    gain = pct(a, b)
    for i, (key, axis) in enumerate(zip(ABS, "tr")):
        result.update(
            {
                "candidate_" + key: a.T[i],
                "reference_" + key: b.T[i],
                "delta_" + key: a.T[i] - b.T[i],
                "gain_" + key: b.T[i] - a.T[i],
                "improve_" + axis + "_pct": gain.T[i],
            }
        )
    return result


def counts(a, b, tag=""):
    good = a - b < -EPS
    bad = a - b > EPS
    out = {
        tag + "both_wins": int(good.all(1).sum()),
        tag + "both_losses": int(bad.all(1).sum()),
    }
    for i, x in enumerate("tr"):
        wins, losses = int(good[:, i].sum()), int(bad[:, i].sum())
        out.update(
            {
                tag + x + "_wins": wins,
                tag + x + "_losses": losses,
                tag + x + "_ties": len(a) - wins - losses,
            }
        )
    return out


def empirical(a, b, track_names):
    out = counts(a, b)
    for j, x in enumerate("tr"):
        ix = np.argmax(b[:, j])
        worst = np.argmax(a[:, j])
        out.update(
            {
                x + "_median_track_delta": np.median(a[:, j]) - np.median(b[:, j]),
                x + "_median_paired_track_gain": np.median(b[:, j] - a[:, j]),
                x + "_worst_candidate": track_names[worst],
                x + "_worst_reference": track_names[ix],
                x + "_max_candidate": a[worst, j],
                x + "_max_reference": b[ix, j],
                x + "_worst_delta": a[worst, j] - b[ix, j],
                x + "_delta_on_reference_worst": a[ix, j] - b[ix, j],
            }
        )
    return out


def band(delta_ci, rel_ci):
    return {
        f"{u}_{v}ci_{side}": arr[i, j]
        for v, arr in (("", delta_ci), ("improve_pct_", rel_ci))
        for i, side in enumerate(("low", "high"))
        for j, u in enumerate("tr")
    }


class Arm:
    """Return sufficient statistics for pooled RMS with equal-length trajectories."""

    def __init__(self, summary, trajectory, frame, weights):
        assert len(trajectory) == N_TRACK and trajectory.trajectory.is_unique
        assert len(frame) == N_TRACK * N_FRAME and frame.frame.is_unique
        self.ids = frame[["trajectory", "within", "frame"]].to_numpy()
        self.tracks = trajectory.trajectory.to_numpy()
        if "fold" in frame:
            np.testing.assert_array_equal(
                frame.fold, np.repeat(trajectory.fold.to_numpy(), N_FRAME)
            )
            self.ids = frame[["trajectory", "within", "frame", "fold"]].to_numpy()
        np.testing.assert_array_equal(self.ids[:, 0], np.repeat(self.tracks, N_FRAME))
        np.testing.assert_array_equal(
            self.ids[:, 1], np.tile(np.arange(N_FRAME), N_TRACK)
        )
        self.errors = frame[ABS].to_numpy(float)
        self.metrics = trajectory[ABS + RPE].to_numpy(float).reshape(N_TRACK, -1, 2)
        self.metrics[:, 1:, 0] *= 1e3
        self.global_rms = rms(self.metrics)
        report = summary[ABS + RPE].to_numpy(float).reshape(-1, 2)
        report[1:, 0] *= 1e3
        np.testing.assert_allclose(report, self.global_rms, rtol=1e-7, atol=1e-6)
        np.testing.assert_allclose(
            self.metrics[:, 0],
            rms(self.errors.reshape(N_TRACK, N_FRAME, 2), 1),
            rtol=1e-7,
            atol=1e-6,
        )
        assert np.isfinite(self.metrics).all() and np.isfinite(self.errors).all()
        for k in LAGS:
            assert (trajectory[f"rpe{k}_pairs"] == N_FRAME - k).all()
            assert summary[f"rpe{k}_pairs"] == N_TRACK * (N_FRAME - k)
        # Equal n for every path within a lag: mean of path MSEs = pooled MSE.
        squares = self.metrics.reshape(N_TRACK, -1) ** 2
        self.bootstrap = np.sqrt(weights @ squares).reshape(N_BOOT, -1, 2)
        keep = (1 - np.eye(N_TRACK)) / (N_TRACK - 1)
        self.delete = np.sqrt(keep @ squares).reshape(N_TRACK, -1, 2)
        self.row = summary
        self.paths = trajectory


def compare(labels, a, b, output):
    np.testing.assert_array_equal(a.ids, b.ids)
    err, ref = a.errors, b.errors
    tracks = a.tracks
    fdelta = err - ref
    frame = pd.DataFrame(
        dict(
            **labels,
            trajectory=a.ids[:, 0],
            within=a.ids[:, 1],
            frame=a.ids[:, 2],
            **differences(err, ref),
        )
    )
    for i, x in enumerate("tr"):
        frame[x + "_win"] = fdelta[:, i] < -EPS[i]
        frame[x + "_loss"] = fdelta[:, i] > EPS[i]
    output["frames"].append(frame)
    dt, dr = a.metrics[:, 0], b.metrics[:, 0]
    tr = pd.DataFrame(dict(**labels, trajectory=tracks, **differences(dt, dr)))
    for i, x in enumerate("tr"):
        values = fdelta[:, i].reshape(N_TRACK, N_FRAME)
        tr["frames_" + x + "_wins"] = (values < -EPS[i]).sum(1)
        tr["frames_" + x + "_losses"] = (values > EPS[i]).sum(1)
    for field in SIDE:
        if field in a.paths:
            tr["delta_" + field] = a.paths[field].to_numpy() - b.paths[field].to_numpy()
    for i, k in enumerate(LAGS, 1):
        for j, v in enumerate(ABS):
            tr[f"delta_rpe{k}_{v}"] = a.metrics[:, i, j] - b.metrics[:, i, j]
    output["trajectory"].append(tr)

    lower_upper = [0.025, 0.975]
    delta_ci = np.quantile(a.bootstrap - b.bootstrap, lower_upper, axis=0)
    rel_ci = np.quantile(pct(a.bootstrap, b.bootstrap), lower_upper, axis=0)
    row = dict(
        **labels,
        **differences(a.global_rms[0], b.global_rms[0]),
        **empirical(dt, dr, tracks),
        **counts(err, ref, "frames_"),
        **band(delta_ci[:, 0], rel_ci[:, 0]),
    )
    for field in SIDE:
        if field in a.row:
            row["delta_" + field] = a.row[field] - b.row[field]
    for i, x in enumerate("tr"):
        d = a.delete[:, 0, i] - b.delete[:, 0, i]
        row[x + "_median_frame_delta"] = np.median(err[:, i]) - np.median(ref[:, i])
        row[x + "_median_paired_frame_gain"] = -np.median(fdelta[:, i])
        row[x + "_delete_min"] = d.min()
        row[x + "_delete_max"] = d.max()
        row[x + "_delete_wins"] = int((d < -EPS[i]).sum())
        row[x + "_delete_losses"] = int((d > EPS[i]).sum())
        row[x + "_without_traj015"] = d[list(tracks).index("traj_015")]
    output["summary"].append(row)

    sens = pd.DataFrame(
        dict(
            **labels,
            omitted=tracks,
            retained_paths=N_TRACK - 1,
            **differences(a.delete[:, 0], b.delete[:, 0]),
        )
    )
    for i, k in enumerate(LAGS, 1):
        output["rpe"].append(
            dict(
                **labels,
                k=k,
                pairs=N_TRACK * (N_FRAME - k),
                **differences(a.global_rms[i], b.global_rms[i]),
                **empirical(a.metrics[:, i], b.metrics[:, i], tracks),
                **band(delta_ci[:, i], rel_ci[:, i]),
            )
        )
        for j, v in enumerate(ABS):
            sens[f"delta_rpe{k}_{v}"] = a.delete[:, i, j] - b.delete[:, i, j]
    output["sensitivity"].append(sens)
    last8 = np.isin(a.ids[:, 2], np.arange(232, 240))
    traj = a.ids[:, 0] == "traj_015"
    assert last8.sum() == 8 and (traj & last8).sum() == 8
    for tag, mask in {
        "last8": last8,
        "first7": traj & ~last8,
        "other202": ~last8,
        "traj_015": traj,
        "without_traj015": ~traj,
    }.items():
        before, after = ref[mask], err[mask]
        output["subsets"].append(
            dict(
                **labels,
                subset=tag,
                n=len(after),
                **differences(rms(after), rms(before)),
                **counts(after, before, "frames_"),
            )
        )
    np.testing.assert_allclose(
        [row["t_without_traj015"], row["r_without_traj015"]],
        rms(err[~traj]) - rms(ref[~traj]),
        atol=1e-9,
    )


def prepare(summary, trajectories, frames):
    for x in (summary, trajectories, frames):
        # Static references are compared against the locked endpoints.
        x.loc[x.method.isin(["A0", "A1", "S5"]) & (x.phase != "stability"), "step"] = (
            1000
        )
    assert not summary.duplicated(ARM).any()
    assert not trajectories.duplicated(ARM + ["trajectory"]).any()
    assert not frames.duplicated(ARM + ["frame"]).any()
    sort = ARM + ["trajectory"]
    t = trajectories.sort_values(sort).groupby(ARM, sort=False)
    f = frames.sort_values(sort + ["within"]).groupby(ARM, sort=False)
    assert len(t) == len(f) == len(summary)
    assert set(t.groups) == set(f.groups) == set(map(tuple, summary[ARM].to_numpy()))
    weights = draws()
    output = {
        k: []
        for k in ("summary", "frames", "trajectory", "subsets", "sensitivity", "rpe")
    }
    for tags, group in summary.groupby(KEY, sort=False):
        meta = dict(zip(KEY, tags))
        arms = {}
        for key, row in group.set_index("method").iterrows():
            args = (*tags, key)
            arms[key] = Arm(row, t.get_group(args), f.get_group(args), weights)
        for family, a, b in comparisons(meta["phase"], arms):
            labels = dict(**meta, candidate=a, reference=b, family=family)
            compare(labels, arms[a], arms[b], output)
    tables = {
        k: (
            pd.concat(v, ignore_index=True)
            if isinstance(v[0], pd.DataFrame)
            else pd.DataFrame.from_records(v)
        )
        for k, v in output.items()
    }
    pairs = KEY + ["candidate", "reference"]
    for k, keys, n in [
        ("summary", [], 1),
        ("frames", ["frame"], 210),
        ("trajectory", ["trajectory"], 14),
        ("sensitivity", ["omitted"], 14),
        ("subsets", ["subset"], 5),
        ("rpe", ["k"], 6),
    ]:
        df = tables[k]
        assert (
            len(df) == len(tables["summary"]) * n
            and not df.duplicated(pairs + keys).any()
        )
        assert np.isfinite(df[["delta_t_mm", "delta_r_deg"]]).all().all()
    return tables


def audit_methods(summary):
    assert set(summary.phase) == {"pilot", "oof", "full", "mix", "stability"}
    for phase, domain, step, protocol in summary[KEY].drop_duplicates().to_numpy():
        assert protocol in PROTOCOLS
        if phase == "mix":
            assert domain in ("high", "low", "local")
        else:
            assert domain == "high"
        subset = summary.loc[
            (summary.phase == phase)
            & (summary.domain == domain)
            & (summary.step == step)
            & (summary.protocol == protocol)
        ]
        if phase == "stability":
            assert step in (100, 300, 600, 3000)
            target = STABILITY
            skip = set()
        else:
            assert step == 1000
            target = {"mix": MIX, "full": FULL}.get(phase, CONTRASTS)
            skip = {"X4"} if phase == "oof" else set()
        required = {
            arm
            for group in target.values()
            for pair in group.split()
            for arm in pair.split(":")
        }
        assert required.issubset(set(subset.method) | skip), (
            phase,
            required - set(subset.method) - skip,
        )
    for phase, g in summary.groupby("phase"):
        if phase != "full":
            assert set(g.protocol) == set(PROTOCOLS)
        if phase == "mix":
            assert set(g.domain) == {"high", "low", "local"}
        if phase == "stability":
            assert set(g.step) == {100, 300, 600, 3000}


def consistency(tables):
    """Check signs under both reporting gauges without counting gauges as trials."""
    x = tables["summary"]
    paired = x[x.phase != "full"]
    keys = ["phase", "domain", "step", "candidate", "reference"]
    out = paired[paired.protocol == "fold_train"][keys].copy()
    out = out.set_index(keys, verify_integrity=True)
    for axis, key in enumerate(ABS):
        values = paired.pivot(
            index=keys, columns="protocol", values="delta_" + key
        ).reindex(out.index)
        assert values.notna().all().all() and set(values) == set(PROTOCOLS)
        for mode in PROTOCOLS:
            out[f"{mode}_delta_{key}"] = values[mode]
        signs = np.sign(values.where(values.abs() > EPS[axis], 0))
        out["consistent_" + key] = signs[PROTOCOLS[0]] == signs[PROTOCOLS[1]]
    return out.reset_index()


def report(tables):
    from .common import R

    a = tables["summary"]
    lines = [
        "# Step14E-2C 配对统计",
        "",
        "每对方法都采用同一阶段、输入域、步数和评价协议。Δ 表示候选误差减参考误差，负值表示改善。改善百分比为参考误差减候选误差再除以参考误差。位移单位为 mm，旋转单位为度。参考误差接近零时相对改善留空。",
        "",
        "14 条轨迹每条 15 帧。每次有放回抽取 14 条完整轨迹，两边使用相同样本，分别汇总平方误差后开方，最后做差。报告 10,000 次重采样的 2.5% 与 97.5% 分位数，随机种子 401。六跨度 RPE 在轨迹内部构建配对，按相同方式重采样。差值落在 ±0.0001 mm 或 ±0.000001° 内按平局计。胜负个数以轨迹为单位。",
        "",
        "这些区间描述给定预测与固定对齐下的轨迹组成敏感性。删除轨迹时不重复优化模型和重新拟合对齐。轨迹共享 VGGT 联合视觉上下文，模型训练折也有重叠。历史 D1 和 A1 曾接触同场景 TRAIN。区间没有覆盖随机种子、训练重跑、场景变化和模型选择，不构成独立显著性检验。跨轨迹视觉关联可能重复进入不同轨迹的统计，仅报告其描述性差值。",
        "",
        "E4 与 A4、F4 与 F2 各使用同一个实现。M0 为高分辨率单域模型在三个输入域上的测试，不能当作三次独立训练。轨迹留一验证为 oof，分组初筛为 pilot，全量拟合为 full。稳定性和混合训练单列。主评价 fold_train 只用训练折对齐。P2_shared 使用固定共同参考与历史比较。A0、A1、S5 属于静态参照，步数标记指对应训练组的比较终点。",
        "",
        "[配对总表](paired_summary.csv) · [逐轨迹](paired_trajectory.csv) · [删一轨](paired_sensitivity.csv) · [六跨度 RPE](paired_rpe.csv) · [异常与其余帧](paired_subsets.csv) · [协议一致性](paired_protocols.csv) · [核验清单](paired_audit.json)",
        "",
        "总表中 median_frame_delta 和 median_track_delta 是两边中位数之差，median_paired_frame_gain 和 median_paired_track_gain 是同帧或同轨收益的中位数。worst_delta 为最差轨迹 RMSE 的变化，delta_on_reference_worst 固定比较参考方法最差的同一条轨迹。without_traj015 同时去掉该轨迹全部 15 帧，other202 仅去掉末 8 帧。",
    ]
    names = {
        "oof": "14 折轨迹留一",
        "mix": "混合训练与分布迁移",
        "pilot": "分组初筛",
        "full": "全量训练拟合",
        "stability": "步数稳定性",
    }

    def pair(row):
        return f"{row.candidate} − {row.reference}"

    def fmt(row, k, n):
        win, loss = getattr(row, k + "_wins"), getattr(row, k + "_losses")
        lo, hi = getattr(row, k + "_ci_low"), getattr(row, k + "_ci_high")
        delta = row.delta_t_mm if k == "t" else row.delta_r_deg
        gain = getattr(row, "improve_" + k + "_pct")
        return [
            f"{delta:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]",
            f"{gain:+.2f}%",
            f"{win}/{loss}",
        ]

    for phase, title in names.items():
        sub = a[a.phase == phase]
        lines += ["", f"## {title}", "", f"[逐帧配对](paired_frames_{phase}.csv)", ""]
        for (domain, protocol), g in sub.sort_values(
            "protocol",
            key=lambda x: x.map({"fold_train": 0, "P2_shared": 1}),
            kind="stable",
        ).groupby(["domain", "protocol"], sort=False):
            lines += [
                f"### {domain} · {protocol}",
                "",
                "|候选 − 参考|步数|Δ平移 [95%区间]|改善|胜/负|Δ旋转 [95%区间]|改善|胜/负|剔除 traj_015 后的 Δ平移 / Δ旋转|",
                "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
            ]
            for u in g.sort_values("step", kind="stable").itertuples():
                values = [
                    pair(u),
                    str(int(u.step)),
                    *fmt(u, "t", 3),
                    *fmt(u, "r", 4),
                    f"{u.t_without_traj015:+.3f} / {u.r_without_traj015:+.4f}",
                ]
                lines.append("|" + "|".join(values) + "|")
            lines.append("")
    lines += [
        "## 显式作用与同维 MLP 的六跨度对照",
        "",
        "以下使用高分辨率域的 14 折结果。每个跨度样本数为 14 × (15 − k)，均在同一条轨迹上获得。",
        "",
    ]
    q = tables["rpe"]
    for mode in PROTOCOLS:
        rows = q[
            (q.phase == "oof")
            & (q.protocol == mode)
            & (q.candidate + "-" + q.reference).isin(
                ["A4-A3", "C2-G2M", "C5-V1", "D1-D1M", "F3-F2", "N3-N2"]
            )
        ]
        lines += [
            f"### {mode}",
            "",
            "|候选 − 参考|跨度|Δ平移 [95%区间]|改善|胜/负|Δ旋转 [95%区间]|改善|胜/负|",
            "|:--|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for u in rows.itertuples():
            lines.append(
                "|"
                + "|".join([pair(u), str(u.k), *fmt(u, "t", 3), *fmt(u, "r", 4)])
                + "|"
            )
        lines.append("")
    (R / "paired.md").write_text("\n".join(lines).rstrip() + "\n")


def main():
    from .common import R, sha, write, digest, read

    paths = [R / f"pose_{name}.csv" for name in ("summary", "trajectory", "frames")]
    source = {p.name: sha(p) for p in paths}
    score_audit = read(R / "pose_audit.json")
    assert (
        score_audit["prediction_bank_sha256"]
        == read(R / "prediction_seal.json")["sha256"]
    )
    assert all(score_audit["files"][name]["sha256"] == h for name, h in source.items())
    data = [pd.read_csv(p) for p in paths]
    tables = prepare(*data)
    audit_methods(data[0])
    tables["protocols"] = consistency(tables)
    assert source == {p.name: sha(p) for p in paths}
    counts = {}
    for name, df in tables.items():
        chunks = df.groupby("phase", sort=False) if name == "frames" else [("", df)]
        for phase, g in chunks:
            path = R / ("paired_" + name + ("_" + phase if phase else "") + ".csv")
            counts[path.name] = len(g)
            g.to_csv(path, index=False, float_format="%.12g")
    report(tables)
    write(
        R / "paired_audit.json",
        dict(
            source=source,
            predictions=score_audit["prediction_bank_sha256"],
            script_sha256=sha(Path(__file__)),
            cluster="Complete 15-frame trajectory, matched across arms",
            seed=SEED,
            draws=N_BOOT,
            weights_sha256=digest(draws()),
            percentiles=[2.5, 97.5],
            uncertainty="Paired empirical cluster bootstrap conditional on fitted predictions and alignments. Shared context and training folds. No model refit or cross-scene inference.",
            errors="Pooled position RMSE in mm and orientation RMSE in degrees. RPE nodes belong to one path. Delta = candidate minus reference. Gain = reference minus candidate. Percent gain undefined if denominator <= 1e-12.",
            tie_tolerance=EPS.tolist(),
            counts=counts,
            phases=tables["summary"].phase.value_counts().to_dict(),
            outputs={n: sha(R / n) for n in [*counts, "paired.md"]},
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()
