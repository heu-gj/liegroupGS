"""Post-hoc, position-only diagnostics for Step14E-2D-1. Python 3.9+, no training."""
import csv
import math
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "results/step14E2D1/pose_frames.csv"


def load_rows(stream):
    blocks = {name: {} for name in ("A", "B", "Dev", "C")}
    for row in csv.DictReader(stream):
        if row["method"] != "R0" or int(row["step"]) != 0:
            continue
        group = blocks[row["dataset"]].setdefault(row["trajectory"], [])
        assert int(row["within"]) == len(group)
        p = tuple(float(row[k]) for k in "xyz")
        g = tuple(float(row["gt_" + k]) for k in "xyz")
        assert abs(1000 * math.dist(p, g) - float(row["t_mm"])) < 1e-4
        group.append((p, g))
    assert [len(group) for group in blocks.values()] == [14, 14, 4, 14]
    assert all(len(seq) == 15 for group in blocks.values() for seq in group.values())
    return blocks


def smooth(points):
    # Read all neighbors from the original track. The two ends stay unchanged.
    out = points.copy()
    for i in range(1, len(points) - 1):
        out[i] = tuple((a + 2 * b + c) / 4 for a, b, c in
                       zip(points[i - 1], points[i], points[i + 1]))
    return out


def report(name, tracks):
    sums = [0.0, 0.0]
    wins = frames = 0
    for seq in tracks.values():
        points = [p for p, _ in seq]
        truth = [g for _, g in seq]
        errs = [sum(math.dist(p, g) ** 2 for p, g in zip(proposal, truth))
                for proposal in (points, smooth(points))]
        wins += errs[1] < errs[0]
        frames += len(points)
        sums = [a + b for a, b in zip(sums, errs)]
    a, b = (1000 * math.sqrt(s / frames) for s in sums)
    print(f"{name}: {a:.4f} -> {b:.4f} mm; improved {wins}/{len(tracks)}")
    return sums


def windows(tracks):
    # Ten pair distances in a five-frame window, normalized to unit L2 norm.
    for seq in tracks.values():
        for i in range(2, len(seq) - 2):
            x = [p for p, _ in seq[i - 2:i + 3]]
            d = [math.dist(p, q) for j, p in enumerate(x) for q in x[j + 1:]]
            size = math.hypot(*d)
            assert size > 1e-12
            yield tuple(v / size for v in d), x, seq[i][1]


def tangent_sign(window):
    # Diagnostic label only. No label contributes to matching.
    _, x, g = window
    s = sum((x[3][k] - x[1][k]) * (g[k] - x[2][k]) for k in range(3))
    return (s > 0) - (s < 0)


def run(stream):
    blocks = load_rows(stream)
    scores = {name: report(name, tracks) for name, tracks in blocks.items()}
    rest = report("C excluding C06", {k: v for k, v in blocks["C"].items() if k != "C06"})
    a, b = scores["C"]
    print(f"C06 fraction of the drop in summed squared error: {1-(rest[0]-rest[1])/(a-b):.2%}")
    refs = list(windows(blocks["A"])) + list(windows(blocks["B"]))
    for name in ("Dev", "C"):
        hits = n = ignored = 0
        for query in windows(blocks[name]):
            nearest = min(refs, key=lambda r: math.dist(r[0], query[0]))
            left, right = tangent_sign(nearest), tangent_sign(query)
            if not left or not right:
                ignored += 1
                continue
            hits += left == right
            n += 1
        print(f"{name} forward/backward agreement: {hits}/{n}; undefined {ignored}")


if __name__ == "__main__":
    with SOURCE.open(encoding="utf-8", newline="") as f:
        run(f)
