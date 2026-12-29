"""Audit historical Step14E2 S3 (rebuilt cloud) versus S4 (original cloud).

Run from 6dof with python scripts/step14e2d2/history.py. Both methods start
with the same corrected poses. Joint training can change those poses.
Deltas are S3 minus S4. Wins require strict improvement, including lower LPIPS.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import fmean


RESULTS = Path(__file__).resolve().parents[2] / "results"
# heu-gj/liegroupGS at 3495d7ffd2c538b3f5c7d2d055542952e2c35c9f
SHA256 = "7bc3e656bfe8d9cacdbe1de142b428c291fa0cee329e66a6838060aa6acdfdf7"
TRACKS = {"traj_006": 90, "traj_008": 120, "traj_013": 195}
PROTOCOLS = ("P2_shared", "P2")
METRICS = {"psnr": 1, "ssim": 1, "lpips": -1}


def read_views(source):
    data = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected Step14E2 per_view.csv checksum: {source}")
    views = {}
    for row in csv.DictReader(data.decode("utf-8").splitlines()):
        run, protocol = row["run"], row["protocol"]
        if run not in ("S3-F", "S4-F", "S3-J", "S4-J") or protocol not in PROTOCOLS:
            continue
        if (row["step"], row["resolution"], row["split"]) != ("3000", "160x120", "val"):
            continue
        key = (run, protocol, row["trajectory"], int(row["frame"]))
        values = {metric: float(row[metric]) for metric in METRICS}
        if key in views or row["status"] != "ok" or not all(map(math.isfinite, values.values())):
            raise ValueError(f"Duplicate or invalid render: {key}")
        views[key] = values
    if len(views) != 4 * len(PROTOCOLS) * 45:
        raise ValueError(f"Expected 360 unique renders, found {len(views)}")
    return views


def paired_rows(views):
    frames = [(track, start + i) for track, start in TRACKS.items() for i in range(15)]
    for mode, suffix in (("Fixed", "F"), ("Joint", "J")):
        for protocol in PROTOCOLS:
            for track in ("all", *TRACKS):
                ids = [key for key in frames if track == "all" or key[0] == track]
                s3 = [views[(f"S3-{suffix}", protocol, *key)] for key in ids]
                s4 = [views[(f"S4-{suffix}", protocol, *key)] for key in ids]
                row = dict(mode=mode, protocol=protocol, resolution="160x120", step=3000,
                           trajectory=track, pairs=len(ids))
                for metric, sign in METRICS.items():
                    delta = [a[metric] - b[metric] for a, b in zip(s3, s4)]
                    row[f"s3_{metric}"] = f"{fmean(x[metric] for x in s3):.8f}"
                    row[f"s4_{metric}"] = f"{fmean(x[metric] for x in s4):.8f}"
                    row[f"delta_{metric}"] = f"{fmean(delta):.8f}"
                    row[f"s3_wins_{metric}"] = sum(sign * d > 0 for d in delta)
                    row[f"ties_{metric}"] = delta.count(0.0)
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "step14E2/per_view.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "step14E2D2/history.csv")
    args = parser.parse_args()
    rows = list(paired_rows(read_views(args.input)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
