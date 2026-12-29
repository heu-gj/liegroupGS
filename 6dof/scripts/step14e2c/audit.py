"""Recheck historical TRAIN sources, weights and the common reference, without reading validation images or poses."""

import sys, subprocess, platform
from importlib.metadata import version
from .common import *


def audit():
    def git(*a):
        return subprocess.check_output(["git", *a], text=True).strip()

    assert git("merge-base", "HEAD", BASE) == BASE
    assert git("-C", str(E.parents[2]), "rev-parse", "HEAD") == BASE
    assert (
        git(
            "ls-remote", "origin", "refs/heads/exp/step14e2-global-vggt-deeplie"
        ).split()[0]
        == BASE
    )
    hashes = {}

    def check(p, h=None):
        p = Path(p)
        if str(p) not in hashes:
            hashes[str(p)] = sha(p)
        assert h is None or hashes[str(p)] == h, p

    def verify(d):
        check(d["path"], d["sha256"])

    for row in csv.DictReader((ER / "history.csv").open()):
        check(ROOT / row["source"], row["sha"])
    for folder in [ROOT / "scripts/step14e2", ROOT / "scripts/step12a", ER]:
        for p in folder.glob("*"):
            if p.suffix in (".py", ".md", ".json", ".csv"):
                check(p)
    for p in (ROOT / "results").glob("step14C*/loss_configuration.json"):
        check(p)
    for p in (ROOT / "results").glob("step12A*/protocol_lock.json"):
        check(p)
    archive = read(ER / "frozen_manifest.json")
    for r in archive["runs"].values():
        for m in r["steps"].values():
            verify(m)
    for m in archive["inputs"]:
        verify(m)
    verify(read(ER / "pose_seal.json")["poses"])
    inputs = read(ER / "inputs.json")
    verify(inputs["VGGT"])
    verify(read(ER / "weights.json")["d1"])
    for rec in read(CU / "inference_manifest.json")["models"].values():
        check(rec["checkpoint"], rec["sha256"])
        check(
            read(CU / "checkpoint_manifest.json")["pilot"][rec["method"]]["path"],
            rec["source_sha256"],
        )
    for files in [inputs["files"], read(HR / "vggt_low.json")["files"]]:
        for key, h in files.items():
            check(H / key, h)
    for tag in ["Oracle", "E2"]:
        check(H / (tag + ".npz"), read(HR / (tag + "_init.json"))["scene_sha"])
    manifest = read(DR / "input_manifest.json")
    check(D / "vision.npz", manifest["sha256"])
    for m in manifest["train"].values():
        check(m["cache"], m["sha256"])
    ids = train_ids()
    assert len(set(ids)) == 210 and inputs["split_sha"] == LOCK
    for src in ["high", "low"]:
        m = read(HR / ("vggt_" + src + ".json"))
        np.testing.assert_array_equal([f["id"] for f in m["inputs"]], ids)
        assert m["scene_forwards"] == 1 and m["status"] == "complete"
    with np.load(H / "E5a.npz") as z:
        assert digest(z["c2w"][:, :3, 3]) == inputs["shared_centres_sha256"]
        np.testing.assert_array_equal(ids, z["ids"])
    data = list(csv.DictReader((ER / "pose_summary.csv").open()))
    a, b = [
        [v for v in data if v["method"] == key and v["protocol"] == "P2_shared"][0]
        for key in ["R0", "C1-R3"]
    ]
    np.testing.assert_allclose(
        [float(a["t_mm"]), float(b["t_mm"])], [171.46345, 1016.97656], atol=1.0e-4
    )
    write(
        R / "history.json",
        dict(
            base=BASE,
            train_ids=ids.tolist(),
            split=LOCK,
            shared_centres=inputs["shared_centres_sha256"],
            files=hashes,
            prior_exposure="Step12A refine.py uses TRAIN windows and TRAIN normalization for office_2 seed 401 including all fourteen outer tracks. D1 is a shared supervised prior. N2/N3 omit it entirely.",
            old_model="U-V4 used per-path visual input, metre supervision and frozen checkpoints. C1-R3 is historical only.",
            python=platform.python_version(),
            packages={
                p: version(p)
                for p in ["torch", "numpy", "scipy", "pandas", "matplotlib", "Pillow"]
            },
            devices=subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,driver_version",
                    "--format=csv",
                ],
                text=True,
            ),
        ),
    )
    print(len(hashes), "historical hashes passed")


if __name__ == "__main__":
    audit()
