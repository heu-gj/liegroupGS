"""New native Replica sensor captures. No VGGT, error, or learned-model dependency.

Run with Step9 Habitat. The sensor poses and RGB leave through separate files.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import habitat_sim
import numpy as np
import quaternion
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT
sys.path.insert(0, str(SOURCE / "scripts"))
from generate_replica_6dof import make_sim, SIM_FROM_WORLD, SIM_ROTATION, rot, sha
from step14e1.highres_capture import camera, SPLIT, LOCK

W = ROOT / "outputs/step14E2D1/routes"
R = ROOT / "results/step14E2D1"
MOTIONS = "small_translation large_translation small_rotation large_rotation coupled straight curve turn variable_speed stop_restart sparse_sampling wide_view continuous complex".split()
SETS = dict(B=(2401, range(14)), Dev=(2402, [0, 4, 6, 9]), C=(3401, range(14)))
GLCV = np.diag([1.0, -1.0, -1.0, 1.0])
DEG = np.pi / 180
K = camera(640, 480, 80)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def emit_csv(name, records):
    with (R / f"routes_{name}.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def read(p):
    return json.loads(p.read_text())


def dump(p, d):
    with p.open("x") as f:
        json.dump(d, f, allow_nan=False, indent=2)
        f.write("\n")


def source(target, gpu, cached_assets):
    assert sha(SPLIT) == LOCK
    scene = read(SPLIT)["scenes"]["office_2"]
    manifest = Path(scene["root"]) / "transforms.json"
    assert sha(manifest) == scene["transforms_sha256"]
    origin = read(manifest)
    frames = origin["frames"]
    train = np.array([f["T_c2w"] for f in frames if f["split"] == "train"])
    assert train.shape == (210, 4, 4)
    cap = manifest.parents[2] / "capture/office_2"
    cfg = read(cap / "config.json")
    stage = cap / "replica.stage_config.json"
    assert sha(stage) == origin["local_stage_override_sha256"]
    attrs = read(stage)
    assets = (
        Path(cfg["replica_root"]) / "office_2"
        if cached_assets is None
        else cached_assets.resolve()
    )
    hist = read(ROOT / "results/step14E1/highres_capture.json")
    assert cfg["hfov_deg"] == 80 and hist["habitat_sim"] == habitat_sim.__version__
    np.testing.assert_allclose(hist["K"], K, atol=1e-10)
    np.testing.assert_allclose(origin["T_sim_from_canonical_world"], SIM_FROM_WORLD)
    hashes = {k: sha(assets / k) for k in hist["assets_sha256"]}
    assert hashes == hist["assets_sha256"]
    attrs.update(
        render_asset=str(assets / "mesh.ply"),
        collision_asset=str(assets / "mesh.ply"),
        nav_asset=str(assets / "habitat/mesh_semantic.navmesh"),
    )
    localstage = target / stage.name
    dataset = target / "replica.scene_dataset_config.json"
    dump(localstage, attrs)
    dump(dataset, read(cap / dataset.name))
    cfg.update(
        width=640,
        height=480,
        physical_gpu=gpu,
        stage_config=localstage,
        scene_dataset_config=dataset,
        replica_root=str(assets.parent),
    )
    with (ROOT / "results/step14E1/highres_frames.csv").open() as f:
        old_rgb = {
            r["native_rgb_sha256"] for r in csv.DictReader(f) if r["split"] == "train"
        }
    assert len(old_rgb) == 210
    return cfg, hashes, train, old_rgb, assets


def clearance_test(assets):
    # Replica Ptex mesh stores X, -Z, Y in the renderer frame. A convex hull of each
    # quad is inside its centroid ball, irrespective of the triangle diagonal.
    with (assets / "mesh.ply").open("rb") as f:
        h = []
        for _ in range(128):
            h.append(f.readline().decode().strip())
            if h[-1] == "end_header":
                break
        assert "format binary_little_endian 1.0" in h and h[-1] == "end_header"
        nv, nf = [int(i.split()[-1]) for i in h if i.startswith("element ")]
        v = np.fromfile(f, [("xyz", "<3f4"), ("n", "<3f4"), ("rgb", "3u1")], nv)["xyz"]
        quads = np.fromfile(f, [("n", "u1"), ("idx", "<4i4")], nf)
        assert np.all(quads["n"] == 4) and not f.read(1)
    canonical = v.astype(float) @ SIM_FROM_WORLD[:3, :3]
    np.testing.assert_allclose(canonical.min(0), [-3.427174, -1.226505, -5.297983], atol=0.001)
    verts = canonical[quads["idx"]]
    centers = verts.mean(axis=1)
    rad = np.linalg.norm(verts - centers[:, None], axis=-1).max(axis=1)
    groups = []
    bins = np.ceil(rad * 20).astype(int)
    for b in np.unique(bins):
        mask = bins == b
        groups.append((float(rad[mask].max()), cKDTree(centers[mask])))

    def lower_bound(x):
        return float(min(tree.query(x)[0].min() - r for r, tree in groups))

    return lower_bound


def sweep(path, gap=0.02):
    steps = np.maximum(
        np.ceil(np.linalg.norm(np.diff(path, axis=0), axis=-1) / gap).astype(int), 1
    )
    return np.concatenate(
        [
            np.linspace(a, b, n, endpoint=False)
            for a, b, n in zip(path[:-1], path[1:], steps)
        ]
        + [path[-1:]]
    )


def candidate(pf, rng, k):
    # A different sampled origin, heading, amplitude, speed and camera aim per trajectory.
    start = np.asarray(pf.get_random_navigable_point(), dtype=float)
    if not np.isfinite(start).all() or abs(start[1] + 1.026505) > 0.08:
        return
    s = np.linspace(0, 1, 15)
    tau = s.copy()
    if k == 8:
        tau = s - 0.78 * np.sin(2 * np.pi * s) / (2 * np.pi)
    elif k == 9:
        tau = np.r_[np.linspace(0, 0.45, 6), [0.45] * 3, np.linspace(0.45, 1, 7)[1:]]
    elif k == 10:
        tau = np.r_[0, np.cumsum([1, 1, 2, 3, 2, 1, 1, 2, 1, 2, 1, 2, 3, 1])] / 23
    elif k == 13:
        tau = s + 0.54 * np.sin(2 * np.pi * s) / (2 * np.pi)
    length = rng.uniform(
        *[
            (0.18, 0.36),
            (2.30, 3.3),
            (0.65, 1.25),
            (0.4, 1.05),
            (1.2, 1.85),
            (0.8, 1.9),
            (1.2, 1.9),
            (1.0, 1.8),
            (1.15, 1.6),
            (0.85, 1.45),
            (1.65, 2.35),
            (0.65, 1.45),
            (1.05, 1.8),
            (1.0, 1.6),
        ][k]
    )
    heading = rng.uniform(-np.pi, np.pi)
    phi = np.zeros(14) + heading
    bend = rng.choice([-1, 1])
    if k == 6:
        phi += bend * np.linspace(0, rng.uniform(1.5, 2.35), 14)
    elif k == 7:
        phi += (
            bend
            * rng.uniform(1.2, 1.75)
            * (1 + np.tanh((np.arange(14) - 6.5) / 1.45))
            / 2
        )
    elif k == 13:
        phi += bend * 1.1 * np.sin(np.linspace(0, 2.3 * np.pi, 14))
    dx = np.c_[np.cos(phi), np.zeros(14), np.sin(phi)] * length * np.diff(tau)[:, None]
    p = start + np.vstack([np.zeros(3), np.cumsum(dx, axis=0)])
    # Verify the entire interpolated base path at 2 cm or less.
    samples = sweep(p)
    if not all(pf.is_navigable(q.astype(np.float32)) for q in samples):
        return
    if not all(
        np.linalg.norm(pf.try_step(a.astype(np.float32), b.astype(np.float32)) - b)
        < 0.025
        for a, b in zip(p[:-1], p[1:])
    ):
        return
    baseline = rng.uniform(1.23, 1.53)
    elevation = rng.uniform(0.03, 0.095) if k != 5 else 0.0
    p[:, 1] += baseline + elevation * np.sin(
        rng.uniform(-np.pi, np.pi) + tau * (5 if k == 13 else 2.4)
    )
    # For the pause (k=9), the camera dwells in place with continuing rotation.
    yaw = rng.uniform(-np.pi, np.pi)
    span = rng.choice([-1, 1]) * rng.uniform(
        *[
            (6, 18),
            (12, 35),
            (1, 4),
            (65, 104),
            (30, 58),
            (6, 23),
            (18, 46),
            (45, 77),
            (15, 35),
            (8, 20),
            (20, 40),
            (25, 58),
            (12, 27),
            (25, 55),
        ][k]
    )
    phase = rng.uniform(0, 2 * np.pi, 2)
    y = yaw + DEG * span * (s - 0.5)
    if k == 7:
        y = yaw + bend * DEG * abs(span) * np.tanh((s - 0.5) * 4) / 2
    if k == 13:
        y += DEG * 18 * np.sin(2 * np.pi * s)
    amp = 0.05 if k == 2 else (1.3 if k == 13 else 0.8)
    pitch = rng.uniform(-5, 4) + amp * 10 * np.sin(phase[0] + 2.9 * s)
    roll = rng.uniform(-3, 3) + amp * 7 * np.sin(phase[1] + 3.5 * s)
    orient = [
        rot([0, 1, 0], ya) * rot([1, 0, 0], pi * DEG) * rot([0, 0, 1], ro * DEG)
        for ya, pi, ro in zip(y, pitch, roll)
    ]
    return p, orient, tau


def inspect(camera_sim, agent, proposed, prior, prior_rgb, clearance, k, why):
    centers, orient, tau = proposed
    safety = clearance(sweep(centers)) - 0.01001
    if safety < 0.12:
        why["mesh"] += 1
        return
    desired = np.tile(np.eye(4), (15, 1, 1))
    desired[:, :3, 3] = centers
    desired[:, :3, :3] = (
        np.stack([quaternion.as_rotation_matrix(q) for q in orient]) @ GLCV[:3, :3]
    )
    dist = np.linalg.norm(centers[:, None] - prior[None, :, :3, 3], axis=-1)
    trace = np.einsum("iab,jab->ij", desired[:, :3, :3], prior[:, :3, :3])
    if np.any((dist < 0.08) & (trace > 1 + 2 * np.cos(8 * DEG))):
        why["near_previous"] += 1
        return
    images = []
    poses = []
    checks = []
    hashes = set()
    for j, (center, q) in enumerate(zip(centers, orient)):
        state = habitat_sim.AgentState()
        state.position = (SIM_FROM_WORLD[:3, :3] @ center).astype(np.float32)
        state.rotation = SIM_ROTATION * q
        agent.set_state(state)
        obs = camera_sim.get_sensor_observations()
        rgb = obs["rgb"][..., :3].copy()
        depth = obs["depth"]
        valid = np.isfinite(depth) & (depth > 0.15) & (depth < 20.0)
        if valid.mean() < 0.98 or rgb.std() < 15 or np.quantile(depth, 0.05) < 0.2:
            why["view_coverage"] += 1
            return
        # One predeclared long-sightline track. Only rendering QC sees depth.
        if k == 11 and j == 0 and np.quantile(depth[valid], 0.75) < 3.2:
            why["short_sightline"] += 1
            return
        sensor = agent.get_state().sensor_states["rgb"]
        t = np.eye(4)
        t[:3, :3] = quaternion.as_rotation_matrix(sensor.rotation)
        t[:3, 3] = sensor.position
        pose = np.linalg.inv(SIM_FROM_WORLD) @ t @ GLCV
        err = np.abs(pose - desired[j]).max()
        assert err < 2e-6
        np.testing.assert_allclose(pose @ np.linalg.inv(pose), np.eye(4), atol=1e-12)
        image_sha = digest(rgb)
        if image_sha in prior_rgb or image_sha in hashes:
            why["duplicate"] += 1
            return
        hashes.add(image_sha)
        checks.append(
            dict(
                native_rgb_sha256=image_sha,
                sensor_max_error=err,
                valid_fraction=valid.mean(),
                rgb_std=rgb.std(),
                sweep_lower_bound_m=safety,
            )
        )
        images.append(rgb)
        poses.append(pose)
    return np.asarray(images), np.asarray(poses), checks, tau, hashes


def save(path, **data):
    with path.open("xb") as f:
        np.savez(f, **data)
    with np.load(path, allow_pickle=False) as arr:
        assert set(arr.files) == set(data)
        for key, value in data.items():
            np.testing.assert_array_equal(arr[key], value)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def capture(sim, cfg, prior, prior_rgb, clearance):
    metadata = []
    frames = []
    out = {}
    agent = sim.initialize_agent(0)
    for split, (seed, order) in SETS.items():
        sim.seed(seed)
        pf = sim.pathfinder
        pf.seed(seed)
        rng = np.random.default_rng(seed)
        images = []
        cameras = []
        reasons = Counter()
        for i, k in enumerate(order):
            name = f"{split}{i:02d}"
            for attempt in range(3000):
                spec = candidate(pf, rng, k)
                if spec is None:
                    reasons["navmesh"] += 1
                    continue
                item = inspect(
                    sim, agent, spec, prior, prior_rgb, clearance, k, reasons
                )
                if item is not None:
                    break
            else:
                raise ValueError((name, dict(reasons)))
            rgb, poses, checks, tau, hashes = item
            prior_rgb.update(hashes)
            prior = np.concatenate([prior, poses])
            images.extend(rgb)
            cameras.extend(poses)
            for j, row in enumerate(checks):
                frames.append(
                    dict(
                        split=split,
                        track=name,
                        motion=MOTIONS[k],
                        frame_id=seed * 1000 + i * 15 + j,
                        index=i * 15 + j,
                        trajectory_frame=j,
                        path_fraction=tau[j],
                        **row,
                    )
                )
            distance = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
            angle = (
                np.arccos(
                    np.clip(
                        (
                            np.einsum(
                                "bij,bij->b", poses[1:, :3, :3], poses[:-1, :3, :3]
                            )
                            - 1
                        )
                        / 2,
                        -1,
                        1,
                    )
                )
                / DEG
            )
            metadata.append(
                dict(
                    split=split,
                    track=name,
                    motion=MOTIONS[k],
                    seed=seed,
                    attempts=attempt + 1,
                    length_m=distance.sum(),
                    total_turn_deg=angle.sum(),
                    min_step_m=distance.min(),
                    max_step_m=distance.max(),
                    clearance_lower_bound_m=checks[0]["sweep_lower_bound_m"],
                    path_sha256=digest(poses),
                )
            )
            print(
                name,
                MOTIONS[k],
                "attempt",
                attempt + 1,
                "length",
                round(distance.sum(), 3),
                "turn",
                round(angle.sum(), 2),
                flush=True,
            )
        poses = np.asarray(cameras)
        images = np.asarray(images)
        ids = seed * 1000 + np.arange(len(poses), dtype=np.int64)
        assert (
            images.shape == (len(order) * 15, 480, 640, 3) and images.dtype == np.uint8
        )
        assert poses.shape == (len(order) * 15, 4, 4)
        assert np.isfinite(poses).all()
        assert np.max(abs(np.linalg.det(poses[:, :3, :3]) - 1)) < 1e-10
        preview = save(W / f"{split}_rgb.npz", rgb=images, ids=ids, K=K)
        labels = save(W / f"{split}_gt.npz", ids=ids, c2w=poses)
        out[split] = dict(
            seed=seed,
            frames=len(poses),
            trajectories=len(order),
            rejected_before_inference=dict(reasons),
            rgb=preview,
            gt=labels,
        )
        print("Saved", split, flush=True)
    assert len(set(f["path_sha256"] for f in metadata)) == 32
    assert len(set(f["native_rgb_sha256"] for f in frames)) == 480
    emit_csv("tracks", metadata)
    emit_csv("frames", frames)
    return out, dict(
        min_clearance_m=float(min(f["clearance_lower_bound_m"] for f in metadata)),
        min_valid_fraction=float(min(f["valid_fraction"] for f in frames)),
        min_rgb_std=float(min(f["rgb_std"] for f in frames)),
        max_sensor_error=float(max(f["sensor_max_error"] for f in frames)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument(
        "--cached-assets",
        type=Path,
        help="Optional read-only local copy of office_2, checked against all archived E1 asset hashes",
    )
    a = parser.parse_args()
    R.mkdir(exist_ok=True, parents=True)
    W.mkdir(exist_ok=True, parents=True)
    assert not any(W.glob("*.npz")), W
    with tempfile.TemporaryDirectory() as folder:
        cfg, hashes, prior, seen, assets = source(Path(folder), a.gpu, a.cached_assets)
        print("Inputs verified", flush=True)
        clearance = clearance_test(assets)
        sim = make_sim(cfg)
        try:
            print("Navmesh bounds", sim.pathfinder.get_bounds(), flush=True)
            collections, checks = capture(sim, cfg, prior, seen, clearance)
        finally:
            sim.close()
    report = dict(
        scene="Replica office_2",
        seed_history=9202,
        source_split_sha256=LOCK,
        sets=collections,
        verify=checks,
        renderer="Habitat-Sim PINHOLE",
        version=habitat_sim.__version__,
        gpu=a.gpu,
        intrinsics=K.tolist(),
        hfov_deg=80,
        width=640,
        height=480,
        convention="Canonical Replica +Y up, actual sensor C2W converted to OpenCV by right multiplication by diag(1,-1,-1,1). Metres.",
        policies=[
            "New 15-frame paths from independent RNG seeds. B is training, Dev is held for training diagnosis and C is evaluation only.",
            "Design and validity checks precede VGGT. Physical checks use simulator depth only for view validity. No depth exported or fed to learned models.",
            "Reject near-poses within both 8 cm and 8 degrees of any previous accepted track or Step9 TRAIN sensor. No repeated RGB digests.",
            "Ground floor Y=-1.027 m, navmesh samples spaced at most 2 cm. The swept position clearance conservatively subtracts quad bounding radii and 1 cm interpolation uncertainty, plus 10 micrometres for roundoff. Reject below 12 cm.",
            "Require forward valid fraction >=98% (0.15 to 20 m), depth P05 >=0.2 m, RGB standard deviation >=15. The wide-view track starts with P75 depth >=3.2 m.",
            "Pausing means translation pauses for 3 intervals with continuing angular motion. Sparse sampling uses varying increments along a continuous path.",
        ],
        files={
            p.name: sha(p)
            for p in [R / "routes_frames.csv", R / "routes_tracks.csv", Path(__file__)]
        },
        assets_sha256=hashes,
    )
    dump(R / "routes.json", report)
    print("Completed", checks, flush=True)


if __name__ == "__main__":
    main()
