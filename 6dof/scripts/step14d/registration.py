"""Cross-trajectory registration using only TRAIN RGB, VGGT intrinsics and predictions."""

import itertools
import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

N, L = 14, 15


def features(rgb):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    keypoints, desc = cv2.SIFT_create(
        nfeatures=400, contrastThreshold=0.015
    ).detectAndCompute(img, None)
    if desc is None:
        return np.empty((0, 2)), np.empty((0, 128), np.float32)
    xy = (np.array([kp.pt for kp in keypoints]) + 0.5) / 2.0
    return xy, np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1.0))


def match(rgb):
    """Exhaustive bidirectional RootSIFT retrieval, mutual ratio checks."""
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as pool:
        feats = list(pool.map(features, rgb.reshape(-1, 120, 160, 3)))

        def pair(ij):
            i, j = ij
            p, a = feats[i]
            q, b = feats[j]
            if min(len(a), len(b)) < 2:
                return None
            # OpenCV's batchDistance returns the closest two matches per point.
            x, u = cv2.batchDistance(a, b, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=2)
            y, v = cv2.batchDistance(b, a, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=2)
            jj = u[:, 0]
            ii = np.flatnonzero(
                (x[:, 0] < 0.8**2 * x[:, 1])
                & (v[jj, 0] == np.arange(len(a)))
                & (y[jj, 0] < 0.8**2 * y[jj, 1])
            )
            if len(ii):
                return np.column_stack(
                    [np.full(len(ii), i), np.full(len(ii), j), p[ii], q[jj[ii]]]
                )

        pairs = [
            (i, j)
            for i, j in itertools.combinations(range(N * L), 2)
            if i // L != j // L
        ]
        print(
            "TRAIN SIFT keypoints",
            sum(len(f[0]) for f in feats),
            "pairs",
            len(pairs),
            flush=True,
        )
        return np.concatenate([m for m in pool.map(pair, pairs) if m is not None])


def cached_matches(rgb, path):
    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    if path.exists():
        with np.load(path) as z:
            if str(z["rgb_sha"]) == digest:
                return z["matches"]
    m = match(rgb)
    np.savez(path, matches=m, rgb_sha=digest)
    return m


def lift(k, xy, d):
    x = np.column_stack((xy, np.ones(len(xy))))
    return np.linalg.solve(k, x[..., None])[..., 0] * d[:, None]


def apply(rotation, v):
    return (rotation @ v[..., None])[..., 0]


def points(c2w, K, m, d):
    a = []
    for i in range(2):
        idx = m[:, i].astype(int)
        xy = m[:, 2 + 2 * i : 4 + 2 * i]
        pose = c2w.reshape(-1, 4, 4)[idx]
        v = lift(K.reshape(-1, 3, 3)[idx], xy, d[:, i])
        a.append(apply(pose[:, :3, :3], v) + pose[:, :3, 3])
    return np.stack(a, axis=1)


def reprojection(c2w, K, matches, depths):
    """Symmetric reprojection. Depths must be in the same units as pose translations."""
    p = points(c2w, K, matches, depths)
    q = matches[:, :2].astype(int)
    poses = c2w.reshape(-1, 4, 4)[q]
    v = apply(poses[..., :3, :3].swapaxes(-1, -2), p[:, ::-1] - poses[..., :3, 3])
    h = apply(K.reshape(-1, 3, 3)[q], v)
    uv = h[..., :2] / np.maximum(h[..., 2:], 1.0e-8)
    return np.linalg.norm(uv - matches[:, 2:].reshape(-1, 2, 2), axis=-1), v[..., 2] > 0


def sample_depth(m, depth):
    out = []
    for i in range(2):
        idx = m[:, i].astype(int)
        x, y = (m[:, 2 + 2 * i : 4 + 2 * i] - 0.5).T
        x, y = np.clip(x, 0, 158.9999), np.clip(y, 0, 118.9999)
        u, v = x.astype(int), y.astype(int)
        z = depth.reshape(-1, 120, 160)
        d = sum(
            z[idx, v + b, u + a] * (1 - abs(x - u - a)) * (1 - abs(y - v - b))
            for a, b in itertools.product(range(2), repeat=2)
        )
        out.append(d)
    return np.stack(out, axis=1)


def estimate(x, y, scaled):
    # Fit y = s R x + t; parallel Kabsch for the RANSAC hypotheses.
    a, b = x.mean(-2), y.mean(-2)
    x, y = x - a[..., None, :], y - b[..., None, :]
    U, sigma, Vt = np.linalg.svd(y.swapaxes(-2, -1) @ x)
    sign = np.linalg.det(U @ Vt)
    U[..., :, -1] *= sign[..., None]
    sigma[..., -1] *= sign
    R = U @ Vt
    s = (
        sigma.sum(-1) / np.maximum(np.square(x).sum((-1, -2)), 1.0e-10)
        if scaled
        else np.ones_like(sign)
    )
    t = b - apply(R, a) * s[..., None]
    return R, t, s


def pair_estimate(m, p, d, scaled, seed):
    """Rank cross-view pairs by feature support. Fit trajectory j -> i."""
    rng = np.random.default_rng(seed)
    pair = m[:, 0].astype(int) * N * L + m[:, 1].astype(int)
    count = np.bincount(pair)[pair]
    selected = np.flatnonzero(count >= 5)
    if len(selected) < 15:
        return None
    idx = rng.choice(
        selected, size=(1536, 3), p=count[selected] / count[selected].sum()
    )
    x, y = p[:, 1], p[:, 0]
    t1, t2 = x[idx[:, 1]] - x[idx[:, 0]], x[idx[:, 2]] - x[idx[:, 0]]
    good = np.linalg.norm(np.cross(t1, t2), axis=1) > 0.003 * np.median(d[:, 1]) ** 2
    if not good.any():
        return None
    idx = idx[good]
    R, t, s = estimate(x[idx], y[idx], scaled)
    good = (s > 0.12) & (s < 8.0)
    if not good.any():
        return None
    R, t, s = R[good], t[good], s[good]
    candidates = rng.choice(selected, size=min(len(selected), 384), replace=False)
    err = np.linalg.norm(
        (R @ x[candidates].T) * s[:, None, None] + t[:, :, None] - y[candidates].T,
        axis=1,
    )
    denom = np.sqrt(d[candidates, 0] * d[candidates, 1] * s[:, None])
    best = np.maximum(1.0 - np.square(err / (0.06 * denom)), 0.0).sum(1).argmax()
    R, t, s = R[best], t[best], s[best]
    for threshold in [0.07, 0.06, 0.05, 0.05]:
        delta = np.linalg.norm((x @ R.T) * s + t - y, axis=1) / np.sqrt(
            d[:, 0] * d[:, 1] * s
        )
        keep = (delta < threshold) & (count >= 3)
        if keep.sum() < 12:
            return None
        R, t, s = estimate(x[keep], y[keep], scaled)
    return keep, R, t, s, delta


def edges(m, p, d, scaled):
    a, b = m[:, :2].astype(int).T // L

    def fit(pair):
        i, j = pair
        ix = np.flatnonzero((a == i) & (b == j))
        obj = pair_estimate(m[ix], p[ix], d[ix], scaled, i * N + j)
        if obj is None:
            return
        k, R, t, s, delta = obj
        ids = ix[k]
        unique = np.unique(m[ids, :2], axis=0)
        spread = np.std(p[ids], axis=0)
        return (i, j), dict(
            ids=ids,
            R=R,
            t=t,
            s=s,
            n=len(ids),
            n_pairs=len(unique),
            median=np.median(delta[k]),
            spread=np.linalg.norm(spread, axis=1) / np.median(d[ids], axis=0),
            n_frames=[len(np.unique(v)) for v in unique.T],
        )

    with ThreadPoolExecutor(6) as pool:
        return dict(
            v
            for v in pool.map(fit, itertools.combinations(range(N), 2))
            if v is not None
        )


def spanning_tree(graph):
    """Maximum-support tree, rooted at TRAIN trajectory 0."""
    T = np.tile(np.eye(4), (N, 1, 1))
    seen = {0}
    tree = []
    while len(seen) < N:
        pool = [
            (e["n"], i, j) for (i, j), e in graph.items() if (i in seen) ^ (j in seen)
        ]
        if not pool:
            raise RuntimeError(f"Disconnected visual graph: component {sorted(seen)}")
        _, i, j = max(pool)
        edge = graph[i, j]
        M = transform(edge)
        if i in seen:
            T[j] = T[i] @ M
        else:
            T[i] = T[j] @ np.linalg.inv(M)
        tree.append((i, j))
        seen.update((i, j))
    return T, tree


def transform(edge):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = edge["R"] * edge["s"], edge["t"]
    return T


def unpack(T):
    scale = np.cbrt(np.linalg.det(T[:, :3, :3]))
    anchors = T.copy()
    anchors[:, :3, :3] /= scale[:, None, None]
    return anchors, scale


def assemble(c2w, anchors, scale):
    poses = c2w.copy()
    poses[..., :3, 3] *= scale[:, None, None]
    return anchors[:, None] @ poses


def jac(x, scaled):
    J = np.zeros((len(x), 3, 7 if scaled else 6))
    u, v, w = x.T
    J[:, 0, 1], J[:, 0, 2] = w, -v
    J[:, 1, 0], J[:, 1, 2] = -w, u
    J[:, 2, 0], J[:, 2, 1] = v, -u
    J[:, :, 3:6] = np.eye(3)
    if scaled:
        J[:, :, 6] = x
    return J


def optimize(c2w, K, m, d, T, scaled):
    """IRLS with 3D alignment and symmetric reprojection of predicted depths.

    Each trajectory has just one left-trivialized SE(3) or Sim(3) increment.
    The first is fixed and all frame-internal poses are immutable.
    """
    width = 7 if scaled else 6
    q = m[:, :2].astype(int)
    groups = q // L
    p = points(c2w, K, m, d)
    kk = K.reshape(-1, 3, 3)[q]
    uv = m[:, 2:].reshape(-1, 2, 2)
    indices = np.argsort(groups[:, 0] * N + groups[:, 1])
    blocks = np.split(
        indices, np.flatnonzero(np.diff((groups[:, 0] * N + groups[:, 1])[indices])) + 1
    )
    for it in range(25):
        A, s = unpack(T)
        X = apply(T[groups, :, :][:, :, :3, :3], p) + T[groups][:, :, :3, 3]
        J = [jac(v, scaled) for v in X.transpose(1, 0, 2)]
        denom = np.sqrt((d * s[groups]).prod(axis=1))[:, None]
        residual = (X[:, 0] - X[:, 1]) / denom
        W = 1.0 / np.sqrt(
            1.0 + (np.linalg.norm(residual, axis=-1) / (0.10 if it < 5 else 0.035)) ** 2
        )
        base = W[:, None] / denom
        vec = [(X[:, 0] - X[:, 1]) * base]
        mat = [np.concatenate([J[0], -J[1]], axis=2) * base[..., None]]
        if scaled:
            for col in [6, 13]:
                mat[0][:, :, col] -= 0.5 * vec[0]
        if it >= 5:
            poses = assemble(c2w, A, s).reshape(-1, 4, 4)[q]
            for i in range(2):
                proj = kk[:, i] @ poses[:, i, :3, :3].swapaxes(-1, -2)
                h = apply(proj, X[:, 1 - i] - poses[:, i, :3, 3])
                depth = np.maximum(
                    h[:, 2:], 0.1 * d[:, i : i + 1] * s[groups[:, i : i + 1]]
                )
                a = h[:, :2] / depth
                r = a - uv[:, i]
                w = 0.012 / np.sqrt(1.0 + (np.linalg.norm(r, axis=1) / 4.0) ** 2)
                w[h[:, 2] <= 0] = 0.0
                g = (proj[:, :2] - a[..., None] * proj[:, 2:3]) / depth[..., None]
                F = (g @ J[1 - i]) * w[:, None, None] * (-1 if i == 0 else 1)
                vec.append(r * w[:, None])
                mat.append(np.concatenate([F, -F], axis=2))
        Jstack = np.concatenate(mat, axis=1)
        rhs = np.concatenate(vec, axis=1)
        H = np.zeros((N * width, N * width))
        b = np.zeros(N * width)
        for idx in blocks:
            col = (groups[idx[0], :, None] * width + np.arange(width)).ravel()
            G = Jstack[idx].reshape(-1, 2 * width)
            H[np.ix_(col, col)] += G.T @ G
            b[col] -= G.T @ rhs[idx].ravel()
        H += np.diag(np.maximum(1.0e-8, H.diagonal() * 0.00001))
        step = np.linalg.solve(H[width:, width:], b[width:]).reshape(-1, width)
        update = np.tile(np.eye(4), (N - 1, 1, 1))
        update[:, :3, :3] = Rotation.from_rotvec(step[:, :3]).as_matrix()
        update[:, :3, 3] = step[:, 3:6]
        if scaled:
            update[:, :3, :3] *= np.exp(step[:, 6:7, None])
        T[1:] = update @ T[1:]
        if it > 6 and np.max(np.abs(step)) < 1.0e-6:
            break
    return unpack(T)


def initial(m, p, d, scaled):
    graph = edges(m, p, d, scaled)
    graph = {
        k: v
        for k, v in graph.items()
        if v["n"] >= 55 and v["n_pairs"] >= 15 and min(v["n_frames"]) >= 4
    }
    T, tree = spanning_tree(graph)
    print(
        "Initial",
        len(graph),
        "edges, tree",
        tree,
        "scales",
        unpack(T)[1].round(3),
        flush=True,
    )
    return T, tree, graph


def fit():
    from .common import W

    with np.load(W / "vision.npz") as z:
        m = cached_matches(z["rgb"], W / "sift_train.npz")
        d = sample_depth(m, z["depth"])
        assert np.isfinite(d).all() and np.all(d > 0)
        assert z["names"][0] == "traj_000" and z["ids"][0, 0] == 0
        K = z["K"]
        groups = m[:, :2].astype(int) // L
        p = points(z["A0"], K, m, d)
        T, tree, graph = initial(m, p, d, True)
        # Validate redundant links against the independent maximum-support path.
        A, s = unpack(T)
        err, pos = reprojection(assemble(z["A0"], A, s), K, m, d * s[groups])
        err[~pos] = np.inf
        rejected = {
            k: float(np.median(err[e["ids"]]))
            for k, e in graph.items()
            if np.median(err[e["ids"]]) >= 15
        }
        graph = {k: v for k, v in graph.items() if k not in rejected}
        assert all(k in graph for k in tree)
        ids = np.sort(np.concatenate([x["ids"] for x in graph.values()]))
        subset = np.sort(
            np.random.default_rng(15).choice(
                ids, size=min(18000, len(ids)), replace=False
            )
        )
        result = dict(
            matches=m[ids], depths=d[ids], fit_idx=np.searchsorted(ids, subset)
        )
        details = {}
        for name in ["A_rigid", "A", "B"]:
            scaled = name == "A"
            c = z[name[0] + "0"]
            dep = d if name[0] == "A" else d * z["r_scale"][groups]
            if scaled:
                M = T.copy()
                edges_used = graph
                selected = tree
            else:
                M, selected, edges_used = initial(m, points(c, K, m, dep), dep, False)
            anchors, scale = optimize(c, K, m[subset], dep[subset], M, scaled)
            np.testing.assert_allclose(
                np.linalg.det(anchors[:, :3, :3]), 1.0, atol=1.0e-8
            )
            np.testing.assert_allclose(anchors[0], np.eye(4), atol=1.0e-8)
            assert np.isfinite(anchors).all() and np.all(scale > 0) and scale[0] == 1.0
            result["anchors_" + name] = anchors
            result["scale_" + name] = scale
            details[name] = (edges_used, selected)
            err, pos = reprojection(
                assemble(c, anchors, scale), K, m[ids], dep[ids] * scale[groups[ids]]
            )
            print(
                name,
                "positive depth",
                pos.mean(),
                "median, P90",
                np.quantile(err[pos], [0.5, 0.9]),
                flush=True,
            )
        return result, details, rejected


def summary(values):
    values = np.asarray(values)
    return dict(
        count=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p90=float(np.percentile(values, 90)),
        max=float(np.max(values)),
    )


def loop_stats(graph, selected, anchors, scale):
    """Raw triangle closure and fitted-relative vs independent non-tree edges."""

    def stats(matrices):
        t = np.array(matrices)
        a, s = unpack(t)
        return dict(
            loops=len(t),
            rotation_deg=summary(
                np.rad2deg(Rotation.from_matrix(a[:, :3, :3]).magnitude())
            ),
            translation_norm=summary(np.linalg.norm(t[:, :3, 3], axis=1)),
            abs_log_scale=summary(abs(np.log(s))),
        )

    G = {k: transform(e) for k, e in graph.items()}
    triangles = [
        G[i, j] @ G[j, k] @ np.linalg.inv(G[i, k])
        for i, j, k in itertools.combinations(range(N), 3)
        if (i, j) in G and (j, k) in G and (i, k) in G
    ]
    T = anchors.copy()
    T[:, :3, :3] *= scale[:, None, None]
    loops = [
        np.linalg.inv(T[i]) @ T[j] @ np.linalg.inv(edge)
        for (i, j), edge in G.items()
        if (i, j) not in selected
    ]
    return dict(triangle=stats(triangles), fitted_vs_non_tree=stats(loops))


def pnp_validation(c, K, m, d):
    """Use other trajectories' depth-lifted matches to check each fixed camera.

    One point per target keypoint, RANSAC EPNP. No estimates flow back into the
    graph, input poses, scene, optimization, scoring or association filtering.
    """
    q = m[:, :2].astype(int)
    xy = m[:, 2:].reshape(-1, 2, 2)
    obj = points(c, K, m, d)[:, ::-1]
    cv2.setRNGSeed(401)
    attempted, inliers, rot, trans = [], [], [], []
    for i, (pose, k) in enumerate(zip(c.reshape(-1, 4, 4), K.reshape(-1, 3, 3))):
        src = q == i
        image_points, ind = np.unique(xy[src], axis=0, return_index=True)
        if len(ind) < 12:
            continue
        attempted.append(i)
        ok, rv, tv, idx = cv2.solvePnPRansac(
            obj[src][ind],
            image_points,
            k,
            None,
            iterationsCount=200,
            reprojectionError=4.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or idx is None or len(idx) < 8:
            continue
        inliers.append(len(idx) / len(ind))
        R = cv2.Rodrigues(rv)[0]
        rot.append(np.rad2deg(Rotation.from_matrix(R @ pose[:3, :3]).magnitude()))
        trans.append(np.linalg.norm(-R.T @ tv.ravel() - pose[:3, 3]))
    return dict(
        attempted=len(attempted),
        supported=len(rot),
        fraction_inliers=summary(inliers),
        rotation_diff_deg=summary(rot),
        center_diff=summary(trans),
    )


def triangulation_validation(c, K, m):
    """Triangulate stars of >=3 TRAIN views sharing one mutual keypoint.

    Distinct central keypoints may see the same landmark. This measures internal
    consistency, and is not a count of independent scene points.
    """
    poses = c.reshape(-1, 4, 4)
    kk = K.reshape(-1, 3, 3)
    q = m[:, :2].astype(int)
    xy = m[:, 2:].reshape(-1, 2, 2)
    view = np.concatenate((q[..., None], xy), axis=2)
    center, ids = np.unique(view.reshape(-1, 3), axis=0, return_inverse=True)
    src = np.r_[np.arange(len(center)), ids.ravel()]
    views = np.concatenate([center, view[:, ::-1].reshape(-1, 3)])
    idx = views[:, 0].astype(int)
    # Multiple SIFT orientations can yield several pairs from one image.
    # Retain one observation per view to require a true three-camera baseline.
    _, unique = np.unique(np.column_stack([src, idx]), axis=0, return_index=True)
    src, idx, views = src[unique], idx[unique], views[unique]
    mask = np.bincount(src)[src] >= 3
    src, idx, uv = src[mask], idx[mask], views[mask, 1:]
    _, group = np.unique(src, return_inverse=True)
    pose, k = poses[idx], kk[idx]
    ray = apply(pose[:, :3, :3], lift(k, uv, np.ones(len(idx))))
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    # Sum perpendicular ray distances; discard near-parallel observations.
    P = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    H = np.zeros((group.max() + 1, 3, 3))
    g = np.zeros((len(H), 3))
    np.add.at(H, group, P)
    np.add.at(g, group, apply(P, pose[:, :3, 3]))
    ev = np.linalg.eigvalsh(H)
    keep = ev[:, 0] > 0.0003 * ev[:, 2]
    xyz = np.zeros_like(g)
    xyz[keep] = np.linalg.solve(H[keep], g[keep, ..., None])[..., 0]
    h = apply(k @ pose[:, :3, :3].swapaxes(-2, -1), xyz[group] - pose[:, :3, 3])
    pos = keep[group] & (h[:, 2] > 0)
    err = np.linalg.norm(h[pos, :2] / h[pos, 2:] - uv[pos], axis=-1)
    return dict(
        stars=len(H),
        conditioned=int(keep.sum()),
        positive_fraction=float(pos.sum() / keep[group].sum()),
        reprojection_px=summary(err),
    )


def audit(result, details, rejected):
    from .common import W, OUT, write, sha, table, METHODS

    reg = W / "registration.npz"
    m = result["matches"]
    d = result["depths"]
    q = m[:, :2].astype(int)
    with np.load(W / "sift_train.npz") as f:
        raw = f["matches"]
    with np.load(W / "vision.npz") as f:
        names = f["names"].tolist()
        frame_ids = f["ids"]
        K = f["K"]
        r = f["r_scale"]
        baseline = {x: f[x + "0"] for x in ["A", "B"]}
        # Undo each shared anchor and (for A) the one extra path scale.
        # The original corrected 15-frame poses must be recovered exactly.
        recovery = {}
        for method in METHODS:
            anchors, scale = (
                result["anchors_" + method[0]],
                result["scale_" + method[0]],
            )
            original = f[method].astype(float)
            world = assemble(original, anchors, scale)
            restored = np.linalg.inv(anchors)[:, None] @ world
            restored[..., :3, 3] /= scale[:, None, None]
            np.testing.assert_allclose(restored, original, atol=1e-10, rtol=0.0)
            recovery[method] = float(np.max(np.abs(restored - original)))
    assert names[0] == "traj_000" and frame_ids[0, 0] == 0
    report = dict(
        scene="office_2",
        pilot_seed=401,
        split="TRAIN",
        reference=dict(trajectory=names[0], frame=int(frame_ids[0, 0])),
        inverse_registration_max_abs_pose_error=recovery,
        input_sha256=sha(W / "vision.npz"),
        registration_sha256=sha(reg),
        raw_matches_sha256=sha(W / "sift_train.npz"),
        opencv=cv2.__version__,
        sources="TRAIN RGB and per-frame VGGT K, predicted depth, A0 poses; B0 poses and frozen radius scale for B. No ground truth, depth labels, historical registration edges or held-out views.",
        matching="2x bicubic grayscale SIFT (400 requested per view), RootSIFT, exhaustive cross-trajectory retrieval, mutual Lowe ratio <0.8.",
        geometry="Lift with per-frame intrinsics, bilinear predicted depths. RANSAC Kabsch/Umeyama (1536 hypotheses, frame pairs with >=5 mutual matches, sample count-weighted); robust refit at 5% geometric-mean depth, >=3 mutual matches per frame pair. Graph threshold >=55 inliers, >=15 view pairs, >=4 views on each side. Maximum-support spanning tree rooted at first TRAIN view.",
        association="Use A visual pair inliers with median tree reprojection <15px for all arms. Each rigid tree initialized independently. Shared 18,000-match sample (seed 15), IRLS on relative depth-normalized 3D and symmetric pixel errors. Fix first trajectory, one transform per other trajectory. Never re-estimate anchors after pose correction.",
        evaluation="Each match contributes two directions; reprojection statistics over positive target depths only. Both endpoints count for direct support. A frame with a valid incoming reprojection <=5px counts as covered; bilateral criterion requires both directions. Trajectory-anchored cameras also include views without direct support. TRAIN diagnostics reuse correspondences and thus are not held-out scores.",
        validation="Diagnostic PnP checks each view with >=12 distinct target keypoints against depth-lifted observations from other trajectories. EPNP RANSAC, 4px threshold, >=8 inliers. Triangulation checks >=3-view keypoint stars by ray least squares, discard eigenvalue ratio <=0.0003. Neither diagnostic changes any pose.",
        loops="Triangle closure i<-j<-k<-i and discrepancy of fitted relative transform vs direct non-tree pair. Translation norms in trajectory i units (A native, B recovered); these are internal disagreements, not ground truth pose errors.",
        trajectories=names,
        tested_trajectory_pairs=N * (N - 1) // 2,
        tested_image_pairs=N * (N - 1) // 2 * L * L,
        retrieved_image_pairs=len(np.unique(raw[:, :2], axis=0)),
        mutual_matches=len(raw),
        effective_matches=len(m),
        effective_image_pairs=len(np.unique(q, axis=0)),
        effective_trajectory_pairs=len(np.unique(q // L, axis=0)),
        camera_frames_with_matches=len(np.unique(q)),
        fit_matches=len(result["fit_idx"]),
        rejected_non_tree_edges=[[names[i], names[j]] for i, j in rejected],
        groups={},
    )
    rows = []
    pair_rows = []
    for name, (graph, selected) in details.items():
        A, s = result["anchors_" + name], result["scale_" + name]
        c = assemble(baseline[name[0]], A, s)
        dep = d * (s * r if name == "B" else s)[q // L]
        err, pos = reprojection(c, K, m, dep)
        valid = pos & (err <= 5)
        bilateral = valid.all(1)
        has_frame = np.bincount(q.ravel(), minlength=N * L)
        support = np.bincount(q[valid], minlength=N * L)
        mutual = np.bincount(q[bilateral].ravel(), minlength=N * L)
        degrees = np.bincount(np.array(list(graph)).ravel(), minlength=N)
        registered = np.isfinite(c).all(axis=(1, 2, 3)) & (degrees > 0)
        for i in range(N * L):
            j, t = divmod(i, L)
            e = err[(q == i) & pos]
            rows.append(
                dict(
                    mode=name,
                    trajectory=names[j],
                    frame_id=frame_ids[j, t],
                    matches=has_frame[i],
                    positive=len(e),
                    within5=support[i],
                    bilateral_within5=mutual[i],
                    median_px=np.median(e) if len(e) else "",
                    p90_px=np.percentile(e, 90) if len(e) else "",
                )
            )
        for (i, j), edge in graph.items():
            pair_rows.append(
                dict(
                    mode=name,
                    trajectory_i=names[i],
                    trajectory_j=names[j],
                    in_tree=(i, j) in selected,
                    pair_inliers=edge["n"],
                    image_pairs=edge["n_pairs"],
                    scale_j_to_i=edge["s"],
                    normalized_3d_median=edge["median"],
                    spread_i=edge["spread"][0],
                    spread_j=edge["spread"][1],
                    views_i=edge["n_frames"][0],
                    views_j=edge["n_frames"][1],
                )
            )
        stats = dict(
            registered=int(registered.sum()),
            registration_rate=float(registered.mean()),
            failed_trajectories=[n for n, ok in zip(names, registered) if not ok],
            connected=len(selected) == N - 1,
            graph_edges=len(graph),
            degree=degrees.tolist(),
            spanning_tree=[[names[i], names[j]] for i, j in selected],
            anchored_views=int(registered.sum() * L),
            covered_views_5px=int(np.sum(support > 0)),
            bilateral_covered_views_5px=int(np.sum(mutual > 0)),
            within5=float(valid.mean()),
            bilateral_within5=float(bilateral.mean()),
            positive_fraction=float(pos.mean()),
            reprojection_px=summary(err[pos]),
            scale_extra=s.tolist(),
            depth_scale=(s * r if name == "B" else s).tolist(),
            anchors_c2w=A.tolist(),
            closure=loop_stats(graph, selected, A, s),
            pnp=pnp_validation(c, K, m, dep),
            triangulation=triangulation_validation(c, K, m),
        )
        report["groups"][name] = stats
    # A visual scaling is justified only by a lower median and tail error.
    rigid, visual = [
        report["groups"][key]["reprojection_px"] for key in ["A_rigid", "A"]
    ]
    assert all(visual[key] < rigid[key] for key in ("median", "p90"))
    report["decision"] = (
        "A: raw VGGT local corrections + TRAIN visual scale registration. A rigid-only has large cross-trajectory reprojection tails. A scaling applies to both local translations and depth. B: historical radius recovery, rigid registration only. A and B scale conventions differ."
    )
    ratio = r / result["scale_A"]
    report["radius_over_visual_normalized_to_reference"] = (ratio / ratio[0]).tolist()
    table("registration_frames.csv", rows)
    table("registration_edges.csv", pair_rows)
    write(OUT / "registration_audit.json", report)


def main():
    from .common import W, OUT, read, sha, require

    require(
        sha(W / "vision.npz") == read(OUT / "input_manifest.json")["sha256"],
        "Vision archive changed",
    )
    result, details, rejected = fit()
    path = W / "registration.npz"
    if path.exists():
        # Verify a replay without invalidating any downstream scene snapshots.
        with np.load(path) as existing:
            assert set(result) == set(existing.files)
            for key, array in result.items():
                np.testing.assert_allclose(
                    array, existing[key], atol=1.0e-10, rtol=1.0e-10
                )
    else:
        with path.open("xb") as stream:
            np.savez(stream, **result)
    audit(result, details, rejected)


if __name__ == "__main__":
    main()
