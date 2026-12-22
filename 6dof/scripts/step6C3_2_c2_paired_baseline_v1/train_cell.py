"""Train one C2 cell with the frozen Step6A loss and Step6B Q replay."""
import csv
import hashlib
import json
import os
import platform
import subprocess
import time

from .shared import CONFIG, np, replay, require, sha, torch, write


def gpu_details():
    fields = ("index", "name", "uuid", "memory.free", "driver_version")
    row = subprocess.check_output([
        "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits",
    ], text=True)
    snapshot = dict(zip(fields, next(csv.reader([row.strip()], skipinitialspace=True))))
    require(torch.cuda.device_count() == 1, "Expected one visible CUDA device")
    require("A100" in torch.cuda.get_device_name(0), "The visible CUDA device is not an A100")
    return snapshot


def save_checkpoint(history, folder, model, opt, step, scene, seed, train, hashes, method="C2-GPU"):
    path = folder / f"step{step:04d}.pt"
    with path.open("xb") as file:
        torch.save({
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "step": step, "scene": scene, "seed": seed, "method": method,
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            **hashes,
        }, file)
    loaded, checkpoint = history.model(path, train)
    require(history.run.digest_state(loaded.state_dict()) ==
            history.run.digest_state(model.state_dict()), f"Model reload failed at {step}")
    restored = torch.optim.Adam(loaded.parameters(), lr=history.params["learning_rate"])
    restored.load_state_dict(checkpoint["optimizer"])
    require({int(item["step"]) for item in restored.state.values()} == {step},
            f"Adam counter mismatch at {step}")
    require(restored.state_dict()["param_groups"] == opt.state_dict()["param_groups"],
            f"Adam group mismatch at {step}")
    return {"step": step, "path": str(path), "sha256": sha(path), "standalone_reload": True}


def smoke(history, model, train, val, metrics, threshold):
    jacobian = history.core.jacobian_audit(model, val["T"])
    try:
        algebra = history.assess_action(model, train, history.settings)
        algebra_pass = max(algebra["maximum_absolute_errors"].values()) <= threshold["math_max_abs"]
    except AssertionError as error:
        algebra = {"error": str(error) or "Historical group-action assertion failed"}
        algebra_pass = False
    return {
        "passed": bool(not history.run.eval_collapse(metrics, jacobian)
                       and jacobian["fd_max"] <= threshold["jacobian_fd_abs"] and algebra_pass),
        "updates_in_budget": 100, "finite_loss": True, "finite_gradient": True,
        "finite_parameters": True, "oom": False, "standalone_reload": True,
        "jacobian": jacobian, "algebra": algebra, "latent": metrics["latent"],
    }


def train_cell(history, scene, seed, reports, checkpoints, *, auxiliary=None, expected_q_sha=None):
    reports.mkdir(parents=True, exist_ok=False)
    checkpoints.mkdir(parents=True, exist_ok=False)
    steps_done = 0
    try:
        train, val, cell = history.cell(scene, seed)
        schedule = history.verify(cell / "sample_schedule.npz")
        init_path = history.verify(cell / "C1/step0000.pt")
        final = history.verify(cell / "C1/step5000.pt")
        model, init = history.model(init_path, train)
        require((init["scene"], init["seed"], init["method"], init["step"]) ==
                (scene, seed, "C1", 0), f"Wrong initialization for {scene}/{seed}")
        require(init["schedule_sha256"] == sha(schedule) and
                init["protocol_sha256"] == history.config["training_protocol_sha256"] and
                not init["optimizer"]["state"], "Wrong initial checkpoint lineage")
        hashes = {
            "protocol_sha256": sha(CONFIG),
            "initialization_sha256": sha(init_path),
            "schedule_sha256": sha(schedule),
        }
        pools = history.core.window_pool(train, "train")
        val_pools = history.core.window_pool(val, "val")
        params = history.params
        aug = history.config["augmentation"]
        lengths = aug["long_windows"]
        long_batch = aug["long_batch_size"]
        with np.load(schedule, allow_pickle=False) as archive:
            ids = {key: archive[key] for key in archive.files}
        require({key: arr.shape for key, arr in ids.items()} == {
            "adjacent_ids": (params["steps"], params["batch"]),
            **{f"long_k{k}_ids": (params["steps"], long_batch) for k in lengths},
        }, "Unexpected historical sample schedule shape")
        prefix = [slice(aug["long_prefix_start"] + i * long_batch,
                        aug["long_prefix_start"] + (i + 1) * long_batch)
                  for i in range(len(lengths))]
        for k, slots in zip(lengths, prefix):
            require(np.array_equal(pools[k][0][ids[f"long_k{k}_ids"], 0],
                                   pools[1][0][ids["adjacent_ids"][:, slots], 0]),
                    f"Wrong window alignment for k={k}")
        q = replay(ids["adjacent_ids"], history.config, seed)
        q_path = reports / "augmentation_schedule.csv"
        with q_path.open("x", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["step", *(f"adjacent_slot_{i}_Q" for i in range(params["batch"]))])
            writer.writerows((step, *row) for step, row in enumerate(q, 1))
        hashes["augmentation_schedule_sha256"] = sha(q_path)
        if expected_q_sha is not None:
            require(hashes["augmentation_schedule_sha256"] == expected_q_sha, "Q replay differs from paired C2")
        auxiliary_protocol = auxiliary.protocol() if auxiliary is not None else None
        if auxiliary_protocol is not None:
            hashes["auxiliary_protocol_sha256"] = hashlib.sha256(
                json.dumps(auxiliary_protocol, sort_keys=True).encode()
            ).hexdigest()
        write(reports / "protocol_lock.json", {
            **history.config, "scene": scene, "seed": seed, "training": params,
            **({"auxiliary": auxiliary_protocol} if auxiliary_protocol is not None else {}),
            "checkpoint_lineage": hashes,
        })
        write(reports / "asset_hash_audit.json", {
            "C1_initial": sha(init_path), "C1_final": sha(final), "sample_schedule": sha(schedule),
            "C1_optimizer_initially_empty": True, "train_val_pose_fingerprints_match": True,
        })
        device = torch.device("cuda:0")
        snapshot = gpu_details()
        precision = {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        }
        require(precision == history.config["historical_precision"], "Historical precision flags differ")
        require(next(model.parameters()).dtype == torch.float32, "Expected FP32 model")
        write(reports / "gpu_environment.json", {
            "GPU": snapshot, "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__,
            "python": platform.python_version(), "precision": precision, "amp": False,
        })
        threshold = history.settings["evaluation"]["smoke"]
        history.assess_action(history.model(init_path, train)[0], train, history.settings)
        torch.manual_seed(seed)
        model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
        require(opt.state_dict() == init["optimizer"], "Adam does not match the empty Step6A state")
        tensors = history.run.pack(pools, train["T"].to(device=device, dtype=torch.float32))
        transforms = history.augmentation.chart_transforms(history.core.normalizer(train)["center"])
        transforms = transforms.to(device=device, dtype=torch.float32)
        require(len(transforms) == aug["rotations"], "Unexpected number of chart rotations")
        orient = history.augmentation.orient_windows
        ids = {key: torch.as_tensor(values, device=device) for key, values in ids.items()}
        draw = torch.as_tensor(q, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        records, curve = [], []
        started = time.perf_counter()
        with (reports / "training_log.csv").open("x", newline="") as log:
            writer = csv.writer(log, lineterminator="\n")
            auxiliary_columns = auxiliary.columns if auxiliary is not None else ()
            writer.writerow(["step", "loss", "reconstruction", "metric", "variance_floor",
                             "mean_variance", "base_eq", "extra_eq", "grad_norm", "elapsed_seconds",
                             *auxiliary_columns])
            for step, adjacent in enumerate(ids["adjacent_ids"], 1):
                idx = draw[step - 1]
                batch = orient(tensors[1][adjacent], transforms, idx)
                extra = {k: orient(tensors[k][ids[f"long_k{k}_ids"][step - 1]], transforms, idx[slots])
                         for k, slots in zip(lengths, prefix)}
                if step == 1:
                    require(not torch.equal(batch, tensors[1][adjacent]), "First batch did not move")
                    require(all(torch.equal(seq[:, :2], batch[slots])
                                for seq, slots in zip(extra.values(), prefix)), "Q prefix misalignment")
                opt.zero_grad(set_to_none=True)
                loss, parts, eq0, eq1 = history.run.losses(model, "C1", batch, extra, params)
                extra_values = ()
                if auxiliary is not None:
                    weighted, terms = auxiliary(model, extra)
                    extra_values = (loss, *terms.values())
                    loss = loss + weighted
                values = torch.stack([loss, parts["reconstruction"], parts["metric"],
                                      parts["variance_floor"], parts["mean_variance"], eq0, eq1,
                                      *extra_values])
                require(bool(torch.isfinite(values).all()), f"Nonfinite loss at step {step}")
                if step == 1:
                    for term in (eq0, eq1):
                        grads = torch.autograd.grad(term, list(model.encoder.parameters()), retain_graph=True)
                        norm = torch.stack([grad.square().sum() for grad in grads]).sum().sqrt()
                        require(float(norm) > threshold["eq_gradient_min"], "Equivariance gradient below threshold")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), params["clip"],
                                                           error_if_nonfinite=True)
                opt.step()
                steps_done = step
                require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),
                        f"Nonfinite parameters after step {step}")
                logged = values.detach().tolist()
                writer.writerow((step, *logged[:7], float(grad_norm), time.perf_counter() - started, *logged[7:]))
                if step % 100 == 0:
                    log.flush()
                if step == 100 or step % params["validate_every"] == 0:
                    cpu_model = history.core.PoseRepresentation("C", **history.core.normalizer(train))
                    cpu_model.load_state_dict(model.state_dict(), strict=True)
                    cpu_model.eval().requires_grad_(False)
                    curve.append({"step": step, **history.core.evaluate(cpu_model, train, val, val_pools, full=False)})
                if step in history.config["checkpoints"]:
                    method = auxiliary.method if auxiliary is not None else "C2-GPU"
                    records.append(save_checkpoint(history, checkpoints, model, opt, step, scene, seed, train,
                                                   hashes, method))
                    print(f"{scene}/seed{seed} step {step} loss={float(loss.detach()):.8f}", flush=True)
                if step == 100:
                    report = smoke(history, cpu_model, train, val, curve[-1], threshold)
                    write(reports / "smoke_report.json", report)
                    require(report["passed"], f"Smoke failed for {scene}/seed{seed}")
                    print(f"{scene}/seed{seed} Smoke PASS", flush=True)
        require(steps_done == params["steps"] == 5000, "Incomplete update budget")
        write(reports / "checkpoint_manifest.json", {"checkpoints": records})
        write(reports / "validation_curve.json", curve)
        write(reports / "execution_resources.json", {
            "updates": steps_done, "seconds": time.perf_counter() - started,
            "GPU": snapshot["name"], "gpu_index": int(snapshot["index"]), "uuid": snapshot["uuid"],
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        })
        if auxiliary is None:
            history.recheck()
    except Exception as error:
        write(reports / "failure.json", {"updates": steps_done, "error": repr(error)})
        raise
