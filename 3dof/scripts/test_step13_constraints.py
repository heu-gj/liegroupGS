#!/usr/bin/env python3
"""CPU contracts for the actual frozen Step12/Step13 interfaces."""

import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gs.lie_constraints import FrozenPoseConstraints
from src.lie.pretrain_a_adapt import DeepLiePretrainAAdapt


def main():
    torch.set_num_threads(4)
    cfg = json.loads((ROOT / "configs/step13_lieposegs.json").read_text())
    frozen = FrozenPoseConstraints(ROOT / cfg["interface"], ROOT / cfg["direct_checkpoint"])
    directory = ROOT / "outputs/DeepLie_Pretrain/step11B_A_adapt/formal_A_adapt_full_v1"
    rep_config = json.loads((directory / "config.json").read_text())["model"]
    reference = DeepLiePretrainAAdapt(rep_config)
    reference.load_state_dict(torch.load(directory / "checkpoint_best_val.pt", map_location="cpu", weights_only=False)["model"])
    reference.requires_grad_(False)
    p = torch.tensor([[0.373, 0.913, 37.3], [0.417, 0.951, 42.7], [1.7, 1.1, 359.0], [1.7, 1.1, 360.0]])
    location, view = reference.representation.normalized_codes()
    br, bl, _ = reference.representation.build_generators()
    q = p[:, :2] / p.new_tensor([0.05, 0.05])
    a = p[:, 2] / 10
    target = {"grid_loc": q.floor().long(), "rest_loc": q - q.floor(), "grid_angle": a.floor().long(), "rest_angle": a - a.floor()}
    vv, ll = reference.code_pair(target, location, view, br, bl)
    loc, yaw = frozen.encode_pose(p)
    assert torch.equal(loc, ll) and torch.equal(yaw, vv), "Pose readout differs from trained A-adapt"
    edges = torch.tensor([[0, 1]])
    first, second = [{k: v[i:i+1] for k, v in target.items()} for i in (0, 1)]
    l, v = reference.motion_losses(first, second, vv[:1], ll[:1], vv[1:2], ll[1:2], br, bl)
    motion, _ = frozen.motion_loss(p, ll.detach(), vv.detach(), edges)
    assert torch.allclose(motion, l + v, atol=1e-8, rtol=1e-5), "Motion math differs from A-adapt"
    frozen.double()
    probe = p[:2].double().requires_grad_(True)
    image_loc, image_yaw = ll[:2].double().detach(), vv[:2].double().detach()
    code_ok = torch.autograd.gradcheck(lambda x: torch.cat(frozen.encode_pose(x), -1), (probe,), fast_mode=True)
    motion_ok = torch.autograd.gradcheck(lambda x: frozen.motion_loss(x, image_loc, image_yaw, edges)[0], (probe,), fast_mode=True)
    cols = []
    for axis in range(3):
        direction = torch.zeros_like(probe); direction[:, axis] = 1
        _, column = torch.autograd.functional.jvp(lambda x: torch.cat(frozen.encode_pose(x), -1), probe, direction)
        cols.append(column)
    jac = torch.stack(cols, -1) * probe.new_tensor([0.01, 0.01, 1.0])
    sv = torch.linalg.svdvals(jac)
    assert bool((sv[:, -1] / sv[:, 0] > 1e-4).all())
    periodic = probe.detach().clone(); periodic[:, 2] = 0
    shifted = periodic.clone(); shifted[:, 2] = 360
    assert all(torch.equal(x, y) for x, y in zip(frozen.encode_pose(periodic), frozen.encode_pose(shifted)))
    assert all(not p.requires_grad and p.grad is None for p in frozen.parameters())
    print(json.dumps({"status": "passed", "A_adapt_pose_equivalence": True, "A_adapt_motion_equivalence": True,
                      "code_gradcheck": code_ok, "motion_gradcheck": motion_ok,
                      "scaled_jacobian_singular_values": sv.tolist(), "frozen_network_parameters": True}))


if __name__ == "__main__":
    main()
