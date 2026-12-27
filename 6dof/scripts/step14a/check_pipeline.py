"""Offline regression of the whole correction loop, never a VGGT result.

Run in a disposable directory with random weights, no assets or image input.
Only pass/fail software checks go to stdout. All temporary data are discarded.
"""
import json
from pathlib import Path
import tempfile

import torch

from src.cameras.se3 import se3_exp
from src.se3_deeplie_v1.representation import PoseRepresentation
from .assets import require
from .metrics import evaluate, scale_audit
from .train import train, frozen, predict, SMOKE, PILOT


def main():
    torch.set_num_threads(1)
    torch.manual_seed(6501)
    d1 = PoseRepresentation("C", [.12, .32, -.46], 1.72)
    with torch.no_grad():
        d1.gauge_upper.normal_(std=.08)
    labels = se3_exp(torch.randn(17, 15, 6).cumsum(1) * .055)
    inputs = labels @ se3_exp(torch.randn(17, 15, 6) * .003)
    def paths(a, indices):
        return {f"fixture_{i:02d}": a[i].numpy() for i in indices}
    raw, gt = (paths(x, range(14)) for x in (inputs, labels))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        work = out / "checkpoints"
        require(scale_audit(gt, raw, out)["allow_training"], "Fixture scale mismatch")
        state = train(d1, raw, gt, out, work, "cpu")
        models = frozen(d1, state, work, "cpu")
        pred, _ = predict(models, raw, "cpu")
        pred2, _ = predict(models, paths(inputs, range(14, 17)), "cpu")
        s = evaluate(gt, pred, paths(labels, range(14,17)), pred2, out)
        require(set(s["VAL"]) == {"B0", "B1", "B2", "B3"}, "Scoring failed")
        print(json.dumps(dict(scope="synthetic software test only, no Replica, VGGT or D1 weights",
                              device="cpu", torch=str(torch.__version__), fixture_seed=6501,
                              smoke_iterations_per_arm=SMOKE, pilot_iterations_per_arm=PILOT,
                              arms=list(models), strict_reload=True, scoring=True,
                              train_checks={arm: r["gates"] for arm, r in state["pilot"]["arms"].items()})))


if __name__ == "__main__":
    main()
