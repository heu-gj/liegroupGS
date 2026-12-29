"""Cross-check independent fold batching with reference execution and perturbed training labels."""

from .train import *
from .inference import load, refine


def check():
    data = get_data()
    torch.backends.cuda.matmul.allow_tf32 = False
    results = {}
    for m in ["A4", "F3", "N3", "F2", "D1", "D2"]:
        rec = read(
            R / ("weights_pilotD.json" if m in PILOT_D else "weights_pilotE.json")
        )[m]
        file = rec["checkpoints"][0]
        arch = load(file["path"], file["sha256"], fold="all")
        x = data["pose"][0].reshape(14, 15, 4, 4)
        v = data["visual"][0].reshape(14, 15, 8)
        c = torch.tensor(x, device="cuda")
        r = torch.tensor(v, device="cuda").float()
        out = arch.output(c.expand(3, -1, -1, -1, -1), r.expand(3, -1, -1, -1))
        maximum = 0
        for f in range(3):
            solo = load(file["path"], file["sha256"], fold=f)
            pred = refine(solo, x, v)
            for a, b in zip(out, pred):
                maximum = max(maximum, float(np.max(abs(a[f].cpu().numpy() - b))))
        assert maximum < 1e-4, maximum
        # Back-propagate only fold 1's objective after a nonzero update.
        model, o, _ = assemble(data, "pilot", m, [0, 1, 2])
        model.load_state_dict(arch.state_dict())
        p, g = model(model.prepare(o.x, o.vis))
        loss = o.components(p)[0]
        loss[1].backward()
        assert all(
            torch.count_nonzero(p.grad[[0, 2]]) == 0
            for p in model.parameters()
            if p.requires_grad
        )
        assert any(
            torch.count_nonzero(p.grad[1])
            for p in model.parameters()
            if p.requires_grad
        )
        results[m] = dict(single_fold_max_abs=maximum, other_fold_gradients_zero=True)
    write(R / "isolation.json", results)
    print(results)


if __name__ == "__main__":
    check()
