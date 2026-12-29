"""Run before the training matrix, without validation inputs."""

from .objective import *
from .data import get_data
import json


def run():
    data = get_data()
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {}
    for m in CONFIG:
        model, o, _ = assemble(data, "pilot", m, [0])
        opt = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=0.001
        )
        v = model.prepare(o.x, o.vis)
        d, g = model(v)
        assert d.abs().max() == 0 and g.min() > 0
        start = o.components(d)[0]
        (start.sum()).backward()
        grad0 = {
            n: p.grad.norm().item()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        assert max(grad0.values()) > 0
        opt.step()
        opt.zero_grad(set_to_none=True)
        d, g = model(v)
        z = o.components(d)[0]
        z.sum().backward()
        grad = {
            n: p.grad.norm().item()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        assert min(grad.values()) > 0 and np.isfinite(list(grad.values())).all(), (
            m,
            grad,
        )
        x = o.x
        with torch.no_grad():
            pred = compose_delta(x, d)
            assert torch.allclose(pred, x @ se3_exp(d), atol=2e-6)
            assert torch.equal(x[:, :, 0], pred[:, :, 0])
            if CONFIG[m]["task"] == "rot":
                assert torch.equal(x[..., :3, 3], pred[..., :3, 3])
            if CONFIG[m]["task"] == "trans":
                assert torch.equal(x[..., :3, :3], pred[..., :3, :3])
            result[m] = dict(
                **model.counts(),
                initial_zero=True,
                grad_first=grad0,
                grad_second=grad,
                initial_loss=start.item(),
                after_one=z.item(),
                gate_mean_step2=g.mean().item(),
                limits=model.cap.cpu().flatten().tolist()
            )
    model, o, _ = assemble(data, "pilot", "F3", [0])
    x = o.x[:, :2]
    a = prior_for(CONFIG["F3"]).cuda()
    q = x.clone()
    q[..., :3, 3] += a.normalizer.center
    i, j = q.unsqueeze(-3), q[:, :, model.links]
    z = a(q)
    ref = (
        a.action(j @ inverse(i), z.unsqueeze(-2).expand(-1, -1, -1, 12, -1))
        - z[:, :, model.links]
    )
    feat = model.prepare(x, o.vis[:, :2])[0]
    calc = feat[..., 28:].reshape(*x.shape[:3], 12, 23)[..., 6:22]
    diff = (
        (ref.masked_fill(~model.valid[None, None, ..., None], 0) - calc)
        .abs()
        .max()
        .item()
    )
    assert diff < 1e-4
    write(
        R / "numerical.json",
        dict(models=result, d1_action_max_error=diff, model_count=len(result)),
    )
    print("checked", len(result), "historical action maximum discrepancy", diff)


if __name__ == "__main__":
    run()
