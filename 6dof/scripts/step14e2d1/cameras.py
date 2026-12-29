"""Invocation of the original frozen Step14E-1 global RGB forward. No GT reader."""

from .common import *
from step14e1.vggt_audit import REPO, WEIGHTS
from step14a.vggt import preflight, to_c2w
from step14e1.global_vggt import GlobalVGGT, memory
from PIL import Image
import torch, cv2, sys, os, gc, tempfile


def run():
    cv2.setNumThreads(1)
    assert "A100" in torch.cuda.get_device_name()
    assert (
        read(R / "history.json")["weights"]["sha256"]
        == read(OLD / "results/step14E1/vggt_high.json")["identity"]["weights_sha256"]
    )
    torch.cuda.set_per_process_memory_fraction(0.60)
    model = None
    for name in sys.argv[1:]:
        assert name in ("B", "Dev", "C")
        record = R / f"vggt_{name}.json"
        source = W / "routes" / f"{name}_rgb.npz"
        if record.exists():
            info = read(record)
            checked(info["input"])
            checked(info["output"])
            continue
        with np.load(source) as z:
            rgb, ids = z["rgb"], z["ids"]
        n = 15 * SETS[name]
        assert (
            rgb.shape == (n, 480, 640, 3)
            and rgb.dtype == np.uint8
            and np.all(np.diff(ids) == 1)
        )
        if model is None:
            model = GlobalVGGT(
                preflight(REPO, WEIGHTS, W / f"preflight_{name}", "cuda:0")
            )
            assert (
                model.adapter.identity
                == read(OLD / "results/step14E1/vggt_high.json")["identity"]
            )
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory(prefix="step14e2d1-") as folder:
            paths = []
            for x, i in zip(rgb, ids):
                path = Path(folder) / f"{i:07d}.png"
                Image.fromarray(x).save(path, compress_level=1)
                paths.append(path)
            images = [
                dict(
                    sequence=j,
                    track=f"{name}{j//15:02d}",
                    id=int(ids[j]),
                    rgb_sha256=digest(rgb[j]),
                    png_sha256=sha(p),
                )
                for j, p in enumerate(paths)
            ]
            print("independent scene", name, n, flush=True)
            a, seconds = model.predict(paths)
        p = a["c2w"]
        np.testing.assert_array_equal(to_c2w(a["w2c"]), p)
        # Deliberately retain no depth, intrinsic or RGB arrays in the pose input.
        output = save(
            W / f"{name}_poses.npz",
            ids=ids,
            c2w=p,
            w2c=a["w2c"],
            pose_enc=a["pose_enc"],
        )
        del a
        write(
            record,
            dict(
                split=name,
                input=artifact(source),
                output=output,
                images=images,
                identity=model.adapter.identity,
                scene_forwards=1,
                gt_input=False,
                native=[640, 480],
                hfov=80,
                model_input=[n, 3, 392, 518],
                crop="official crop",
                device=torch.cuda.get_device_name(),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                precision=str(model.adapter.precision),
                attention=model.observed,
                seconds=seconds,
                memory=memory(),
                order=digest(ids),
                convention="raw OpenCV camera-to-world, inverted from decoded OpenCV W2C",
            ),
        )
        print(name, seconds, output["sha256"], flush=True)


if __name__ == "__main__":
    run()
