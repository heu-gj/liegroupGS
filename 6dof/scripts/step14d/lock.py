"""Lock before any optimization. Only archived metadata and source are audited."""

import platform
import sys
import subprocess
from importlib.metadata import version
import torch
from .common import ROOT, RES, CU, C, BASE, OUT, SPLIT, RUNS, sha, write, read, require


def schedule_meta():
    old = read(next(RES.glob("step9_d*/step9_2/office_2/seed401/initialization.json")))
    return dict(
        images=old["rng_streams"]["train_images"],
        gaussians=old["rng_streams"]["gaussian_init"],
        sha256=old["train_schedule"],
    )


def lock():
    refs = {
        "exp/step14c-latent-lie-pose-optimization": "b56634aaa758646c533f47d9782e046dfc6cd639",
        "exp/step14cu-optimized-direct-pose-refinement": BASE,
    }
    for k, v in refs.items():
        assert (
            subprocess.check_output(
                ["git", "ls-remote", "origin", "refs/heads/" + k], text=True
            ).split()[0]
            == v
        )
    scripts = [
        "step14cu/inference",
        "step14a/vggt",
        "step13b/campaign13b",
        "step12b/campaign",
        "run_po3dgs_6dof",
        "run_step7a_deeplie_3dgs",
        "step7a_constraints",
    ]
    files = (
        [ROOT / "scripts" / (f + ".py") for f in scripts]
        + [
            ROOT / "src/gs" / (f + ".py")
            for f in ["renderer_6dof", "gaussian_model", "losses", "perceptual"]
        ]
        + [
            CU / "step14d_3dgs_integration_plan.md",
            CU / "inference_interface.md",
            CU / "inference_manifest.json",
            RES / SPLIT,
            next(RES.glob("step14AS*/radius_ablation/frozen_scales.json")),
        ]
        + [
            p / (m + ".json")
            for p in [CU, C]
            for m in ["checkpoint_manifest", "frozen_prediction_manifest"]
        ]
    )
    write(
        OUT / "historical_audit.json",
        dict(
            origin=refs,
            base=BASE,
            sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
            reused=[
                "GaussianModel, Adam groups, renderer, losses, VGG LPIPS",
                "Step9 train image stream and Gaussian sample stream",
                "Step14CU V4 frozen deployment, Step14C frozen V4 arrays, TRAIN radius factors",
            ],
            excluded=[
                "noisy_cameras, RGB-D init and edges, Step7a priors, GT normalizer",
                "Step12B VAL refinement, legacy dataset reader in trainer",
            ],
            previous_supervision="U/R learned on this scene TRAIN. Radius uses archived TRAIN out-of-fold factors. Historical VAL already observed. Exploratory only.",
        ),
    )
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv",
        ],
        text=True,
    )
    write(
        OUT / "environment.json",
        dict(
            python=sys.executable,
            version=platform.python_version(),
            platform=platform.platform(),
            packages={
                k: version(k)
                for k in [
                    "gsplat",
                    "lpips",
                    "torch",
                    "torchvision",
                    "numpy",
                    "scipy",
                    "pandas",
                    "Pillow",
                    "matplotlib",
                ]
            },
            gpu=gpu,
            cuda=torch.version.cuda,
            visible_train_devices=[0, 1],
            opencv=__import__("cv2").__version__,
        ),
    )
    old = read(next(RES.glob("step13B*/protocol_lock.json")))["gaussian"]
    g = {
        k: v
        for k, v in old.items()
        if k.endswith("_lr")
        or k
        in [
            "width",
            "height",
            "iterations",
            "warmup",
            "gaussian_count",
            "loss_dssim_weight",
            "appearance",
            "batch_size",
            "amp",
            "precision",
            "tf32",
            "densification",
        ]
    }
    write(
        OUT / "experiment_protocol.json",
        dict(
            scene="office_2",
            seed=401,
            pilot=True,
            runs=RUNS,
            train=210,
            heldout=45,
            streams=schedule_meta(),
            config=g,
            smoke="30 steps plus independent 602+ step boundary test, then reset",
            input="TRAIN RGB, cached frozen VGGT C2W, depth and K. U / R as in camera_initialization.json. Never load transforms.json in mapper.",
            map="traj_000/0 identity. Shared cross-track RootSIFT links. A rigid first, allow visual scales only on TRAIN geometric improvement. B rigid. Scale depth with centers. Never replace within-track predictions.",
            snapshots="A0 and B0 separately. stride 5 offset 2, d in (.05,30), 1.3d/fx, RGB logits, identity quaternion, alpha .5. Same snapshot across corrections and restarts.",
            render="near .05 far 30 background RGB .03 log scale [-8,-1] in map units, per-frame K",
            joint="Fixed step 1..600, independent pose Adam step 601..3000 on Tinit @ Exp(xi), reference 0 fixed, bound rho 0.2 scene units and phi 20 deg. No pose prior.",
            loss="0.8 L1 + 0.2 (1-SSIM)/2",
            freeze="All 16 terminal checkpoints before opening any GT poses or VAL RGB. No training or model selection afterwards.",
            scoring=dict(
                queries="all 45 known target cameras, K from benchmark. Q = inv(GT_train[0]) @ GT_val. No pose fitting.",
                primary="Q unchanged. A diagnostic 1 visual unit = 1 m, B uses R estimated metres. Unknown scale and registration errors affect these scores.",
                sensitivity="After seal only, multiply query translations by RMS distance from camera 0 in initial baseline A0 (or B0) divided by GT RMS, over traj_000 TRAIN frames 0..14. One ratio per family, no VAL fitting, no change to models.",
                metrics="RGB [0,1], historical per-image PSNR and SSIM, LPIPS v0.1 VGG [-1,1]. Mean of all views. Failure ledger. Paired differences candidate minus reference, lower LPIPS better.",
                visuals="same middle frames of every trajectory and explicit failures. No filtering.",
                pose="TRAIN initial and terminal in first-camera gauge. ATE without fit. Local RPE inside each track at 1 and 10 frames. Shape is RMS difference of first-relative centers normalized by each track RMS radius.",
            ),
        ),
    )


if __name__ == "__main__":
    lock()
