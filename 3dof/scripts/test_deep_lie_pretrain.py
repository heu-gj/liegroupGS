#!/usr/bin/env python3
"""Contracts for the Step 11B precheck; CUDA regression runs when available."""

import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.preflight_deep_lie_pretrain import (  # noqa: E402
    SOURCE, FullObjective, compare_state, create_config, determinism_settings,
    diffusion_type, get_adapter, legacy_batch, seed,
)


class PretrainContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_original_default_budget_and_schedule(self):
        config = create_config()
        self.assertEqual(config["steps"], 120000)
        self.assertEqual(config["real_pair_count"], 25)
        self.assertEqual(config["synthetic_pair_count"], 3000)
        self.assertFalse(config["use_diffusion"])
        self.assertEqual(config["first_diffusion_optimizer_step_one_based"], 30002)
        json.dumps(config, allow_nan=False)

    def test_deterministic_runtime_is_strict_and_recorded(self):
        config = create_config()
        seed(config)
        settings = determinism_settings()
        self.assertTrue(settings["deterministic_algorithms"])
        self.assertFalse(settings["deterministic_warn_only"])
        self.assertEqual(settings["cublas_workspace_config"], ":4096:8")

    def test_exact_state_diagnostics_reject_drift(self):
        first = {"model": {"weight": torch.tensor([1.0, 2.0])}, "step": 1}
        self.assertTrue(compare_state(first, first)["exact"])
        changed = {"model": {"weight": torch.tensor([1.0, 2.001])}, "step": 2}
        difference = compare_state(first, changed)
        self.assertFalse(difference["exact"])
        self.assertEqual(difference["difference_count"], 2)
        self.assertGreater(difference["max_abs_tensor_error"], 0)

    def test_cpu_checkpoint_load_preserves_adam_state_device_policy(self):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        layer = nn.Linear(2, 1).to(device)
        optimizer = torch.optim.Adam(layer.parameters(), lr=1e-4)
        layer(torch.ones(2, 2, device=device)).sum().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            torch.save({"model": layer.state_dict(), "optimizer": optimizer.state_dict()}, path)
            state = torch.load(path, map_location="cpu", weights_only=False)
            restored = nn.Linear(2, 1).to(device)
            restored.load_state_dict(state["model"])
            resumed = torch.optim.Adam(restored.parameters(), lr=1e-4)
            resumed.load_state_dict(state["optimizer"])
        self.assertTrue(compare_state(optimizer.state_dict(), resumed.state_dict())["exact"])
        for value in resumed.state.values():
            self.assertEqual(value["step"].device.type, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not accessible in this process")
    def test_cuda_legacy_bilinear_backward_repeats_exactly(self):
        seed(create_config())
        upsample = diffusion_type()(SimpleNamespace(diffusion_steps=25)).unet.upsample
        x = torch.randn(2, 256, 16, 16, device="cuda:0", requires_grad=True)
        gradient = torch.randn(2, 256, 32, 32, device="cuda:0")
        first = torch.autograd.grad(upsample(x), x, gradient)[0]
        repeated = torch.autograd.grad(upsample(x), x, gradient)[0]
        self.assertTrue(torch.equal(first, repeated))

    def test_initial_parameters_and_rng_match_unmodified_legacy_constructor(self):
        config = create_config()
        seed(config)
        actual = FullObjective(config, torch.device("cpu"))
        actual_torch_rng = torch.get_rng_state()
        actual_numpy_rng = np.random.get_state()
        tree = ast.parse(SOURCE.read_text())
        definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "decoder_model")
        definition.body = [node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"]

        class DeviceOnly(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str) and node.value == "cuda:2":
                    return ast.copy_location(ast.Constant(value="cpu"), node)
                return node

        module = ast.fix_missing_locations(DeviceOnly().visit(ast.Module(body=[definition], type_ignores=[])))
        scope = {"torch": torch, "nn": nn, "np": np,
                 "SimpleDiffusionRefinement": diffusion_type(), "SummaryWriter": lambda path: None,
                 "dataloader": lambda *args, **kwargs: SimpleNamespace(get_num_ins=lambda: 1)}
        exec(compile(module, str(SOURCE), "exec"), scope)
        seed(config)
        original = scope["decoder_model"](SimpleNamespace(**{
            **config, "sample_dir": "unused", "checkpoint_dir": "unused",
        }))
        expected = original.state_dict()
        for name, value in actual.state_dict().items():
            original_name = name.removeprefix("representation.")
            self.assertTrue(torch.equal(value, expected[original_name]), name)
        self.assertTrue(torch.equal(actual_torch_rng, torch.get_rng_state()))
        self.assertEqual(actual_numpy_rng[0], np.random.get_state()[0])
        self.assertTrue(np.array_equal(actual_numpy_rng[1], np.random.get_state()[1]))
        self.assertEqual(actual_numpy_rng[2:], np.random.get_state()[2:])

    def test_diffusion_detach_and_condition_gradients_on_real_train_batch(self):
        config = create_config()
        config.update(real_pair_count=2, nimg_per_ins=4, synthetic_pair_count=32)
        seed(config)
        reader = get_adapter()
        self.assertEqual(len(reader.tables["train"]), 19843)
        model = FullObjective(config, torch.device("cpu"))
        batch, ids = legacy_batch(config, reader, torch.device("cpu"))
        self.assertEqual(len(ids), 4)
        losses = model(batch)
        decoder, view, instance = torch.autograd.grad(
            losses["diffusion"], (model.h10_conv_transpose.weight,
                                 model.representation.v_view, model.v_instance), allow_unused=True,
        )
        self.assertIsNone(decoder)
        for gradient in (view, instance):
            self.assertIsNotNone(gradient)
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient.norm()), 0)


if __name__ == "__main__":
    unittest.main()
