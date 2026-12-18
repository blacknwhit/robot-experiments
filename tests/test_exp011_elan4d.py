"""Portable Human300 recipes, geometry, control paths and launcher. No data downloads."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp011_elan4d_human300 import HERE, STATS
from experiments.exp011_elan4d_human300.config import ARMS, recipe, draw_seed, model_spec
from experiments.exp011_elan4d_human300.preflight import code_hash, CODE_ID, verify_stats
from experiments.c3_action.data import RankIndices
from contract import DEFAULTS, runtime_tokenizer
from elan4d.control import ControlLayer, TrackDecoder, attach
from elan4d.recipe import coefficient
from elan4d.targets import targets
from elan4d.training import motion_errors


class Release(unittest.TestCase):
    def test_inventory(self):
        entries = (HERE / "SHA256SUMS").read_text().splitlines()
        files = {k: v for v, k in (row.split("  ", 1) for row in entries)}
        self.assertEqual(len(files), len(entries))
        for base in (HERE, ROOT / "runtimes/elan4d"):
            for f in base.glob("*"):
                if f.suffix in {".sh", ".py", ".md", ".json", ".sha256"}:
                    self.assertIn(f.relative_to(ROOT).as_posix(), files)
        for name, digest in files.items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(code_hash(), CODE_ID)
        verify_stats(json.loads(STATS.read_bytes())["selected_rows_sha256"])

    def test_portable_launcher_and_exports(self):
        from robot_eval.spec import load_spec
        from elan4d.adapter import create

        with tempfile.TemporaryDirectory() as tmp:
            h = Path(tmp) / "H"
            out = Path(tmp) / "E"
            for key in ("base_checkpoint", "tokenizer", "norm_stats"):
                f = h / DEFAULTS[key]
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"fixture")
            env = dict(
                os.environ,
                POLICY_PY=sys.executable,
                ROBOT_EXPERIMENTS_HOME=str(h),
                ROBOT_EXPERIMENTS_RUN_ROOT=str(out),
            )
            for key in ("EXP011_RESOURCES", "EXP011_ARCHIVE_ROOT"):
                env.pop(key, None)
            for arm in ARMS:
                for args in ([], ["--smoke", "--gpus", "2"]):
                    cmd = ["bash", str(HERE / "train.sh"), arm, "--dry-run", *args]
                    cfg = json.loads(subprocess.check_output(cmd, cwd=ROOT, env=env))
                    self.assertEqual(cfg["stop"], 10 if args else 75000)
                    self.assertEqual(cfg["world"], 2 if args else 8)
                    self.assertIn(f"--nproc_per_node={cfg['world']}", cfg["command"])
                    self.assertEqual(cfg["world"] * cfg["accumulation"] * cfg["micro_batch"], 64)
                    self.assertEqual(cfg["workers_per_rank"], 4)
                run = out / f"human300-{arm}-s42"
                c = json.loads((run / "config.json").read_bytes())
                self.assertEqual(c["arm"], arm)
                self.assertEqual(c["steps"] * c["global_batch"], 4800000)
                self.assertEqual(c["export_steps"][-1], c["steps"])
                self.assertTrue(runtime_tokenizer(run).is_file())
                for kind in ("raw", "ema"):
                    spec = model_spec(c, 75000, sys.executable, run, kind)
                    path = run / "model_spec.json"
                    path.write_text(json.dumps(spec))
                    loaded = load_spec(path)
                    self.assertEqual(loaded.factory, "elan4d.adapter:create")
                    self.assertIn(Path(inspect.getfile(create)).resolve(), loaded.source_files().values())
                    self.assertIn(runtime_tokenizer(run), loaded.asset_files().values())
                    self.assertIn(arm, loaded.model_id)
                    self.assertTrue(loaded.model_id.endswith(kind))
                from experiments.exp011_elan4d_human300.config import configure

                with patch("hashlib.file_digest", side_effect=AssertionError("hot-path checksum")):
                    self.assertEqual(
                        configure(h, out, run.name, arm, False, None, 8), run / "config.json"
                    )
                with self.assertRaises(ValueError):
                    configure(h, out, run.name, arm, False, None, 4)

    def test_slots_and_schedule(self):
        for arm in ARMS:
            for world in (1, 2, 4, 8):
                c = recipe(arm, world)
                self.assertEqual(c["schedule_steps"], 100000)
                self.assertEqual(c["accumulation"] * world, 8)
                for step in (0, 1, 19999, 20000, 74999):
                    rows = [i for r in range(world) for i in RankIndices(step, step + 1, r, world)]
                    self.assertEqual(rows, list(range(step * 64, step * 64 + 64)))
                    acc = c["accumulation"]
                    self.assertEqual(
                        [draw_seed(42, step, r, acc, j) for r in range(world) for j in range(acc)],
                        [42 + 8192 * step + i for i in (0, 1, 2, 3, 256, 257, 258, 259)],
                    )
                ours = arm == "ours_ELAN4D"
                self.assertAlmostEqual(coefficient(1, c), 0.00008 if ours else 0.1)
                self.assertAlmostEqual(coefficient(50000, c), 0.08 if ours else 0.1)
                self.assertAlmostEqual(coefficient(75000, c), 0.04 if ours else 0.1)

    def test_kinematics(self):
        scale = np.array(json.loads(STATS.read_bytes())["scale"], dtype="f4")
        s = np.zeros((51, 16), "f4")
        s[:, 6] = s[:, 13] = 1
        s[:, 7] = 0.45
        s[:, 0] = np.arange(len(s)) * 0.01
        s[5, 5:7] = np.sqrt(0.5)
        s[5, 8] = 0.03
        for n in (1, 2, 6, 50, 51):
            a, va, q = targets(s[:n], scale, True)
            b, vb, qb = targets(s[:n], scale, False)
            self.assertEqual(a.shape, (8, 16))
            self.assertEqual(b.shape, (50, 12))
            np.testing.assert_array_equal(q, qb)
            self.assertEqual(va.sum(), 16 * sum(k < n for k in (5, 10, 15, 20, 25, 30, 40, 50)))
            self.assertEqual(vb.sum(), 12 * (n - 1))
            self.assertTrue((a[~va] == 0).all() and (b[~vb] == 0).all())
            np.testing.assert_allclose(
                a[:, :12] * scale[1:, :12], b[[4, 9, 14, 19, 24, 29, 39, 49]], atol=1e-6
            )
            if n >= 6:
                np.testing.assert_allclose(a[0, 12:] * scale[1, 12:], [0.05, 0, -0.45, 0.5], atol=1e-6)
                np.testing.assert_allclose(b[4].reshape(4, 3), [[0, 0.03, 0]] * 4, atol=1e-6)

    def test_control(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        expert = torch.randn(2, 50, 1024, requires_grad=True)
        layer = ControlLayer()
        state, residual = layer(expert, None)
        self.assertEqual(residual.count_nonzero(), 0)
        self.assertGreater(torch.autograd.grad(residual.sum(), layer.inject.weight)[0].norm(), 0)
        for ours in (True, False):
            dec = TrackDecoder(ours)
            y = dec(state, torch.randn(2, 4, 3))
            self.assertEqual(y.shape, (2, 8, 16) if ours else (2, 50, 12))
            mask = torch.ones_like(y, dtype=torch.bool)
            mask[:, -1] = False
            loss = motion_errors(y, torch.zeros_like(y), ours)[mask].mean()
            a, b, c = torch.autograd.grad(
                loss, [expert, layer.down.weight, y], allow_unused=True, retain_graph=True
            )
            self.assertIsNone(a)
            self.assertGreater(b.norm(), 0)
            self.assertEqual(c[~mask].count_nonzero(), 0)
        self.assertEqual(motion_errors(torch.ones(4), torch.zeros(4), False).mean(), 3)

    def test_inference_controls(self):
        from types import SimpleNamespace as NS

        torch.set_num_threads(1)

        class Norm(nn.Module):
            def forward(self, x):
                return x, None

        layers = [NS(input_layernorm=Norm(), self_attn=NS(o_proj=nn.Identity())) for _ in range(18)]
        policy = nn.Module()
        policy.paligemma_with_expert = NS(gemma_expert=NS(model=NS(layers=layers)))
        attach(policy, deploy=True)
        self.assertEqual(len(policy.state_dict()), 108)
        self.assertFalse(hasattr(policy, "motion_decoder"))

        def forward(x):
            for layer in layers:
                x = layer.self_attn.o_proj(layer.input_layernorm(x)[0])
            return x

        with torch.no_grad():
            x = torch.randn(1, 50, 1024)
            self.assertTrue(torch.equal(x, forward(x)))
            for layer in policy.motion_control:
                layer.inject.weight.diagonal().fill_(0.001)
            expected = x
            control = None
            for layer in policy.motion_control:
                control, delta = layer(expected, control)
                expected = expected + delta
            self.assertFalse(torch.equal(x, expected))
            self.assertTrue(torch.equal(forward(x), expected))
            self.assertTrue(torch.equal(forward(x), expected))


if __name__ == "__main__":
    unittest.main()
