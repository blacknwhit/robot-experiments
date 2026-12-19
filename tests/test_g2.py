"""CPU checks for the opt-in G2 extension of the original query_fixed recipe."""
from pathlib import Path
import importlib.util
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from configure import render


def load_foresight():
    path = (ROOT / "runtimes/query_fixed/playground/Code/openpi_robocasa365"
            / "src/openpi/models_pytorch/foresight.py")
    spec = importlib.util.spec_from_file_location("g2_foresight", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fs = load_foresight()


class G2Tests(unittest.TestCase):
    def test_only_new_setting(self):
        for n in (2, 4, 8):
            for smoke in (True, False):
                kw = dict(world=n, variant="query_fixed", home="/tmp/home", run_id="example",
                          smoke=smoke, stop=3 if smoke else 70000)
                ref = render(**kw)
                new = render(**kw, g2=True)
                delta = render(**kw, g2_change_only=True)
                self.assertEqual(delta, render(**kw, g2=True, g2_change_only=True))
                self.assertIs(delta["framework"]["pi05"].pop("change_only"), True)
                self.assertEqual(delta, new)
                self.assertEqual(new["framework"]["pi05"].pop("change_loss_weight"), .05)
                self.assertEqual(new, ref)
        with self.assertRaises(ValueError):
            render("baseline", "/tmp/home", "example", 8, g2=True)
        with self.assertRaises(ValueError):
            render("baseline", "/tmp/home", "example", 8, g2_change_only=True)

    def test_signed_differences_and_missing_views(self):
        images = torch.zeros(2, 2, 3, 3, 2, 2)
        images[0, 0, 0] = -1
        images[0, 1, 0] = 1
        images[0, 0, 1] = .75
        images[0, 1, 1] = -.25
        images[1] = 1
        valid = torch.tensor([[[1, 1, 0], [1, 1, 1]], [[0, 1, 1], [1, 0, 1]]], dtype=torch.bool)
        delta, mask = fs.change_images(images, valid)
        self.assertEqual(mask.tolist(), [[[True, True, False]], [[False, False, True]]])
        self.assertTrue((delta[0, 0, 0] == 1).all())
        self.assertTrue((delta[0, 0, 1] == -.5).all())
        self.assertTrue((delta[1] == 0).all())
        backwards, _ = fs.change_images(images.flip(1), valid.flip(1))
        torch.testing.assert_close(backwards, -delta, atol=0, rtol=0)

    def test_train_and_cached_visibility_and_positions(self):
        pad = torch.tensor([[1, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.bool)
        def make(n, change_only=False):
            q = 64 if change_only else 128
            valid = torch.cat([pad, torch.ones(2, q+n, dtype=torch.bool)], 1)
            ar = torch.zeros_like(valid)
            ar[:, 4] = True
            if n:
                ar[:, 4+q] = True
            block = ar.cumsum(1)
            mask = (block[:, None, :] <= block[:, :, None]) & valid[:, :, None] & valid[:, None, :]
            pos = valid.cumsum(1)-1
            fs.change_layout(mask, pos, 4+q, change_only=change_only)
            return mask, pos
        mask, pos = make(50)
        cached, ids = make(0)
        self.assertTrue(torch.equal(mask[:, :132, :132], cached))
        self.assertTrue(torch.equal(pos[:, :132], ids))
        # Deleting the appearance group must preserve every other edge and
        # position, both on a full training pass and on cache construction.
        for n in (0, 50):
            dual, dual_pos = make(n)
            only, only_pos = make(n, change_only=True)
            keep = torch.cat([torch.arange(4), torch.arange(68, 132+n)])
            self.assertTrue(torch.equal(only, dual[:, keep][:, :, keep]))
            self.assertTrue(torch.equal(only_pos, dual_pos[:, keep]))
        for i, n in enumerate([3, 4]):
            self.assertTrue(torch.equal(pos[i, 4:68], n+torch.arange(64)))
            self.assertTrue(torch.equal(pos[i, 68:132], n+114+torch.arange(64)))
            self.assertTrue(torch.equal(pos[i, 132:], n+64+torch.arange(50)))
            self.assertFalse(mask[i, :4, 4:].any())
            self.assertFalse(mask[i, 4:68, 68:].any())
            self.assertFalse(mask[i, 68:132, 4:68].any())
            self.assertFalse(mask[i, 68:132, 132:].any())
            self.assertTrue(mask[i, 4:68, 4:68].all())
            self.assertTrue(mask[i, 68:132, 68:132].all())
            self.assertTrue(mask[i, 132:, 4:].all())
            self.assertTrue(torch.equal(mask[i, 4:, :4], pad[i].expand(178, 4)))

    def test_per_camera_reduction_and_empty_gradient(self):
        dec = fs.FutureDecoder(16, 8, k=1, v=3)
        h = torch.randn(2, 64, 16, requires_grad=True)
        prediction = dec(h)
        self.assertEqual(prediction.shape, (2, 1, 3, 256, 8))
        target = torch.randn_like(prediction)
        valid = torch.zeros(2, 1, 3, dtype=torch.bool)
        total, count, _ = fs.future_loss_terms(prediction, target, valid)
        loss = fs.distributed_future_loss(total, count, world_size=2, accumulation_steps=1)
        self.assertEqual(loss.item(), 0.)
        loss.backward(retain_graph=True)
        self.assertEqual(h.grad.abs().max().item(), 0.)
        valid[0, 0, 2] = True
        total, count, _ = fs.future_loss_terms(prediction, target, valid)
        self.assertEqual(count.item(), 1)
        total.backward()
        self.assertGreater(h.grad[0].norm().item(), 0)
        self.assertEqual(h.grad[1].abs().max().item(), 0)
        self.assertEqual(dec.heads[0].weight.grad.abs().max().item(), 0)


if __name__ == "__main__":
    unittest.main()
