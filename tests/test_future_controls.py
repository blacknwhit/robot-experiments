"""Offline CPU checks. Set VJEPA_WEIGHTS to also exercise the actual V-JEPA 2.1 encoder."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtimes/query_fixed"
sys.path[:0] = [str(ROOT / "scripts"), str(RUNTIME / "playground/Code/openpi_robocasa365/src"),
                str(RUNTIME / "starVLA/dataloader/gr00t_lerobot")]
from configure import render
from foresight_data import resolve_targets
from openpi.models_pytorch.foresight import ForesightConfig, distributed_future_loss
from openpi.models_pytorch.foresight_preprocessing import CAMERAS, SLOTS, preprocess_video, preprocess_pair
from openpi.models_pytorch.future_controls import (
    ControlDecoder, FrozenVideoTeacher, control_terms, target_shape,
)


def config(mode, n=8):
    return render("query_fixed", "/tmp/runs", "test", n, future_control=mode)


@dataclass
class Obs:
    images: dict
    state: torch.Tensor


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        torch.manual_seed(42)

    def test_recipes(self):
        identities = []
        for mode in ("pixel", "sparse", "dense"):
            for n in (2,4,8):
                cfg = config(mode, n)
                fs = ForesightConfig.parse(cfg["framework"]["pi05"]["foresight"])
                data = cfg["datasets"]["vla_data"]
                self.assertEqual(data["per_device_batch_size"], 8)
                self.assertEqual(data["per_device_batch_size"]*n*cfg["trainer"]["gradient_accumulation_steps"],64)
                self.assertEqual(fs.future_control, mode)
                self.assertEqual(fs.future_offsets, tuple(data["foresight_offsets"]))
                self.assertEqual(fs.future_offsets, tuple(range(1,51)) if mode=="dense" else (25,50))
                self.assertEqual((fs.weight(0),fs.weight(1000)), (0.,.15))
                self.assertIsNone(fs.teacher_ema_decay)
                self.assertEqual("video_weights" in cfg["framework"]["pi05"], mode!="pixel")
            identities.append(bytes(fs.signature(2048,1152,(16,16)).tolist()))
        self.assertEqual(len(set(identities)),3)
        alt=render("query_fixed","/tmp/home","test",8,future_control="pixel",control_init="before-time-mlp")
        early=ForesightConfig.parse(alt["framework"]["pi05"]["foresight"])
        self.assertTrue(early.early_control_query)
        self.assertNotEqual(bytes(early.signature(2048,1152,(16,16)).tolist()),identities[0])
        with self.assertRaises(ValueError):
            render("query_fixed","/tmp/home","bad",8,g2=True,control_init="before-time-mlp")
        for kwargs in (dict(g2=True),dict(g2_change_only=True)):
            with self.assertRaises(ValueError):
                render("query_fixed","/tmp/home","bad",8,future_control="sparse",**kwargs)
        with self.assertRaises(ValueError):
            render("baseline","/tmp/home","bad",8,future_control="pixel")

    def test_times(self):
        ts = np.arange(54)/20.
        ids, _, _, valid = resolve_targets(ts, 3, list(range(1,51)),20.)
        np.testing.assert_array_equal(ids,np.arange(4,54))
        self.assertTrue(valid.all())
        self.assertFalse(resolve_targets(ts,4,range(1,51),20.)[-1][-1])
        ts[20] += .035
        self.assertFalse(resolve_targets(ts,3,range(1,51),20.)[-1][16])
        self.assertTrue(resolve_targets(ts,3,[25,50],20.)[-1].all())

    def test_control_checkpoint_files(self):
        import tempfile
        from checkpoint import required_files, validate
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cp = root / "checkpoint-2"
            for name in required_files(2, fixed=False):
                file = cp/name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"x")
            (cp/"latest").write_text("pytorch_model")
            (root/"steps_2_model.safetensors").write_bytes(b"x")
            for mode in ("pixel","sparse","dense"):
                self.assertEqual(validate(cp,config(mode,2),deep=False),2)
            old = render("query_fixed","/tmp/home","original",2,g2=True)
            with self.assertRaisesRegex(ValueError,"custom_checkpoint_2"):
                validate(cp,old,deep=False)

    def test_temporal_sync(self):
        obs = Obs({key: torch.rand(1,3,224,224)*2-1 for key in SLOTS}, torch.zeros(1,32))
        pixel = torch.stack(list(obs.images.values()),1)[:,None].expand(-1,2,-1,-1,-1,-1)
        a, targets, params = preprocess_pair(obs,pixel,camera_order=CAMERAS)
        b, _, _ = preprocess_video(obs,pixel,camera_order=CAMERAS,params=params)
        dense = torch.randint(256,(1,50,3,3,224,224),dtype=torch.uint8)
        c, _, _ = preprocess_video(obs,dense,camera_order=CAMERAS,params=params)
        for i,k in enumerate(SLOTS):
            self.assertTrue(torch.equal(a.images[k],b.images[k]))
            self.assertTrue(torch.equal(a.images[k],c.images[k]))
            torch.testing.assert_close(a.images[k],targets[:,1,i])

    def test_decoders_and_reduction(self):
        class Teacher:
            def encode(self,images,valid,params):
                return torch.randn((1,*target_shape(mode)))
        for mode in ("pixel","sparse","dense"):
            frames=50 if mode=="dense" else 2
            decoder=ControlDecoder(16,mode)
            h=torch.randn(1,128,16,requires_grad=True)
            pred=decoder(h)
            self.assertEqual(pred.shape,(1,*target_shape(mode)))
            valid=torch.ones(1,frames,3,dtype=torch.bool)
            valid[0,0,1]=False
            images=torch.zeros(1,2,3,3,224,224) if mode=="pixel" else None
            teacher=None if mode=="pixel" else Teacher()
            out=control_terms(mode,pred,images,valid,teacher=teacher)
            self.assertEqual(out["future_count"].item(),5 if mode=="pixel" else 2)
            self.assertEqual(out["future_head_count"].sum(),out["future_count"])
            torch.testing.assert_close(out["future_head_sum"].sum(),out["future_sum"])
            if mode=="pixel":
                torch.testing.assert_close(out["future_sum"],pred.square().mean((-1,-2,-3))[valid].sum())
            loss=distributed_future_loss(out["future_sum"],out["future_count"],world_size=1,accumulation_steps=1)
            grad,grad_pred=torch.autograd.grad(loss,(h,pred),retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            for group in grad.chunk(2,dim=1):
                self.assertGreater(group.abs().sum(),0)
            self.assertEqual(grad_pred[0,0,1].abs().max(),0)
            empty=control_terms(mode,pred,images,torch.zeros_like(valid),teacher=teacher)
            self.assertEqual(empty["future_sum"].item(),0)
            empty["future_sum"].backward()
            self.assertEqual(h.grad.abs().max(),0)

    def test_video_tokens(self):
        self.assertEqual(target_shape("sparse"), (1,3,196,768))
        self.assertEqual(target_shape("dense"), (1,3,4900,768))

    @unittest.skipUnless(os.environ.get("VJEPA_WEIGHTS"),"Set VJEPA_WEIGHTS for frozen teacher test")
    def test_real_teacher(self):
        before=torch.random.get_rng_state()
        teacher=FrozenVideoTeacher(os.environ["VJEPA_WEIGHTS"],"cpu",1)
        self.assertEqual(teacher.model.tubelet_size,2)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertFalse(teacher.model.training)
        self.assertFalse(any(p.requires_grad for p in teacher.model.parameters()))
        for n,mode in ((2,"sparse"),(50,"dense")):
            images=torch.randint(256,(1,n,3,3,224,224),dtype=torch.uint8)
            if n==2:
                images=images.float()/127.5-1
            valid=torch.ones(1,n,3,dtype=torch.bool)
            valid[0,-1,1:]=False
            targets=teacher.encode(images,valid,None)
            self.assertEqual(targets.shape,(1,*target_shape(mode)))
            self.assertFalse(targets.requires_grad)
            self.assertTrue(torch.isfinite(targets).all())
            self.assertEqual(targets[0,0,2].abs().max(),0.)
            self.assertEqual(targets[0,0,1].abs().max(),0.)
            changed=images.clone()
            changed[0,-1,0] = 255-images[0,-1,0] if n==50 else -images[0,-1,0]
            shifted=teacher.encode(changed,valid,None)
            diff=(targets-shifted)[0,0,0].abs()
            response=diff.mean().item()
            self.assertGreater(response,0)
            print(mode,tuple(targets.shape),"last_frame_mae",response)
            if n==2:
                reverse=teacher.encode(images.flip(1),valid,None)
                delta=(targets[0,0,0]-reverse[0,0,0]).abs().mean().item()
                self.assertGreater(delta,0)
                print("two_frame_reversal_mae",delta)


if __name__=="__main__":
    unittest.main()
