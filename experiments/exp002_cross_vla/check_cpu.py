"""Exercise the public sample fixture, G2 masks, and action readout without a GPU."""
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/"runtimes/query_fixed"
PI=R/"playground/Code/openpi_robocasa365"
sys.path[:0]=[str(PI/"src"),str(PI/"packages/openpi-client/src"),
              str(R/"starVLA/dataloader/gr00t_lerobot"),str(Path(__file__).parent/"vendor/alpha")]
import torch
from human300 import HumanWindows, paired
from g2 import G2, change_images
from MLP_ActionHeader import L1RegressionActionHead
from smoke import verify_layout, sha
from torch.utils.data import default_collate


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    ds=HumanWindows()
    samples=[ds[k] for k in (0,2,3,4)]
    assert all(s["action_valid"].all() and s["valid"].all() for s in samples)
    b=default_collate(samples[:2])
    rgb, future=paired(b["frames"],b["state"],False)
    assert torch.equal(torch.from_numpy(rgb).permute(0,1,4,2,3),b["frames"][:,0])
    delta,both=change_images(future,b["valid"])
    assert both.all() and torch.equal(delta,.5*(future[:,1:]-future[:,:1]))
    print("FIXTURE",sha(b["frames"]),sha(b["actions"]))
    g=G2(32)
    from types import SimpleNamespace
    assert verify_layout(SimpleNamespace(g2=g))
    x=torch.randn(2,22,32)
    hidden,bias,_=g.join(x,torch.ones(2,22,dtype=torch.bool),None,6,16)
    y=torch.nn.functional.scaled_dot_product_attention(
        hidden[:,None],hidden[:,None],hidden[:,None],attn_mask=bias)[:,0]
    pred=L1RegressionActionHead(32,64,12,16).predict_action(y[:,-16:])
    assert pred.shape==b["actions"].shape
    loss=(pred-b["actions"]).abs().mean()
    dq=torch.autograd.grad(loss,(g.future_queries,g.change_queries))
    assert all(torch.isfinite(z).all() and z.norm()>0 for z in dq)
    print("CPU_OK",len(samples),[float(z.norm()) for z in dq])


if __name__=="__main__":
    os.chdir(os.environ["CROSS_HOME"])
    check()
