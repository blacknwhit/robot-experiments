"""H100 acceptance with real action gradients and isolated debug optimizer steps."""
import json
import math
from pathlib import Path
import random
import sys
import os
import time
import hashlib
import numpy as np
import torch
import transformers
from torch.utils.data import default_collate
from human300 import HumanWindows, paired
from g2 import make_teacher, change_images, future_loss_terms


def batch_at(dataset, indices):
    vals = default_collate([dataset[k] for k in indices])
    for field in ('frames','actions','action_valid','valid'):
        vals[field] = vals[field].cuda()
    return vals


def sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def peak(x, y):
    return float((x.float()-y.float()).abs().amax())


def norm(module):
    grad = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
    return torch.stack(grad).norm().item() if grad else 0.


def verify_layout(m):
    b = m.g2.future_queries
    x = b.new_zeros(2,22,b.shape[-1])
    valid = x.new_ones(2,22,dtype=torch.bool)
    valid[1,:2]=False
    pos = torch.arange(22,device=x.device).expand(3,2,-1)
    _, bias, rope = m.g2.join(x,valid,pos,6,16)
    on = bias[:,0].eq(0)
    assert not on[1,:,:2].any()
    assert not on[:,:6,6:].any() and not on[:,6:134,134:].any()
    assert not on[:,6:70,70:134].any() and not on[:,70:134,6:70].any()
    assert on[:,6:70,6:70].all() and on[:,70:134,70:134].all()
    assert on[:,134:,6:134].all()
    assert torch.equal(rope[0,0],torch.cat([torch.arange(70),torch.arange(86,150),
                                         torch.arange(70,86)]).to(x.device))
    return True


def check_targets(teacher, batch):
    _,future = paired(batch['frames'],batch['state'],False)
    valid=batch['valid'].clone()
    delta,both=change_images(future,valid)
    assert torch.equal(delta,(future[:,1:2]-future[:,:1])*.5)
    features=teacher.encode(torch.cat((future,delta),1),torch.cat((valid,both),1))
    assert features.shape[1:]==(3,3,256,1152) and features.norm()>0
    valid[0,1,1]=False
    delta,both=change_images(future,valid)
    assert not both[0,0,1] and delta[0,0,1].count_nonzero()==0
    pred=torch.ones_like(features[:,:1],requires_grad=True)
    num,count,_=future_loss_terms(pred,features[:,:1],torch.zeros_like(both))
    grad,=torch.autograd.grad(num,pred)
    assert grad.count_nonzero()==0 and count==0 and num==0
    return dict(target_sha256=sha(features),shape=list(features.shape),
                invalid_prediction_grad=grad.abs().max().item(),valid_pairs_one_missing=int(both.sum()))


def branches(model, batch):
    model.eval()
    obs, _ = paired(batch["frames"],batch["state"],False)
    base = (obs,batch["language"],batch["state"])
    a,d=model.g2.future_queries,model.g2.change_queries
    # Isolate the native action gradient. Neither decoder participates.
    with torch.autocast("cuda",dtype=torch.bfloat16):
        h,loss=model.native(*base,batch["actions"],batch["action_valid"])
    ga,gd=torch.autograd.grad(loss,(a,d))
    values=[float(t.float().norm()) for t in (ga,gd)]
    assert all(v>0 and math.isfinite(v) for v in values)
    out=dict(action_only_grad=values,hidden=list(h.shape))
    def blocked(*args):
        raise AssertionError("Inference called a training-only module")
    handles=[mod.register_forward_pre_hook(blocked) for mod in
             (model.g2.future_decoder,model.g2.change_decoder)]
    try:
        @torch.no_grad()
        def fixed():
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(831)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    return model.native(*base)
        z,y=fixed()
        assert list(y.shape)==[len(obs),16,12] and torch.isfinite(y).all()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(831)
            again=model.predict(*base)
        out.update(action_shape=list(y.shape),repeat_max=peak(again,y))
        assert out['repeat_max']==0
        for name,q,sl,other in [('appearance',a,slice(64),slice(64,None)),
                                ('change',d,slice(64,None),slice(64))]:
            orig=q.detach().clone()
            try:
                with torch.no_grad():
                    q.add_(.1*torch.randn_like(q))
                new,z_action=fixed()
            finally:
                with torch.no_grad():
                    q.copy_(orig)
            diag=dict(own=peak(new[:,sl],z[:,sl]),cross=peak(new[:,other],z[:,other]),
                      action=peak(z_action,y))
            print("INTERVENTION",name,diag)
            assert diag["cross"]==0 and diag["own"]>0 and diag["action"]>0
            out[name]=diag
    finally:
        for hdl in handles:
            hdl.remove()
    return out


def auxiliary_check(model, teacher, dataset):
    """Check each gradient separately at full auxiliary weight without optimizing."""
    batch=batch_at(dataset,[0])
    params=(model.g2.future_queries,model.g2.change_queries)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        r=model(batch,teacher,1000)
    assert torch.allclose(r['loss'],r['action']+.1*r['appearance']+.05*r['change'])
    matrix=[]
    for index,name in enumerate(("appearance","change")):
        da,dd=torch.autograd.grad(r[name],params,retain_graph=index==0)
        row=[g.float().norm().item() for g in (da,dd)]
        assert row[index]>0 and math.isfinite(row[index]) and row[1-index]==0,row
        matrix.append(row)
    # Exercise the true end of a demonstration. The action loss remains valid.
    import pyarrow.parquet as pq
    e,_=dataset.windows[0]
    last=pq.ParquetFile(dataset.root/f"{e}_numeric.parquet").metadata.num_rows-1
    tail=HumanWindows()
    tail.windows=[[e,last]]
    batch=batch_at(tail,[0])
    assert batch['action_valid'].sum()==1 and not batch['valid'].any()
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        tail_loss=model(batch,teacher,1000)
    assert tail_loss['loss'].isfinite() and tail_loss['action']==tail_loss['loss']
    assert tail_loss['change']==tail_loss['appearance']==0
    return dict(aux_to_queries=matrix,tail=[e,last],tail_total=float(tail_loss["loss"]),
                tail_action=float(tail_loss["action"]),tail_valid=tail_loss['count'].tolist())


def main(arm):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    data=HumanWindows()
    b=batch_at(data,[0,2])
    if arm=="alpha":
        from alpha import Alpha
        model=Alpha()
    else:
        from n1 import N15
        model=N15()
    model.cuda().float()
    trainable=[p for p in model.parameters() if p.requires_grad]
    report=dict(arm=arm,torch=torch.__version__,transformers=transformers.__version__,
                cudnn=torch.backends.cudnn.version(),
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__).resolve().parent / name for name in
                                   ["alpha.py","n1.py","g2.py","human300.py","smoke.py","run.sh"])},
                gpu=torch.cuda.get_device_name(),trainable=sum(p.numel() for p in trainable),
                layout=verify_layout(model),windows=b['window'].tolist(),
                action_sha256=sha(b['actions']),images_sha256=sha(b['frames']))
    report["branches"]=branches(model,b)
    print("BRANCHES",report["branches"])
    teacher=make_teacher()
    report["teacher"]=teacher.identity
    report["targets"]=check_targets(teacher,b)
    print("TARGETS",report["targets"])
    report["aux_check"]=auxiliary_check(model,teacher,data)
    print("AUX",report["aux_check"])
    assert not any(p.requires_grad for p in teacher.model.parameters())
    model.train()
    opt=torch.optim.AdamW(trainable,lr=1e-5,fused=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    steps=[]
    for step, idx in enumerate([0,2,3,4]):
        opt.zero_grad(set_to_none=True)
        batch=batch_at(data,[idx])
        torch.cuda.synchronize()
        start=time.monotonic()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result=model(batch,teacher,step)
        assert result['count'].tolist()==[6,3]
        result["loss"].backward()
        grads=dict(future_query=model.g2.future_queries.grad.norm().item(),
                   change_query=model.g2.change_queries.grad.norm().item(),
                   appearance=norm(model.g2.future_decoder),change=norm(model.g2.change_decoder),
                   action_head=norm(model.readout))
        if step:
            assert min(grads.values())>0,grads
        else:
            assert grads['appearance']==grads['change']==0
        assert not any(p.grad is not None for p in teacher.model.parameters())
        g=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        before=[q.detach().clone() for q in (model.g2.future_queries,model.g2.change_queries)]
        opt.step()
        torch.cuda.synchronize()
        updates=[peak(x,y) for x,y in zip(before,[model.g2.future_queries,model.g2.change_queries])]
        assert min(updates)>0
        row=dict(step=step+1,window=batch["window"][0].tolist(),seconds=time.monotonic()-start,
                 gradients=grads,preclip=g.item(),weights=[step*.0001,step*.00005],
                 query_update_max=updates,**{k:v.item() for k,v in result.items() if k!='count'})
        assert all(math.isfinite(row[k]) for k in ("action","appearance","change","loss"))
        steps.append(row)
        print("UPDATE",json.dumps(row))
    report.update(debug_steps=steps,formal_updates=0,allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                  reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    opt.zero_grad(set_to_none=True)
    model.eval()
    def fail(*_):
        raise AssertionError("Teacher invoked during inference")
    teacher.model.register_forward_pre_hook(fail)
    frames, _=paired(b["frames"],b["state"],False)
    y=model.predict(frames,b["language"],b["state"])
    assert y.shape==(2,16,12) and torch.isfinite(y).all()
    report.update(post_update_shape=list(y.shape),post_update_rms=float(y.float().square().mean().sqrt()),
                  accepted=True)
    report["teacher"].pop("teacher_checkpoint",None)
    out=Path(os.environ["CROSS_RESULTS"])/(arm+"_smoke.json")
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("ACCEPTED",arm,report['allocated_GiB'],report['reserved_GiB'])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without python -O so smoke assertions are active")
    main(sys.argv[-1])
