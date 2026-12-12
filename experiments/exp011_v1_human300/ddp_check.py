"""Small CPU/Gloo topology test. Not a benchmark of GPU throughput or NCCL."""
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from .config import RECIPE
from experiments.c3_action.data import RankIndices
from rk_checkpoint import save, select, load, leaf_hash, rng_state

WORLD = 8


def process(rank, root, replay):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root/('init2' if replay else 'init1')).as_uri(),
                            world_size=WORLD, rank=rank)
    random.seed(42+rank)
    np.random.seed(42+rank)
    torch.manual_seed(42+rank)
    model = torch.nn.Linear(1,1,bias=False).double()
    ddp = DistributedDataParallel(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-5)
    c = dict(RECIPE, stats_sha256='test', code_sha256='test')
    for step in (0, 1):
        if not step and replay:
            path, marker = select(root/'ck','tiny',WORLD,True)
            saved = load(path,marker,model,opt,rank)
            if saved['next_sample']!=64 or len(marker['files'])!=10:
                raise RuntimeError('Wrong cursor or RNG count')
            continue
        positions = list(RankIndices(step,step+1,rank,WORLD))
        x = torch.tensor(positions,dtype=torch.double).view(-1,1)/128.
        target = torch.randn_like(x) + random.random() + np.random.rand()
        valid = torch.arange(8).view(-1,1)<=rank
        den = valid.sum()
        pending = dist.all_reduce(den,async_op=True)
        y = ddp(x)
        tr = ((y-target).square()*valid).sum()
        pending.wait()
        value = y.square().mean() + .1*WORLD*tr/den
        value.backward()
        entries = [None]*WORLD
        dist.all_gather_object(entries, (positions,x,target,valid))
        if [i for e in entries for i in e[0]]!=list(range(64*step,64*(step+1))):
            raise RuntimeError('Invalid sample slots')
        X,T,V = [torch.cat([e[i] for e in entries]) for i in (1,2,3)]
        w = model.weight.detach().clone().requires_grad_()
        pred = X @ w.T
        expected = pred.square().mean() + .1*(pred-T).square()[V].mean()
        expected.backward()
        torch.testing.assert_close(w.grad,model.weight.grad,atol=1e-12,rtol=0.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if not step:
            save(root/'ck',model,opt,dict(step=1,next_sample=64,global_batch=64,lrs=[2.5e-5]),c,'tiny',rank,WORLD)
    end = leaf_hash([model.state_dict(),opt.state_dict(),rng_state(),128])
    file = root/f'ref{rank}'
    if not replay:
        file.write_text(end)
    elif end!=file.read_text():
        raise RuntimeError(f'Rank {rank} cold resume differs')
    dist.destroy_process_group()


if __name__=='__main__':
    if torch.cuda.is_available():
        raise SystemExit('Use CUDA_VISIBLE_DEVICES="" for this CPU-only check')
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)
        for replay in (False, True):
            if replay:
                (path/'ck/step_0000002').mkdir()
            mp.start_processes(process,args=(path,replay),nprocs=WORLD,start_method='fork')
        print(json.dumps(dict(backend='gloo',world=WORLD,batch=64,global_gradient_atol=1e-12,
                              equal_resume_ranks=8,unsealed_step_skipped=True,cursor=128)))
