"""Numeric and randomization paths are shared. Only the ZIP member prefix changes."""
import os
import zipfile
from pathlib import Path

import numpy as np
from . import ARMS, BATCH, SEED, require
from .images import unpack
from .plan import read
from .replay import location


def micro_seed(step0, rank, micro, world):
    require(world in (1,2,4,8) and 0 <= rank < world
            and 0 <= micro < 8//world and step0 >= 0, 'microbatch coordinate')
    slot = rank*(8//world)+micro
    return SEED + step0*8192 + (slot//4)*256 + slot%4


def sample_numeric(state, actions, lang, start, t, length):
    """Mirror the pinned EXP-011 Base layout. All 12 channels are absolute at the padded tail."""
    require(0 <= t < length,'bad sample time')
    k = start+t
    now = np.asarray(state[k,np.r_[7:14,0:7,14:16]],dtype='f4')
    window = np.minimum(np.arange(50)+t,length-1)+start
    cmd = actions[window][:,np.r_[5:12,0:5]].astype('f4')
    return dict(state=now,action=cmd,lang=lang,robot_tag='robocasa')


class Paired:
    def __init__(self, cache, arm):
        require(arm in ARMS,'unknown arm')
        self.cache, self.arm, self.owner = Path(cache), arm, None
        self.n = read(self.cache/'PLAN.json')['steps']*BATCH

    def __len__(self):
        return self.n

    def open(self):
        if self.owner == os.getpid():
            return
        def load(key):
            return np.load(self.cache/(key+'.npy'),allow_pickle=False,mmap_mode='r')
        self.rows = read(self.cache/'episodes.json')
        self.slots = load('slots')
        self.actions, self.states, self.lang = load('action'),load('state'),load('lang')
        self.text = read(self.cache/'text.json')
        self.owner = os.getpid()

    def __getitem__(self, idx):
        self.open()
        idx = int(idx)
        require(0 <= idx < self.n,'training index')
        i,t = map(int,self.slots[idx])
        row = self.rows[i]
        desc = self.text[int(self.lang[row['start']+t])]
        ex = sample_numeric(self.states,self.actions,desc,row['start'],t,row['length'])
        with zipfile.ZipFile(location(self.cache,i)) as z:
            ex['image'] = [unpack(z,self.arm,t,j) for j in range(3)]
        return dict(index=idx,example=ex)


class RankSlots:
    def __init__(self, start, stop, rank, world):
        require(world in (1,2,4,8) and 0 <= rank < world and 0 <= start <= stop, 'invalid shard')
        self.lo,self.hi,self.rank,self.n = start,stop,rank,BATCH//world

    def __iter__(self):
        for step in range(self.lo,self.hi):
            first = BATCH*step+self.rank*self.n
            yield from range(first,first+self.n)

    def __len__(self):
        return (self.hi-self.lo)*self.n


def loader(c, start, stop, rank):
    import torch
    from experiments.exp011_v1_human300.data import Collate
    from windows import worker_threads
    workers = c['data_workers']
    options = dict(sampler=RankSlots(start,stop,rank,c['world']),batch_size=8,
                   worker_init_fn=worker_threads,collate_fn=Collate(c),pin_memory=True,
                   generator=torch.Generator().manual_seed(c['seed']+rank),
                   num_workers=workers,drop_last=True)
    if workers:
        options.update(prefetch_factor=3,multiprocessing_context='spawn',persistent_workers=True)
    return torch.utils.data.DataLoader(Paired(c['cache'],c['codec_arm']),**options)
