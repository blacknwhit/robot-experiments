"""No weights, GPUs, source episodes or credentials required."""
import copy
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from collections import Counter

import numpy as np
from experiments.exp014_codec_pair import (HERE, ROOT, BATCH, STEPS, SMOKE_STEPS,
                                          SLOT_ID, SOURCE_ID)
from experiments.exp014_codec_pair.data import RankSlots, micro_seed, sample_numeric
from experiments.exp014_codec_pair.images import encode, long_input, unpack
from experiments.exp014_codec_pair.replay import assign, validate as validate_zip
from experiments.exp014_codec_pair.panel import (PANEL_ID, PILOT, CELLS, panel,
                                                validate, estimate, summarize, assign as eval_shards)
from experiments.exp014_codec_pair.evaluate import preview, execute
from experiments.exp014_codec_pair.source import names


class Pair(unittest.TestCase):
    def test_numeric_layout_no_crossing(self):
        a=np.arange(112,dtype='f4').reshape(7,16)
        b=np.arange(84,dtype='f4').reshape(7,12)
        ex=sample_numeric(a,b,'go',1,2,4)
        np.testing.assert_array_equal(ex['state'],np.r_[a[3,7:14],a[3,:7],a[3,14:]])
        self.assertEqual(ex['action'].shape,(50,12))
        np.testing.assert_array_equal(ex['action'][0],np.r_[b[3,5:],b[3,:5]])
        np.testing.assert_array_equal(ex['action'][1:],np.tile(np.r_[b[4,5:],b[4,:5]],(49,1)))
        with self.assertRaises(ValueError):
            sample_numeric(a,b,'go',1,4,4)

    def test_rank_slots_and_logical_draws(self):
        self.assertEqual(STEPS*BATCH,1920000)
        for w in (1,2,4):
            for first in (0,5,499,500,29999):
                ranks=[RankSlots(first,first+1,r,w)for r in range(w)]
                self.assertEqual([i for slot in ranks for i in slot],list(range(first*64,(first+1)*64)))
                seeds=[micro_seed(first,r,m,w)for r in range(w)for m in range(8//w)]
                self.assertEqual(seeds,[42+first*8192+x for x in [0,1,2,3,256,257,258,259]])
            self.assertEqual(sum(len(RankSlots(0,STEPS,k,w))for k in range(w)),STEPS*64)
        with self.assertRaises(ValueError):
            micro_seed(2,4,0,4)

    def test_panel(self):
        rows=panel()
        self.assertEqual(len(rows),1000)
        self.assertEqual(len({r['policy_noise_start'] for r in rows}),1000)
        for task in {r['task']for r in rows}:
            for i in range(4):
                self.assertEqual(Counter(r['run_order'][i]for r in rows if r['task']==task),
                                 dict.fromkeys(CELLS,5))
        self.assertEqual(len({r['case_id']for g in eval_shards(16)for r in g}),1000)
        self.assertNotIn(PILOT['scene_seed'],[r['scene_seed']for r in rows])

    def test_schedule_and_sources(self):
        rows=[dict(row=i,n_keep=i+1,length=30+i)for i in range(64)]
        self.assertEqual(sorted(x for group in assign(rows,7)for x in group),list(range(64)))
        self.assertEqual(len(names(dict(source_prefix='pretrain/atomic/example',source_episode_index=0))),3)
        with self.assertRaises(ValueError):
            names(dict(source_prefix='pretrain/../x',source_episode_index=0))

    def test_primary_interaction_signed(self):
        z=np.zeros((50,20,4))
        z[:,:6,0]=z[:,:7,1]=z[:,:4,2]=z[:,:7,3]=1
        a=estimate(z)
        self.assertEqual(a['estimate_ci95_pp']['interaction'],[10,10,10])
        self.assertEqual(a['higher_equal_lower'],[50,0,0])
        self.assertEqual(estimate(z[:,:,[2,3,0,1]])['estimate_ci95_pp']['interaction'],[-10,-10,-10])
        with self.assertRaises(ValueError):
            estimate(z[:-1])
        z[0,0,0]=2
        with self.assertRaises(ValueError):
            estimate(z)

    @staticmethod
    def fixture(case, smoke):
        rows={}
        cmd={k:np.ones((5,12))*.1 for k in CELLS}
        initial={k:k.lower()*64 for k in CELLS}
        for k,(a,m) in CELLS.items():
            rows[k]=dict(key=k,arm=a,mode=m,state_hash='1'*64,raw0_hash='2'*64,native_hash='2'*64,
                         actions_hash='4'*64,steps=15,requests=3,renderer={'backend':'egl'},success=not smoke,
                         first_action=initial[k],initial_predictions=initial.copy() if k in 'AC' else {},
                         shadow=[preview(cmd,i)for i in range(3)] if k in 'AC' else [],
                         seed=case['scene_seed'],noise=case['policy_noise_start'])
        return dict(case=case,results=rows,complete=True,step=SMOKE_STEPS if smoke else STEPS,panel=PANEL_ID,
                    code_id='5'*64,models={'U':'6'*64,'C':'7'*64},smoke=smoke)

    def test_panel_collects_every_scene_and_rejects_model_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            cases=panel()
            def save(r):
                (folder/(r['case']['case_id']+'.json')).write_text(json.dumps(r),encoding='utf8')
            for case in cases:
                save(self.fixture(case,False))
            block=summarize(folder)
            self.assertEqual(block['successes'],dict.fromkeys(CELLS,1000))
            self.assertEqual(block['estimate_ci95_pp']['interaction'],[0.,0.,0.])
            self.assertEqual(block['shadow']['A_11_25']['scenes'],1000)
            mixed=self.fixture(cases[1],False)
            mixed['models']['U']='9'*64
            save(mixed)
            with self.assertRaises(ValueError):
                summarize(folder)
            (folder/(cases[0]['case_id']+'.json')).unlink()
            with self.assertRaises(FileNotFoundError):
                summarize(folder)

    def test_fail_closed_receipts(self):
        record=self.fixture(PILOT,True)
        validate(record,PILOT,smoke=True)
        moved=copy.deepcopy(record)
        moved['results']['A']['native_hash']='8'*64
        with self.assertRaises(ValueError):
            validate(moved,PILOT,smoke=True)
        wrong=copy.deepcopy(record)
        wrong['results']['C']['initial_predictions']['B']='0'*64
        with self.assertRaises(ValueError):
            validate(wrong,PILOT,smoke=True)
        with self.assertRaises(ValueError):
            validate(record,PILOT)
        for key,bad in [('steps',10),('arm','U'),('state_hash','9'*64),('success',1),('mode','raw')]:
            block=copy.deepcopy(record)
            block['results']['D'][key]=bad
            with self.assertRaises(ValueError):
                validate(block,PILOT,smoke=True)
        del record['results']['B']
        with self.assertRaises(ValueError):
            validate(record,PILOT,smoke=True)

    def test_causal_history_and_execution_after_step_50(self):
        # A transport double checks the paths that do not run in the 15-step smoke.
        case=dict(PILOT,horizon=55,run_order='CDAB')
        frames=[]
        for t in range(55):
            frame=np.zeros((3,256,256,3),dtype=np.uint8)
            frame[:,0,0,0]=t
            frame[:,1,1,1]=255
            frames.append(frame.tobytes())
        def events():
            for i,key in enumerate(case['run_order']):
                yield ('reset',key,'1'*64,'close',dict(backend='egl'))
                for n in range(11):
                    step=n*5
                    block=[frames[i]] if n==0 else frames[step-4:step+1]
                    if n==10 and key in 'AC':
                        block=block[-1:]
                    yield ('request',key,n,step,block,np.zeros(16,dtype='<f4').tobytes())
                yield ('done',key,55,11,False)
            yield ('closed',)
        class Connection:
            def __init__(self):
                self.messages=events()
                self.sent=[]
            def poll(self,timeout):
                return True
            def recv(self):
                return next(self.messages)
            def send_bytes(self,data):
                self.sent.append(np.frombuffer(data,'<f4').reshape(5,12)[0,0])
        calls=[]
        def long(history):
            a=[int(x[0,0,0,0]) for x in history]
            self.assertEqual(a,list(range(max(0,a[-1]-10),a[-1]+1)))
            rgb=history[-1].copy()
            rgb[:,0,0,0]+=60
            return rgb
        class Policy:
            def __init__(self,offset):
                self.offset=offset
            def predict(self,req,state):
                assert req.seed==case['policy_noise_start']+req.replan
                calls.append(req.seed)
                return np.full((50,12),int(req.images[0][0,0,0])+self.offset,dtype='f4')
        pipe=Connection()
        with patch.object(sys,'path',[str(ROOT/'scripts'),*sys.path]), \
             patch('experiments.exp014_codec_pair.evaluate.long_input',long), \
             contextlib.redirect_stdout(io.StringIO()):
            output=execute(pipe,case,{'U':Policy(0),'C':Policy(120)},False)
        self.assertEqual(len(calls),44+60)
        self.assertEqual(pipe.sent,[x+t*5 for x in [120,180,0,60] for t in range(11)])
        self.assertEqual([len(output[k]['shadow']) for k in 'ABCD'],[10,0,10,0])
        self.assertEqual(len({r['native_hash'] for r in output.values()}),4)
        self.assertEqual(len({r['raw0_hash'] for r in output.values()}),1)
        self.assertEqual(output['A']['initial_predictions'],{k:v['first_action'] for k,v in output.items()})

    @unittest.skipUnless(importlib.util.find_spec('av') and importlib.util.find_spec('PIL'),
                         'PyAV and Pillow are only needed for the codec test')
    def test_roundtrip_and_long(self):
        x=np.random.default_rng(42).integers(0,256,size=(3,256,256,3),dtype=np.uint8)
        frames=[np.roll(x,i,axis=1)for i in range(13)]
        with tempfile.TemporaryDirectory()as d:
            row=dict(length=13,n_keep=4)
            ctx=dict(error=0.,renderer='H100-test',mujoco='3.3.1',source=dict(a=1,b=2,c=3),plan='p')
            p=Path(d)/'pair.zip'
            keep=[0,1,6,12]
            encode(frames,row,keep,p,ctx)
            validate_zip(p,row,keep,'p')
            with zipfile.ZipFile(p)as z:
                for t in keep:
                    for k in range(3):
                        np.testing.assert_array_equal(unpack(z,'U',t,k),frames[t][k])
                        self.assertFalse(np.array_equal(unpack(z,'C',t,k),frames[t][k]))
            with self.assertRaises(ValueError):
                encode(frames,row,keep,p,ctx)
            with self.assertRaises(ValueError):
                encode(frames[:-1],row,keep,p.with_name('short.zip'),ctx)
            self.assertFalse(p.with_name('short.zip').exists())
        np.testing.assert_array_equal(long_input(frames[:11]),long_input(frames[:11]))
        with self.assertRaises(ValueError):
            long_input(frames)

    def test_release_files(self):
        lines=(HERE/'SHA256SUMS').read_text(encoding='utf8').splitlines()
        entries={p:h for h,p in (line.split('  ',1)for line in lines)}
        self.assertEqual(len(lines),len(entries))
        for p in [Path(__file__).resolve(),*HERE.iterdir()]:
            if p.is_file() and p.name!='SHA256SUMS':
                self.assertIn(p.relative_to(ROOT).as_posix(),entries)
        for rel,digest in entries.items():
            self.assertEqual(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest(),digest,rel)
        d=json.loads((HERE/'validation.json').read_bytes())
        self.assertEqual(d['full_index']['source'],SOURCE_ID)
        self.assertEqual(d['full_index']['slots_sha256'],SLOT_ID)
        self.assertTrue(d['smoke']['accepted'])
        self.assertEqual(d['formal_updates'],0)
        self.assertEqual(d['formal_episodes'],0)
        for arm in 'UC':
            res=d['smoke']['results'][arm]
            self.assertEqual(res['step'],10)
            self.assertEqual(res['native_signature_keys'],813)
            self.assertEqual(res['equal_updates'],list(range(6,11)))
            self.assertEqual(res['restored_step'],5)
            self.assertGreater(res['equal_leaves'],5000)
            cmp=d['pilot']['graph']['graph_action_chunks'][arm]
            self.assertEqual(cmp['requests'],cmp['equal'])
            self.assertGreater(cmp['equal'],0)
        if importlib.util.find_spec('fcntl'):
            from experiments.exp014_codec_pair.train import code_id
            self.assertEqual(code_id(),d['smoke']['code'])


if __name__=='__main__':
    unittest.main()
