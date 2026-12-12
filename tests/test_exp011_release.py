"""Portable release and numerical invariants. CPU only, no data or model downloads."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
X = ROOT/'experiments/exp011_v1_human300'


class Human300Test(unittest.TestCase):
    def test_scoped_release(self):
        lines = (X/'SHA256SUMS').read_text(encoding='utf8').splitlines()
        entries = {p:h for h,p in (line.split('  ',1) for line in lines)}
        self.assertEqual(len(lines),len(entries))
        self.assertIn("experiments/exp011_v1_human300/training_code.sha256",entries)
        for folder in (X, ROOT/'runtimes/vlm_traj_v1'):
            for p in folder.rglob('*'):
                if p.suffix in ('.py','.json','.sh','.md'):
                    self.assertIn(p.relative_to(ROOT).as_posix(),entries)
        for p,h in entries.items():
            f=(ROOT/p).resolve()
            self.assertTrue(f.is_relative_to(ROOT))
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(),h,p)

    def test_contract_in_clean_interpreter(self):
        # Keep the import paths used by historical experiment scripts isolated.
        subprocess.run([sys.executable,'-B','-c',"""
from experiments.exp011_v1_human300.preflight import RECIPE, code_hash, verify_stats, STATS, CODE_ID
import json
stats=json.loads(STATS.read_bytes())
verify_stats(stats['selected_rows_sha256'])
assert code_hash()==CODE_ID
assert RECIPE['steps']==70000 and RECIPE['schedule_steps']==100000
assert RECIPE['steps']%RECIPE['milestone_steps']==0
assert RECIPE['global_batch']==8*RECIPE['micro_batch']==64
assert stats['frames']==27815381 and stats['tasks']==300
assert stats['base_active_start_counts'][0]==0
assert stats['control_plus_one']==5543029
"""],cwd=ROOT,check=True)

    def test_launch_does_not_scan_sources_or_read_weights(self):
        subprocess.run([sys.executable,'-B','-c',"""
from pathlib import Path
import json, tempfile
from unittest.mock import patch
from experiments.exp011_v1_human300.config import configure
from contract import DEFAULTS
with tempfile.TemporaryDirectory() as tmp:
    home=Path(tmp)/'H'
    for key in ('base_checkpoint','tokenizer','norm_stats'):
        p=home/DEFAULTS[key]
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(b'fixture')
    run=Path(tmp)/'outputs'
    def no_hash(*a,**k):
        raise AssertionError('Unexpected hashing while preparing the launch')
    with patch('hashlib.sha256',no_hash), patch('hashlib.file_digest',no_hash):
        for gpus,smoke in ((8,False),(8,True),(2,True),(1,True)):
            name=f'run-{gpus}-{int(smoke)}'
            path=configure(home,run,name,'v1',smoke,None,gpus)
            c=json.loads(path.read_bytes())
            assert c['micro_batch']==8 and c['accumulation']*gpus==8
            assert configure(home,run,name,'v1',smoke,None,gpus)==path
        try:
            configure(home,run,'bad','base',False,None,2)
        except ValueError:
            pass
        else:
            raise AssertionError('Dual GPU mode must stay smoke-only')
"""],cwd=ROOT,check=True)

    def test_geometry_and_masks(self):
        from unittest.mock import patch
        with patch.object(sys,'path',[str(ROOT/'runtimes'),*sys.path]):
            from vlm_traj_v1.kinematics import window_targets, encode_state_window
        s=np.zeros((51,16),dtype=np.float64)
        s[:,6]=s[:,13]=1.
        s[:,7]=.4
        s[:,0]=np.arange(len(s))*.01
        # Constant local gripper, translating and turning base.
        s[5,5:7]=np.sqrt(.5)
        targets,valid=window_targets(s,[0,50])
        np.testing.assert_allclose(targets[0,1:,:12],0,atol=1e-7)
        np.testing.assert_allclose(targets[0,5,12:],[.05,0,-.45,.5],atol=1e-7)
        np.testing.assert_allclose(targets[0,0,:3]+targets[0,0,3:6],0,atol=1e-7)
        self.assertEqual(valid.sum(axis=(1,2)).tolist(),[140,12])
        s[5,8]=.03
        scale=np.asarray(json.loads((X/'stats_v1_300.json').read_bytes())['scale'],dtype=np.float32)
        for start in (0,1,42,50):
            expected,keep=window_targets(s,[start])
            normalized,mask=encode_state_window(s[start:],scale)
            np.testing.assert_array_equal(keep[0],mask)
            np.testing.assert_allclose(normalized*scale,expected[0],rtol=0,atol=1e-6)
            self.assertTrue((normalized[~mask]==0).all())
        # Match the offline oracle exactly, including truncated windows.
        states=np.random.default_rng(42).normal(size=(51,16)).astype('f4')
        labels,valid=window_targets(states)
        for start in range(len(states)):
            v,m=encode_state_window(states[start:],scale)
            np.testing.assert_array_equal(valid[start],m)
            np.testing.assert_array_equal(labels[start]/scale,v)

    def test_packed_action_isolation(self):
        import torch
        from unittest.mock import patch
        with patch.object(sys,'path',[str(ROOT/'runtimes'),*sys.path]):
            from vlm_traj_v1.packed_attention import eager_layout, packing_indices
        pad=np.array([[1,1,0,1],[1,0,0,0]],dtype=bool)
        mask,positions=eager_layout(torch.from_numpy(pad),True)
        self.assertFalse(mask[:,13:,4:13].any())
        self.assertFalse(mask[:,4:13,13:].any())
        self.assertFalse(mask[:,:4,4:].any())
        self.assertTrue(mask[:,13:,13:].all())
        p=packing_indices(pad,True)
        base=packing_indices(pad,False)
        self.assertTrue(torch.equal(p['positions'][:-18],base['positions']))
        self.assertTrue(torch.equal(p['positions'][4:104],positions[:,13:].flatten()))
        # KV gathers use three independent copies. No query id can feed an action.
        total=len(p['positions'])
        for b,n in enumerate(pad.sum(1)):
            begin,end=p['kv_cu'][2+b:4+b].tolist()
            kv=(p['kv_indices'][begin:end]-total).tolist()
            start=int(pad[:b].sum())
            self.assertEqual(kv,list(range(start,start+n))+list(range(4+50*b,54+50*b)))


if __name__=='__main__':
    unittest.main()
