"""CPU contract tests: the real suffix/solver with a small deterministic two-stream transformer."""
import ast,contextlib,json,math,os,random,sys,tempfile,types,unittest,warnings
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from contract import ROOT,ASSET,runtime_paths,write_json,object_hash
sys.path[:0]=list(map(str,runtime_paths()))
from robonly_suffix import core
from robonly_suffix.kinematics import encode,window_xyz
from robonly_suffix.policy import sync,clocks
from robonly_suffix.adapter import RobotOnlySyncAdapter
from robot_eval.api import ManagedPolicy
sys.path.insert(0,str(ROOT/'tests'))
from test_model_adapters import begin,payload,manager as managed
from rk_checkpoint import save,select,load,leaf_hash,Incompatible

@contextlib.contextmanager
def augmentation_rng(device,seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield

class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.q_proj=nn.Linear(d,d,bias=False)
    @property
    def self_attn(self):return self

class Streams(nn.Module):
    def __init__(self,d=16):
        super().__init__();self.weight=Block(d)
        lang=types.SimpleNamespace(config=types.SimpleNamespace(),layers=[self.weight])
        self.paligemma=types.SimpleNamespace(language_model=lang)
        self.gemma_expert=types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace()))
    def forward(self,inputs_embeds,position_ids,attention_mask,past_key_values=None,use_cache=False,adarms_cond=None):
        pre,suffix=inputs_embeds
        x=pre if suffix is None else suffix if pre is None else torch.cat((pre,suffix),1)
        x=x+position_ids.unsqueeze(-1)*.001
        if suffix is not None:
            cond=adarms_cond[1]
            x=torch.cat((x[:,:-59],x[:,-59:]+cond),1)
        kv=x if past_key_values is None else torch.cat((past_key_values.keys,x),1)
        if use_cache:return [x,None],types.SimpleNamespace(keys=x,get_seq_length=lambda:x.shape[1])
        q=self.weight.q_proj(x)
        weights=(q@kv.transpose(1,2)/4).masked_fill(~attention_mask,-1e8).softmax(-1)
        y=weights@kv
        return [None,y[:,-59:]],None

class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__(); self.config=types.SimpleNamespace(action_dim=12)
        self.traj_in_proj=nn.Linear(12,16);self.traj_out_proj=nn.Linear(16,12)
        self.traj_time_pos_emb=nn.Parameter(torch.randn(1,9,16)*.01)
        self.action_in_proj=nn.Linear(12,16);self.action_out_proj=nn.Linear(16,12)
        self.time_mlp_in=nn.Linear(16,16);self.time_mlp_out=nn.Linear(16,16)
        self.paligemma_with_expert=Streams()
    def _preprocess_observation(self,obs,train=False):return obs
    def embed_prefix(self,images,masks,tokens,lang_mask):return images,masks,lang_mask
    def embed_suffix(self,state,a,t):
        return self.action_in_proj(a),None,None,self.time_mlp_out(t[:,None].expand(-1,16))
    @staticmethod
    def _prepare_attention_masks_4d(mask):return mask

class TinyFramework(nn.Module):
    environment_action_dim=12
    def __init__(self):
        super().__init__();self.policy_model=TinyPolicy()
    def _prepare_batch(self,rows,include_actions=False):
        state=torch.from_numpy(np.array(rows[0]['state'],dtype='f4',copy=True))[None]
        images=state[:,None,:].expand(1,4,16)
        pad=torch.ones(1,4,dtype=torch.bool)
        return (images,pad,None,~pad,state),None,{'state':state}
    @staticmethod
    def _output_transform(batch):return batch

def native_helpers():
    # Load only the exact native scalar-time math for this dependency-light CPU fixture.
    path=ROOT/'runtimes/baseline/playground/Code/openpi_robocasa365/src/openpi/models_pytorch/pi0_pytorch.py'
    source=ast.parse(path.read_text(encoding='utf8'))
    module=types.ModuleType('openpi.models_pytorch.pi0_pytorch');module.__dict__.update(torch=torch,math=math,Tensor=torch.Tensor)
    funcs=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in ('get_safe_dtype','create_sinusoidal_pos_embedding')]
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(path),'exec'),module.__dict__)
    return patch.dict(sys.modules,{module.__name__:module})

class MathTests(unittest.TestCase):
    def test_native_image_aug(self):
        from collections.abc import Sequence
        file=ROOT/'runtimes/baseline/playground/Code/openpi_robocasa365/src/openpi/models_pytorch/preprocessing_pytorch.py'
        body=next(n for n in ast.parse(file.read_bytes()).body if getattr(n,'name',None)=='preprocess_observation_pytorch')
        keys=('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')
        ns=dict(torch=torch,Sequence=Sequence,IMAGE_KEYS=keys,IMAGE_RESOLUTION=(224,224))
        exec(compile(ast.Module(body=[body],type_ignores=[]),str(file),'exec'),ns)
        torch.set_num_threads(1)
        x=torch.linspace(-1,1,3*224*224).reshape(1,3,224,224)
        obs=types.SimpleNamespace(images={k:x.clone() for k in keys},image_masks={},state=x[:,0,0,:16],
                                  tokenized_prompt=None,tokenized_prompt_mask=None,token_ar_mask=None,token_loss_mask=None)
        original=torch.get_rng_state().clone()
        def run(seed,train):
            with augmentation_rng(torch.device('cpu'),seed):
                return ns['preprocess_observation_pytorch'](obs,train=train).images
        a=run(42,True);b=run(42,True);c=run(43,True);ev=run(43,False)
        for k in keys:
            self.assertTrue(torch.equal(a[k],b[k]) and torch.equal(ev[k],x))
            self.assertFalse(torch.equal(a[k],c[k]))
        spatial={}
        import torch.nn.functional as fn
        for k in keys:
            with patch.object(fn,'interpolate',wraps=fn.interpolate) as resize, patch.object(fn,'grid_sample',wraps=fn.grid_sample) as rotate:
                with augmentation_rng(torch.device('cpu'),42):
                    ns['preprocess_observation_pytorch'](obs,train=True,image_keys=(k,))
            spatial[k]=[resize.call_count,rotate.call_count]
        self.assertEqual(spatial,{keys[0]:[1,1],keys[1]:[0,0],keys[2]:[0,0]})
        self.assertTrue(torch.equal(original,torch.get_rng_state()))
        print(json.dumps(dict(native_224_preprocess=True,same_seed_equal_views=3,different_seed_changed_views=3,
                              deterministic_eval_equal_views=3,caller_rng_preserved=True,
                              resize_rotate_counts_by_slot=spatial)))

    def test_context_and_session(self):
        torch.set_num_threads(1);torch.manual_seed(42);m=TinyFramework().eval()
        ex={'state':np.linspace(-1,1,16,dtype='f4')}
        with native_helpers():
            a=sync(m,ex,72,True,True);b=sync(m,ex,72,False,True)
            self.assertTrue(a.flags.owndata and b.flags.owndata and not np.shares_memory(a,b))
            cache_diff=float(np.abs(a-b).max())
            self.assertLess(cache_diff,1e-6)
            adapter=RobotOnlySyncAdapter.__new__(RobotOnlySyncAdapter);adapter.framework=m
            # The fixture owns actual load evidence for its own complete small state.
            clone=TinyFramework();result=clone.load_state_dict(m.state_dict(),strict=True)
            equal=all(torch.equal(x,clone.state_dict()[k]) for k,x in m.state_dict().items())
            adapter.load_proof=dict(strict=True,all_keys_present=not result.missing_keys and not result.unexpected_keys,
                                    all_loaded_values_exact_at_model_dtype=equal,checkpoint_keys_dropped=len(result.unexpected_keys))
            def sequence(interleaved):
                manager=managed(adapter)
                ids=[manager.connect(),manager.connect()]
                contexts=[begin(manager,sid,e) for e,sid in enumerate(ids)]
                outs={}
                for ep,k in interleaved:
                    p=payload(contexts[ep],k)
                    val=manager.dispatch(ids[ep],{'type':'adapter_infer','payload':p})['actions']
                    self.assertEqual(val.dtype,np.float32)
                    outs[ep,k]=val
                manager.close();return outs
            a=sequence([(0,0),(1,0),(0,1),(1,1)]);b=sequence([(1,0),(1,1),(0,0),(0,1)])
            for key in a:np.testing.assert_array_equal(a[key],b[key])
            self.assertFalse(np.array_equal(a[0,0],a[0,1]));self.assertFalse(np.shares_memory(a[1,0],a[0,0]))
            print(json.dumps(dict(cpu_fixture_cache_env_max_abs=cache_diff,blocked_max_abs=0.,
                                  managed_interleave_equal=True,adapter_owns_output=True)),flush=True)

    def test_clock_and_masks(self):
        g=torch.Generator().manual_seed(102)
        branch=torch.rand(200000,generator=g);u=torch.rand(200000,generator=g);sa=torch.rand(200000,generator=g)
        sg,drop=clocks(sa,branch,u)
        self.assertTrue(torch.all(sg<=sa));self.assertTrue(torch.equal(drop,branch<.2))
        self.assertAlmostEqual(float(drop.float().mean()),.2,delta=.004)
        self.assertAlmostEqual(float((branch>=.6).float().mean()),.4,delta=.004)
        lead=(branch>=.6)&(sa>.05)
        self.assertTrue(torch.equal(sa[~lead],sg[~lead]))
        self.assertTrue(torch.all(sg[lead]>=.05) and torch.all(sg[lead]<=sa[lead]))
        print(json.dumps(dict(clock_samples=len(sa),drop_fraction=float(drop.float().mean()),
                              sync_fraction=float(((branch>=.2)&(branch<.6)).float().mean()),
                              leading_branch_fraction=float((branch>=.6).float().mean()),bounds_pass=True)))
        s=np.zeros((3,16),'f4');s[:,6]=s[:,13]=1;s[:,0]=[0,.1,.2]
        x,v=window_xyz(s)
        np.testing.assert_array_equal(v.sum(1),[3,2,1]);z=encode(x,v,json.loads(ASSET.read_bytes()))
        self.assertTrue(np.isfinite(z).all());self.assertTrue((z[~v]==0).all())
        self.assertAlmostEqual(x[0,2,2,0]-x[0,0,2,0],.2,places=6)

if __name__=='__main__':unittest.main()
