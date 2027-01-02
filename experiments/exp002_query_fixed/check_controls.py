"""Small CPU integration test. Uses actual MP4s, the real frozen teacher and reduced student widths."""
import argparse
import tempfile
from pathlib import Path
import sys, json, gc
from types import SimpleNamespace as NS
import numpy as np
import torch
from unittest.mock import patch
from dataclasses import dataclass
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
from safetensors.torch import save_file
from strict_state_loader import strict_full_state_load
from common import activate
from configure import render
rt=activate('query_fixed')
sys.path.insert(0,str(rt/'starVLA/dataloader/gr00t_lerobot'))
from foresight_data import read_foresight_video
from openpi.models_pytorch import gemma_pytorch as gp
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.foresight_preprocessing import CAMERAS,SLOTS,preprocess_video,preprocess_pair
from openpi.models_pytorch.future_controls import FrozenVideoTeacher,control_terms
from openpi_client.image_tools import resize_with_pad
torch.set_num_threads(5)
torch.use_deterministic_algorithms(True)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prefix',type=Path,required=True,help='Path prefix for *_robot0_*.mp4')
parser.add_argument('--metadata',type=Path,required=True,help='JSON with timestamp and action arrays')
parser.add_argument('--weights',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
root=args.prefix.parent
episode_id=args.prefix.name
meta=json.loads(args.metadata.read_bytes())
class Cfg(dict):
    __getattr__=dict.__getitem__
def read(offsets):
    keys=[v.removeprefix('video.') for v in CAMERAS]
    d=NS(data_cfg=Cfg(foresight_offsets=offsets,foresight_view_keys=CAMERAS,foresight_targets=True),
        video_backend='opencv',modality_keys={'video':CAMERAS,'action':['action']},
        delta_indices={'action':range(50)},lerobot_info_meta={'fps':20},
        curr_traj_data={'timestamp':NS(to_numpy=lambda:np.array(meta['timestamp']))},
        lerobot_modality_meta=NS(video={key:NS(original_key=key) for key in keys}),
        get_video_path=lambda episode,key:root/f'{episode}_{key}.mp4',
        trajectory_ids_to_metadata={episode_id:{}},dataset_name='rc365')
    return read_foresight_video(d,episode_id,0)
pair=read([25,50]); dense=read(list(range(1,51)))
a=pair['_foresight_targets'];b=dense['_foresight_targets']
assert a['future_valid'].all() and b['future_valid'].all()
assert all(np.array_equal(pair[key],dense[key]) for key in CAMERAS)
assert np.array_equal(a['future_images'],b['future_images'][[24,49]].astype('f')/127.5-1)
print('CAMERAS_OK',a['sample_meta']['target_frames'],b['future_valid'].sum(),flush=True)
@dataclass
class Obs:
    images:dict
    image_masks:dict
    state:torch.Tensor
    tokenized_prompt:torch.Tensor
    tokenized_prompt_mask:torch.Tensor
    token_ar_mask:object=None
    token_loss_mask:object=None
obs=Obs({s:torch.from_numpy(resize_with_pad(pair[k][0],224,224).copy()).permute(2,0,1)[None].float()/127.5-1 for s,k in zip(SLOTS,CAMERAS)},
        {s:torch.tensor([True]) for s in SLOTS},torch.zeros(1,32),torch.arange(8)[None],torch.ones(1,8,dtype=torch.bool))
actions=torch.zeros(1,50,32)
aa=torch.tensor(meta['action'][:50])
actions[:,:,:aa.shape[-1]]=aa
torch.manual_seed(42)
noise=torch.randn_like(actions)
time=torch.tensor([.43])
teacher=FrozenVideoTeacher(args.weights,'cpu',1)
native=gp.PaliGemmaForConditionalGeneration
expert=gp.GemmaForCausalLM
def vision(config):
    config.vision_config.hidden_size=64
    config.vision_config.num_hidden_layers=1
    config.vision_config.num_attention_heads=4
    config.vision_config.projection_dim=64
    config.vision_config.intermediate_size=128
    config.text_config.vocab_size=512
    config._vocab_size=512
    return native(config)
def action(config):
    config.vocab_size=512
    return expert(config)
def make(mode, init="portable"):
    cfg=render('query_fixed','/tmp/home','check',8,g2=not mode,future_control=mode,control_init=init)
    f=cfg['framework']['pi05']['foresight']
    torch.manual_seed(123)
    with patch.object(gp,'PaliGemmaForConditionalGeneration',vision),patch.object(gp,'GemmaForCausalLM',action):
        model=PI0Pytorch(NS(pi05=True,paligemma_variant='dummy',action_expert_variant='dummy',dtype='float32',
            action_horizon=50,action_dim=32,foresight=f,compile_sample_actions=False))
        model.enable_change_queries()
    return model
early = {}
for kind in ("pixel","sparse","dense"):
    check = make(kind,"before-time-mlp")
    weights = {k:v.detach().clone() for k,v in check.named_parameters()
               if k in ("future_queries","change_queries","time_mlp_in.weight","time_mlp_out.weight")}
    assert len(weights)==4 and not hasattr(check,"_pending_query")
    if early:
        assert all(torch.equal(v,early[k]) for k,v in weights.items())
    else:
        early=weights
    del check
print("EARLY_INIT_MATCH", sorted(early))
rows=[]
for mode in (None,'pixel','sparse','dense'):
    model=make(mode)
    model.train()
    torch.manual_seed(50)
    raw=b if mode=='dense' else a
    valid=torch.from_numpy(raw['future_valid'])[None]
    frames=torch.from_numpy(raw['future_images'])[None]
    if mode in ('sparse','dense'):
        current,frames,params=preprocess_video(obs,frames,camera_order=CAMERAS)
    else:
        current,frames,params=preprocess_pair(obs,frames,camera_order=CAMERAS)
    y=model(current,actions,noise=noise,time=time,return_components=True,images_preprocessed=True)
    v=y['velocity'].detach()
    if mode is None:
        v0=v
        orig=current.images
        ref=model.eval().sample_actions(torch.device('cpu'),obs,noise=noise.clone(),num_steps=10)
        assert torch.isfinite(ref).all()
        print('G2 reference',ref.shape,flush=True)
        continue
    assert all(torch.equal(current.images[k],orig[k]) for k in SLOTS)
    assert torch.equal(v,v0), (mode,(v-v0).abs().max())
    d=control_terms(mode,y['future_prediction'],frames,valid,teacher=None if mode=='pixel' else teacher,params=params)
    aux=d['future_sum']/d['future_count']
    g=torch.autograd.grad(aux,[model.future_queries,model.change_queries],retain_graph=True)
    assert all(torch.isfinite(grad).all() and grad.norm()>0 for grad in g)
    (y['action_loss'].mean()+.15*aux).backward()
    assert all(p.grad is None for p in teacher.model.parameters())
    assert torch.isfinite(model.action_out_proj.weight.grad).all()
    before=model.eval().sample_actions(torch.device('cpu'),obs,noise=noise.clone(),num_steps=10)
    assert torch.equal(before,ref),mode
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
    opt.step()
    model2=make(mode)
    with tempfile.TemporaryDirectory() as folder:
        weights = str(Path(folder)/'step.safetensors')
        save_file({k:v.contiguous().clone() for k,v in model.state_dict().items()},weights)
        strict_full_state_load(model2,weights)
    expectation=model.eval().sample_actions(torch.device('cpu'),obs,noise=noise.clone(),num_steps=10)
    del model2.future_decoder
    actual=model2.eval().sample_actions(torch.device('cpu'),obs,noise=noise.clone(),num_steps=10)
    assert torch.equal(actual,expectation) and torch.isfinite(actual).all()
    row=dict(mode=mode,targets=tuple(y['future_prediction'].shape),action_loss=y['action_loss'].mean().item(),aux=aux.item(),grads=[i.norm().item() for i in g],init_action_max_diff=(v-v0).abs().max().item(),init_decode_max_diff=(before-ref).abs().max().item(),reloaded_without_decoder_max_diff=(actual-expectation).abs().max().item())
    print(row,flush=True);rows.append(row)
    del model,model2,opt,y,d
    gc.collect()
args.output.write_text(json.dumps(dict(scope="CPU, reduced-width student, frozen V-JEPA 2.1 ViT-B/16, mock token IDs, timestamped RGB, unnormalized source actions zero padded, no formal updates",teacher=teacher.identity,episode=episode_id,rows=rows),indent=2))
