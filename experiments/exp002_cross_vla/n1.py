"""RoboCasa365 GR00T N1.5. Retain Eagle, action FM, DiT future tokens and native state processing."""
import json
from pathlib import Path

import numpy as np
import torch
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy
from openpi.models_pytorch.foresight_preprocessing import CAMERAS

from g2 import G2, Policy


class N15(Policy):
    def __init__(self, path="groot"):
        super().__init__()
        d = DATA_CONFIG_MAP["panda_omron"]
        self.api = Gr00tPolicy(model_path=str(Path(path).resolve()), modality_config=d.modality_config(),
                               modality_transform=d.transform(), embodiment_tag="new_embodiment",
                               denoising_steps=4, device="cuda")
        self.net = self.api.model
        # from_pretrained loads the inference checkpoint with BF16 as default dtype.
        # Beta is a non-module CPU sampler and torch._sample_dirichlet requires FP32.
        cfg = self.net.action_head.config
        self.net.action_head.beta_dist = torch.distributions.Beta(
            torch.tensor(cfg.noise_beta_alpha,dtype=torch.float32),
            torch.tensor(cfg.noise_beta_beta,dtype=torch.float32))
        keys = set(json.loads((Path(path)/"model.safetensors.index.json").read_bytes())["weight_map"])
        if set(self.net.state_dict()) != keys:
            raise RuntimeError("Native GR00T model keys disagree with the checkpoint")
        self.action_keys = d.action_keys
        self.horizon = self.net.action_head.config.action_horizon
        if self.horizon != 16 or set(d.video_keys) != set(CAMERAS):
            raise ValueError("Wrong GR00T configuration")
        eagle = self.net.backbone.eagle_model
        for sub in eagle.modules():
            cfg = getattr(sub,"config",None)
            if getattr(cfg,"_attn_implementation",None) == "flash_attention_2":
                cfg._attn_implementation = "sdpa"
        # Keep checkpoint's training policy: tune vision/projector/DiT, frozen language weights.
        # Gradients must still flow through the language model into 128 continuous embeddings.
        self.g2 = G2(eagle.language_model.config.hidden_size)
        steps = self.api.modality_transform.transforms
        if [type(s).__name__ for s in steps[:5]] != [
                "VideoToTensor","VideoCrop","VideoResize","VideoColorJitter","VideoToNumpy"]:
            raise ValueError("Unexpected video transforms")
        self.transforms = steps[5:]

    def prepare(self, current, language, state, actions):
        data = {k: np.ascontiguousarray(current[:,None,i]) for i,k in enumerate(CAMERAS)}
        data["annotation.human.task_description"] = np.asarray(language)
        keys = ("base_position","base_rotation","end_effector_position_relative",
                "end_effector_rotation_relative","gripper_qpos")
        state_np = state.detach().cpu().numpy()[:,None]
        data.update({"state."+k: v.copy() for k,v in zip(keys,np.split(state_np,[3,7,10,14],-1))})
        if actions is not None:
            chunks = np.split(actions.detach().cpu().numpy(),[3,6,7,11],axis=-1)
            data.update({k:v.copy() for k,v in zip(self.action_keys,chunks)})
        # Shared G2 spatial/color transform already applied. All native state/action transforms remain.
        last = self.transforms[-1]
        training = last.training
        try:
            last.training = actions is not None
            for transform in self.transforms:
                data = transform(data)
        finally:
            last.training = training
        return self.net.prepare_input(data)

    def native(self, current, language, state, actions=None, action_valid=None):
        inputs, act = self.prepare(current,language,state,actions)
        backbone = self.net.backbone
        with self.g2.inject(backbone.eagle_model.language_model):
            context = backbone(inputs)
        pad = context.backbone_attention_mask
        context["backbone_attention_mask"] = torch.cat([pad,pad.new_ones((len(pad),128))],dim=1)
        if context.backbone_features.shape[:2] != context.backbone_attention_mask.shape:
            raise ValueError("Language memory mask size mismatch")
        hq = context.backbone_features[:,-128:]
        if actions is not None:
            act["action_mask"] = act.action_mask * action_valid[:,:,None].to(act.action_mask)
            return hq, self.net.action_head(context,act)["loss"]
        pred = self.net.action_head.get_action(context,act)["action_pred"]
        raw = self.api.unapply_transforms({"action":pred.float().cpu()})
        out = np.concatenate([np.asarray(raw[k]).reshape(len(current),16,-1)
                              for k in self.action_keys],axis=-1)
        return hq, torch.as_tensor(out, device=hq.device)

    @property
    def readout(self):
        return self.net.action_head.action_decoder
