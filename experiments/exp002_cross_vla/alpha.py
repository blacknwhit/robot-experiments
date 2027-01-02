"""StarVLA-alpha single-embodiment policy. Native Qwen3-VL and upstream token-wise MLP."""
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from MLP_ActionHeader import L1RegressionActionHead
from g2 import G2, Policy


class Alpha(Policy):
    def __init__(self, path="alpha"):
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(path,local_files_only=True)
        tok = self.processor.tokenizer
        tok.padding_side = "left"
        self.marker = "🔍"
        self.marker_id, = tok.encode(self.marker,add_special_tokens=False)
        self.backbone = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).model
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        width = self.backbone.config.text_config.hidden_size
        self.horizon = 16
        self.head = L1RegressionActionHead(input_dim=width,hidden_dim=2*width,
                                          action_dim=12, NUM_ACTIONS_CHUNK=self.horizon)
        self.g2 = G2(width)

    def native(self, current, language, state, actions=None, action_valid=None):
        """PandaOmron OSC commands are in [-1,1]. Alpha uses visual and text inputs only."""
        suffix = f" Please predict the next {self.horizon} robot actions: <action>{self.marker*self.horizon}<action>."
        messages = [[dict(role="user",content=[
            *[dict(type="image",image=Image.fromarray(view)) for view in rgb],
            dict(type="text",text=instruction+suffix)])] for rgb,instruction in zip(current,language)]
        inputs = self.processor.apply_chat_template(messages,tokenize=True,padding=True,
            add_generation_prompt=True,return_dict=True,return_tensors="pt")
        ids = inputs.input_ids
        # Each prompt has the same suffix, left padding can vary across the batch.
        select = ids.eq(self.marker_id)
        if not (select.sum(1)==self.horizon).all():
            raise ValueError("Unexpected action placeholders")
        at = select[0].nonzero()[0].item()
        if not select[:,at:at+self.horizon].all():
            raise ValueError("Action markers must be aligned and contiguous")
        inputs = inputs.to(self.g2.future_queries.device)
        with self.g2.inject(self.backbone.language_model,at,self.horizon):
            hidden = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        hq = hidden[:,at:at+128]
        with torch.autocast("cuda",enabled=False):
            pred = self.head.predict_action(hidden[:,at+128:at+128+self.horizon].float())
        if actions is None:
            return hq, pred
        active = action_valid[:,:,None].expand_as(pred)
        loss = (pred - actions).abs().masked_fill(~active,0).sum() / active.sum().clamp_min(1)
        return hq, loss

    @property
    def readout(self):
        return self.head
