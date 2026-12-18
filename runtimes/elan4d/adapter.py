"""Rebuild control hooks before strict native loading. No training decoder."""

import inspect
from pathlib import Path
from robot_eval.pi05 import Pi05Adapter
from .control import attach, EXPORTED


class ControlAdapter(Pi05Adapter):
    rng_mode = "explicit_per_request"
    precision = "native_mixed_precision_no_global_cast"

    def __init__(self, context):
        # Model imports occur only after the model's own source paths are set.
        import pyarrow
        from omegaconf import OmegaConf
        from starVLA.model.framework.base_framework import build_framework
        from strict_state_loader import strict_full_state_load
        from robot_eval.runtime import configure

        cfg = OmegaConf.load(context.config)
        cfg.framework.pi05.init_checkpoint = None
        self.framework = build_framework(cfg)
        attach(self.framework.policy_model, deploy=True)
        for obj in (attach, build_framework, type(self.framework), type(self.framework.policy_model)):
            if Path(inspect.getfile(obj)).resolve() not in context.source_files:
                raise ValueError("PI0.5 implementation was not in declared model sources")
        self.load_proof = strict_full_state_load(self.framework, context.checkpoint)
        if self.load_proof["keys"] != EXPORTED:
            raise ValueError("Expected a full 921-key control policy")
        self.framework.to(context.device).eval()
        configure()
        if (
            self.framework.action_horizon,
            self.framework.environment_action_dim,
            self.framework.environment_state_dim,
            self.framework.num_inference_steps,
        ) != (50, 12, 16, 10):
            raise ValueError("Native PI0.5 adapter requires horizon50/action12/state16/denoise10")
        if self.framework.policy_metadata["action_output_space"] != "environment":
            raise ValueError("PI0.5 must return denormalized environment actions")
        self.backend, self.backend_version = context.backend, context.backend_version
        self.pipeline = None
        self.predict_fn = self.framework.predict_action
        if (self.backend, self.backend_version) != ("native", "model_native_v1"):
            raise ValueError("Use the native control adapter")


def create(context):
    return ControlAdapter(context)
