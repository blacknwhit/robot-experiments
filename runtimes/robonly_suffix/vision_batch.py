"""One SigLIP encoder call across cameras, preserving the native BF16 patch tokens."""
from contextvars import ContextVar
from itertools import groupby
from types import MethodType

import torch


# Inputs with distinct memory formats can select different cuDNN convolution kernels.
# This context is only needed during the initial patch convolution, before encoder GC.
_patch_groups = ContextVar("exp010_patch_groups", default=())


def _project_patches(conv, pixels):
    groups = _patch_groups.get()
    if not groups:
        return conv._conv_forward(pixels, conv.weight, conv.bias)
    chunks = []
    for start, end, fmt in groups:
        x = pixels[start:end].contiguous(memory_format=fmt)
        chunks.append(conv._conv_forward(x, conv.weight, conv.bias))
    return torch.cat(chunks, dim=0)


def _native_bf16_tokens(module, inputs, output):
    # OpenPI natively tests q_proj.weight.dtype here. FP32 AdamW masters must
    # still dispatch the same BF16 residual stream through the vision encoder.
    return output.to(torch.bfloat16)


def configure_training_vision(vision):
    embedding = vision.embeddings
    if vision.encoder.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        embedding.register_forward_hook(_native_bf16_tokens)
    conv = embedding.patch_embedding
    conv.forward = MethodType(_project_patches, conv)


def embed_views(backbone, images):
    formats = tuple(torch.channels_last if x.is_contiguous(memory_format=torch.channels_last)
                    else torch.contiguous_format for x in images)
    pixels = torch.cat(images, dim=0)
    if len(set(formats)) == 1:
        return backbone.embed_image(pixels)
    groups = []
    start = 0
    for fmt, same in groupby(zip(images, formats), key=lambda pair: pair[1]):
        end = start + sum(len(image) for image, _ in same)
        groups.append((start, end, fmt))
        start = end
    handle = _patch_groups.set(tuple(groups))
    try:
        return backbone.embed_image(pixels)
    finally:
        _patch_groups.reset(handle)
