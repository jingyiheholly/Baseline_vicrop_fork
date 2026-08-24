"""
Qwen2-VL and Qwen2.5-VL implementation of the visual-cropping methods.

Both models share the same visual token layout, so one backend covers them:
the image is a single flat grid with no thumbnail tile and no separator tokens,

    n_img_tokens = (grid_h / merge) * (grid_w / merge)      merge = 2

read from `image_grid_thw`.  The grid maps linearly onto the image (the
processor resizes to a multiple of the patch size, it does not pad), so
`bbox_from_att_image_adaptive` applies directly.

Unlike `qwen2_5_methods.py` -- which is the paper's implementation and caps the
input at 256 visual tokens so that `output_attentions=True` stays affordable --
this backend captures one layer's last attention row (see `attn_capture.py`) and
therefore runs at the model's native resolution.
"""

import numpy as np

from attn_capture import attention_vectors, gradient_vector, image_token_span

# hyperparameters
# Swept with eval_vstar_ov.py on 24 full-resolution V* items (target-inside-crop;
# centre-crop baseline 0.000 at this resolution).  Layers <=14 are clearly worse;
# within the late band the differences are ~2 items, so treat them as a plateau.
#   Qwen2-VL    L10 .17  L14 .58  L18 .67  L20 .79  L22 .83  L24 .88  L26 .67
#   Qwen2.5-VL  L10 .08  L14 .67  L18 .79  L20 .79  L22 .88  L24 .79  L26 .79
# 22 is both the measured best for Qwen2.5-VL and the value qwen2_5_methods.py
# uses; Qwen2-VL peaks two layers later, so the default is resolved per model.
ATT_LAYER = 22              # of 28, Qwen2.5-VL
ATT_LAYER_QWEN2_VL = 24     # of 28, Qwen2-VL
IMAGE_RESOLUTION = 224      # visual-crop base size, as in run.py for qwen2_5


def default_layer(model):
    """Qwen2-VL and Qwen2.5-VL share this backend but peak at different layers."""
    return ATT_LAYER_QWEN2_VL if type(model).__name__.startswith("Qwen2VL") else ATT_LAYER


def prepare_qwen_vl_input(images, prompt, processor):
    if not isinstance(images, (list, tuple)):
        images = [images]
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
    return processor(images=list(images), text=text, return_tensors="pt")


def visual_layout(inputs, config):
    """(span, rows, cols) of the first image's token block."""
    span = image_token_span(inputs["input_ids"], config.image_token_id)
    _t, h, w = inputs["image_grid_thw"][0].tolist()
    merge = config.vision_config.spatial_merge_size
    rows, cols = h // merge, w // merge
    if rows * cols != span[1] - span[0]:
        raise RuntimeError(f"grid {rows}x{cols} != {span[1]-span[0]} image tokens")
    return span, rows, cols


def _map(vec, rows, cols):
    return np.asarray(vec, dtype=np.float32).reshape(rows, cols)


def rel_attention_qwen_vl(image, prompt, general_prompt, model, processor,
                          region=None, att_layer=None):
    """Question attention divided by a generic prompt's, cancelling the
    question-independent attention prior.  `region` is accepted and ignored --
    Qwen has a single token block."""
    att_layer = default_layer(model) if att_layer is None else att_layer
    inputs = prepare_qwen_vl_input(image, prompt, processor)
    span, rows, cols = visual_layout(inputs, model.config)
    att = attention_vectors(model, inputs, span, att_layer)[att_layer]

    g_inputs = prepare_qwen_vl_input(image, general_prompt, processor)
    g_span, _, _ = visual_layout(g_inputs, model.config)
    gen = attention_vectors(model, g_inputs, g_span, att_layer)[att_layer]

    return _map(att / (gen + 1e-12), rows, cols)


def gradient_attention_qwen_vl(image, prompt, general_prompt, model, processor,
                               region=None, att_layer=None):
    """Gradient-weighted attention.  `general_prompt` is unused (kept for the
    common backend signature)."""
    att_layer = default_layer(model) if att_layer is None else att_layer
    inputs = prepare_qwen_vl_input(image, prompt, processor)
    span, rows, cols = visual_layout(inputs, model.config)
    return _map(gradient_vector(model, inputs, span, att_layer), rows, cols)


def rel_attention_sweep_qwen_vl(image, prompt, general_prompt, model, processor,
                                layers=None, regions=(None,)):
    """rel_att for several layers from a single pair of forward passes."""
    layers = (default_layer(model),) if layers is None else layers
    inputs = prepare_qwen_vl_input(image, prompt, processor)
    span, rows, cols = visual_layout(inputs, model.config)
    att = attention_vectors(model, inputs, span, layers)

    g_inputs = prepare_qwen_vl_input(image, general_prompt, processor)
    g_span, _, _ = visual_layout(g_inputs, model.config)
    gen = attention_vectors(model, g_inputs, g_span, layers)

    return {(l, r): _map(att[l] / (gen[l] + 1e-12), rows, cols)
            for l in att for r in regions}
