"""
LLaVA-OneVision implementation of the attention-based visual cropping methods.

Differences from the LLaVA-1.5 implementation in `llava_methods.py`
-------------------------------------------------------------------
1. Token layout.  LLaVA-1.5 emits a flat 24x24=576 grid.  LLaVA-OneVision
   (anyres) emits, for every image, one contiguous run of image tokens:

       [ 729 base-tile tokens (27x27) ] [ rows x (cols+1) anyres tokens ]

   where the last column of every anyres row is an `image_newline` token and
   must be dropped.  `rows`/`cols` are reconstructed with the model's own
   packing math (`get_anyres_image_grid_shape` + `unpad_image` + the
   `anyres_max_9` rescale) and cross-checked against the real token count.

   Both regions map *linearly* onto the original image: the base tile is a
   plain squash-resize to 384x384 (no letterboxing), and `unpad_image` removes
   the padding from the anyres grid.  So `bbox_from_att_image_adaptive` works
   unchanged -- only `bbox_size` becomes 384 (the vision tower resolution).

2. Attention memory.  `output_attentions=True` materialises 28 layers x 28
   heads x L^2, which is ~35 GB at L=4.7k and ~84 GB at L=7.3k -- it does not
   fit next to the bf16 weights.  The methods here never build a full L x L
   matrix; see `attn_capture.py`, which captures only the last query row of
   the layer of interest.

The exported map functions share the signature used by `run.py`:
    f(image, prompt, general_prompt, model, processor) -> 2D np.ndarray
"""

import math

import numpy as np
import torch
import torch.nn as nn
from transformers.models.llava_onevision.modeling_llava_onevision import (
    get_anyres_image_grid_shape,
    unpad_image,
)

from attn_capture import gradient_vector, image_token_span, to_model
from attn_capture import attention_vectors as _attention_vectors

# hyperparameters
# ATT_LAYER: selected the way the paper does -- on a held-out TextVQA subset
# (select_layer_textvqa.py, n=200), NOT on the benchmark we report.  Accuracy:
#   no-crop 79.05 | L14 79.15  L16 78.40  L18 79.20  L20 80.85  L22 79.75
#                 | L24 78.20  L26 80.20
# An earlier default of 24 came from ranking layers by target-inside-crop rate on
# V*.  That proxy is invalid: over these 7 layers it anti-correlates with accuracy
# (r=-0.46) and its argmax (L24, hit .820) is the WORST layer for accuracy.  Note
# the whole spread is 2.65 points against a ~2.9 point SE, so per the paper's
# Table 3 this knob is close to inert -- do not read L20 as meaningfully best.
ATT_LAYER = 20              # of 28 for llava-onevision-qwen2-7b-ov
REGION = "hires"            # which token block the map is read from: base|hires|both
IMAGE_RESOLUTION = 384      # vision tower input -> also the visual-crop base size


# --------------------------------------------------------------------------
# token layout
# --------------------------------------------------------------------------
def _image_token_id(config):
    tok = getattr(config, "image_token_index", None)
    if tok is None:
        tok = getattr(config, "image_token_id", None)
    if tok is None:
        raise ValueError("cannot find the image token id on the model config")
    return int(tok)


def hires_grid(image_size_hw, config):
    """(rows, cols) of the unpadded+rescaled anyres grid, i.e. the content
    columns BEFORE the per-row `image_newline` is appended.  The anyres block
    therefore holds rows*(cols+1) tokens."""
    vis = config.vision_config.image_size
    patch_grid = vis // config.vision_config.patch_size
    max_patches = int(str(config.vision_aspect_ratio).strip("anyres_max_"))

    nph, npw = get_anyres_image_grid_shape(image_size_hw, config.image_grid_pinpoints, vis)
    up = unpad_image(torch.zeros(1, nph * patch_grid, npw * patch_grid), image_size_hw)
    rows, cols = up.shape[1], up.shape[2]
    ratio = math.sqrt(rows * cols / (max_patches * patch_grid * patch_grid))
    if ratio > 1.1:
        rows, cols = int(rows // ratio), int(cols // ratio)
    return rows, cols


def visual_layout(inputs, config):
    """Locate the first image's token run and describe its internal structure.

    Returns a dict with
        start, end   : absolute positions of the image-token run in input_ids
        patch_grid   : side of the base tile (27)
        rows, cols   : anyres content grid, or (None, None) if unreconstructable
    """
    # first contiguous run (the crop pass appends a second image later on)
    start, end = image_token_span(inputs["input_ids"], _image_token_id(config))

    patch_grid = config.vision_config.image_size // config.vision_config.patch_size
    n_img = end - start
    n_hires = n_img - patch_grid * patch_grid

    rows = cols = None
    if n_hires > 0 and "image_sizes" in inputs:
        r, c = hires_grid(inputs["image_sizes"][0].tolist(), config)
        if r * (c + 1) == n_hires:
            rows, cols = r, c
        else:
            # the reconstruction is exact for every aspect ratio, so a mismatch
            # means the span is not one image.  Note OneVision does NOT separate
            # consecutive images with a delimiter token (Qwen and InternVL do),
            # so a two-image prompt yields ONE merged run -- refuse it rather
            # than silently returning a map built from the wrong tokens.
            raise RuntimeError(
                f"anyres grid {r}x{c}(+nl) accounts for {r*(c+1)} tokens but the "
                f"image-token run holds {n_hires}; the map functions take exactly "
                "one image per prompt")

    return {"start": start, "end": end, "patch_grid": patch_grid, "rows": rows, "cols": cols}


def split_regions(values, layout, region=REGION):
    """Fold a per-image-token vector into a 2D map over the original image.

    `values` is a 1D array of length (end-start), aligned with the image-token
    run.  `region` selects the base tile (27x27), the anyres grid (rows x cols,
    newline column dropped), or `both` (the two maps mean-normalised and added
    on the anyres grid).
    """
    pg = layout["patch_grid"]
    values = np.asarray(values, dtype=np.float32)
    base = values[: pg * pg].reshape(pg, pg)

    if region == "base" or layout["rows"] is None:
        return base

    rows, cols = layout["rows"], layout["cols"]
    hi = values[pg * pg :].reshape(rows, cols + 1)[:, :cols]  # drop newline column
    if region == "hires":
        return hi

    if region == "both":
        up = np.array(
            torch.nn.functional.interpolate(
                torch.from_numpy(base)[None, None], size=(rows, cols), mode="bilinear"
            )[0, 0]
        )
        return hi / (hi.mean() + 1e-8) + up / (up.mean() + 1e-8)

    raise ValueError(f"unknown region {region!r}, expected base|hires|both")


# --------------------------------------------------------------------------
# input preparation
# --------------------------------------------------------------------------
def prepare_llava_ov_input(images, prompt, processor):
    """Wrap image(s) + prompt in the OneVision chat template."""
    if not isinstance(images, (list, tuple)):
        images = [images]
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True
    )
    return processor(images=list(images), text=text, return_tensors="pt")


# --------------------------------------------------------------------------
# methods
# --------------------------------------------------------------------------
def attention_vectors(image, prompt, model, processor, layers=ATT_LAYER):
    """One forward pass -> (layout, {layer: attention over the image tokens}).

    The vector is the mean over heads of the last prompt token's attention row,
    restricted to the image-token run.  Several layers cost one pass.
    """
    inputs = prepare_llava_ov_input(image, prompt, processor)
    layout = visual_layout(inputs, model.config)
    vecs = _attention_vectors(model, inputs, (layout["start"], layout["end"]), layers)
    return layout, vecs


def _last_row_map(image, prompt, model, processor, region, att_layer):
    layout, vecs = attention_vectors(image, prompt, model, processor, att_layer)
    return split_regions(vecs[att_layer], layout, region)


def rel_attention_sweep_llava_ov(image, prompt, general_prompt, model, processor,
                                 layers=(ATT_LAYER,), regions=(REGION,)):
    """rel_att for every (layer, region) combination from a single pair of
    forward passes -- for picking ATT_LAYER without paying per layer."""
    layout, att = attention_vectors(image, prompt, model, processor, layers)
    _, gen = attention_vectors(image, general_prompt, model, processor, layers)
    return {
        (l, r): split_regions(att[l], layout, r) / (split_regions(gen[l], layout, r) + 1e-12)
        for l in layers
        for r in regions
    }


def rel_attention_llava_ov(image, prompt, general_prompt, model, processor,
                           region=REGION, att_layer=ATT_LAYER):
    """Relative attention: the question's attention map divided by a generic
    prompt's, which cancels the question-independent attention prior."""
    att = _last_row_map(image, prompt, model, processor, region, att_layer)
    general = _last_row_map(image, general_prompt, model, processor, region, att_layer)
    return att / (general + 1e-12)


def gradient_attention_llava_ov(image, prompt, general_prompt, model, processor,
                                region=REGION, att_layer=ATT_LAYER):
    """Gradient-weighted attention: att * relu(d loss / d att), averaged over
    heads.  `general_prompt` is unused (kept for signature compatibility)."""
    inputs = prepare_llava_ov_input(image, prompt, processor)
    layout = visual_layout(inputs, model.config)
    vals = gradient_vector(model, inputs, (layout["start"], layout["end"]), att_layer)
    return split_regions(vals, layout, region)


def _block_mean(x, block):
    """skimage.measure.block_reduce(x, block, np.mean) without the dependency."""
    h, w = x.shape
    h, w = h - h % block, w - w % block
    return x[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))


def pure_gradient_llava_ov(image, prompt, general_prompt, model, processor,
                           region="base", att_layer=None):
    """Input-gradient map, read off the base tile.

    `pixel_values` is [num_patches, 3, 384, 384] for OneVision; patch 0 is the
    squash-resized whole image, so its gradient is already a map over the full
    image and needs no anyres reassembly.  As in the paper the map is divided
    by the generic prompt's gradient and masked with a high-pass filter.
    """
    from utils import high_pass_filter  # local import: keeps skimage optional

    def _grad(text):
        inputs = to_model(prepare_llava_ov_input(image, text, processor), model)
        inputs["pixel_values"].requires_grad = True
        logits = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        loss = -nn.CrossEntropyLoss()(logits, torch.argmax(logits, dim=1))
        g = torch.autograd.grad(loss, inputs["pixel_values"])[0]
        # [batch, num_patches, C, H, W]; patch 0 is the squash-resized whole image
        return g[0, 0].float().detach().cpu().numpy().transpose(1, 2, 0)

    grad = np.linalg.norm(_grad(prompt), axis=2)
    general = np.linalg.norm(_grad(general_prompt), axis=2)
    grad = grad / (general + 1e-12)

    high_pass = high_pass_filter(image, IMAGE_RESOLUTION, reduce=False)
    grad = grad * (high_pass > np.median(high_pass))
    return _block_mean(grad, model.config.vision_config.patch_size)
