"""
InternVL3 / InternVL3.5 implementation of the visual-cropping methods.

Token layout (verified against the processor, including the tile order):

    [ tile_0 ... tile_{n-1} ] [ thumbnail ]        each tile = 16x16 = 256 tokens

`n` tiles are row-major crops of the image resized to a cols x rows canvas of
448px tiles, chosen by the processor's own `get_optimal_tiled_canvas`;
the thumbnail (the whole image squashed into one tile) is appended LAST
and is present only when n > 1.  Both differ from LLaVA-OneVision, which puts
its thumbnail FIRST and adds a newline token per row.

16 = 448/14 * downsample_ratio, i.e. the pixel-shuffle output side.

Regions: `hires` folds the tiles into a (rows*16) x (cols*16) map over the whole
image, `thumb` uses the 16x16 thumbnail, `both` adds them mean-normalised.  The
tile canvas covers the image without padding (it distorts the aspect ratio
instead), so the map is linear in image coordinates and
`bbox_from_att_image_adaptive` applies directly.
"""

import numpy as np
import torch
from transformers.models.got_ocr2.image_processing_got_ocr2 import get_optimal_tiled_canvas

from attn_capture import attention_vectors, gradient_vector, image_token_span

# hyperparameters
# ATT_LAYER: selected the paper's way, on a held-out TextVQA subset
# (select_layer_textvqa.py, n=200), NOT on the benchmark we report.  Accuracy:
#   no-crop 79.25 | L20 79.75  L24 80.15  L28 79.40  L30 80.45  L32 80.80  L34 81.05
# An earlier default of 30 came from ranking layers by target-inside-crop on V*.
# That proxy is invalid here as in the other backends: r(accuracy, hit) = -0.47 and
# its argmax (L28, hit .940) is the WORST layer for accuracy.
# CAVEAT: accuracy is still rising at the top of the swept range (34 of 36 layers),
# so the optimum may lie beyond it -- L35 is untested.  The spread is 1.65 points
# against a ~2.9 point SE, so this knob is close to inert either way.
ATT_LAYER = 34              # of 36 for InternVL3.5-8B
REGION = "hires"
IMAGE_RESOLUTION = 448      # tile size -> visual-crop base size


def tile_canvas(image_size, processor):
    """(cols, rows) of the tile canvas for a PIL (width, height).

    Delegates to the processor's own `get_optimal_tiled_canvas` rather than
    reimplementing it: the tie-break when several canvases match the aspect
    ratio compares the *image* area against half the canvas area, so a
    reimplementation that compares canvas-to-canvas silently over-tiles
    (896x896 -> 3x3 instead of 2x2).
    """
    ip = processor.image_processor
    w, h = image_size
    tile = (ip.size["height"], ip.size["width"])
    return get_optimal_tiled_canvas((h, w), tile, ip.min_patches, ip.max_patches)


def prepare_internvl_input(images, prompt, processor):
    if not isinstance(images, (list, tuple)):
        images = [images]
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
    return processor(images=list(images), text=text, return_tensors="pt")


def tile_side(config):
    img = config.vision_config.image_size
    patch = config.vision_config.patch_size
    img = img[0] if isinstance(img, (list, tuple)) else img
    patch = patch[0] if isinstance(patch, (list, tuple)) else patch
    return int((img // patch) * config.downsample_ratio)


def visual_layout(inputs, config, image_size, processor):
    """(span, side, rows, cols, has_thumb) for the first image's token block.

    `image_size` is the PIL (width, height) -- the tile canvas is chosen from the
    aspect ratio, which `inputs` does not carry.
    """
    span = image_token_span(inputs["input_ids"], config.image_token_id)
    side = tile_side(config)
    n_tok = span[1] - span[0]
    n_tiles = n_tok // (side * side)
    if n_tiles * side * side != n_tok:
        raise RuntimeError(f"{n_tok} image tokens is not a multiple of {side*side}")

    if n_tiles == 1:                       # single tile: no thumbnail appended
        return span, side, 1, 1, False

    cols, rows = tile_canvas(image_size, processor)
    if rows * cols + 1 != n_tiles:
        raise RuntimeError(f"canvas {rows}x{cols}+thumb != {n_tiles} tiles")
    return span, side, rows, cols, True


def _map(vec, side, rows, cols, has_thumb, region):
    vec = np.asarray(vec, dtype=np.float32)
    n_grid = rows * cols * side * side
    thumb = vec[n_grid:].reshape(side, side) if has_thumb else None

    if region == "thumb":
        if thumb is None:
            raise ValueError("this image has no thumbnail tile")
        return thumb

    # tiles are row-major; unfold each into its place on the canvas
    hires = (vec[:n_grid].reshape(rows, cols, side, side)
             .transpose(0, 2, 1, 3).reshape(rows * side, cols * side))
    if region == "hires" or thumb is None:
        return hires
    if region == "both":
        up = np.array(torch.nn.functional.interpolate(
            torch.from_numpy(thumb)[None, None],
            size=(rows * side, cols * side), mode="bilinear")[0, 0])
        return hires / (hires.mean() + 1e-8) + up / (up.mean() + 1e-8)
    raise ValueError(f"unknown region {region!r}, expected hires|thumb|both")


def rel_attention_internvl(image, prompt, general_prompt, model, processor,
                           region=REGION, att_layer=ATT_LAYER):
    inputs = prepare_internvl_input(image, prompt, processor)
    span, side, rows, cols, has_thumb = visual_layout(inputs, model.config, image.size, processor)
    att = attention_vectors(model, inputs, span, att_layer)[att_layer]

    g_inputs = prepare_internvl_input(image, general_prompt, processor)
    g_span, *_ = visual_layout(g_inputs, model.config, image.size, processor)
    gen = attention_vectors(model, g_inputs, g_span, att_layer)[att_layer]

    return _map(att / (gen + 1e-12), side, rows, cols, has_thumb, region)


def gradient_attention_internvl(image, prompt, general_prompt, model, processor,
                                region=REGION, att_layer=ATT_LAYER):
    inputs = prepare_internvl_input(image, prompt, processor)
    span, side, rows, cols, has_thumb = visual_layout(inputs, model.config, image.size, processor)
    vec = gradient_vector(model, inputs, span, att_layer)
    return _map(vec, side, rows, cols, has_thumb, region)


def rel_attention_sweep_internvl(image, prompt, general_prompt, model, processor,
                                 layers=(ATT_LAYER,), regions=(REGION,)):
    inputs = prepare_internvl_input(image, prompt, processor)
    span, side, rows, cols, has_thumb = visual_layout(inputs, model.config, image.size, processor)
    att = attention_vectors(model, inputs, span, layers)

    g_inputs = prepare_internvl_input(image, general_prompt, processor)
    g_span, *_ = visual_layout(g_inputs, model.config, image.size, processor)
    gen = attention_vectors(model, g_inputs, g_span, layers)

    return {(l, r): _map(att[l] / (gen[l] + 1e-12), side, rows, cols, has_thumb, r)
            for l in att for r in regions}
