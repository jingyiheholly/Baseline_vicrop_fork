"""
Shared last-query-row attention capture for the VLM backends.

Why not `output_attentions=True`: it retains every layer's L x L matrix.  For
the 7-8B models here that is 25-85 GB at realistic sequence lengths, which does
not fit next to the bf16 weights.  These methods only ever read the *last* query
row (the attention from the final prompt token to the image tokens), so the shim
below computes just that row -- O(heads*L) instead of O(layers*heads*L^2) -- by
intercepting the `sdpa` entry of transformers' attention interface.

Three properties are relied on and verified in the test suite:
  * the captured row is bit-identical to `eager_attention_forward`'s last row;
  * `early_exit` (stop the stack after the last requested layer) changes nothing;
  * several layers can be captured in one forward pass.

`splice=True` additionally rebuilds the last position's attention output from the
captured row, so `autograd.grad(loss, row)` is exact -- still without an L x L
tensor.  Used by the gradient-weighted method.

Only the *language model's* decoder layers are captured: vision towers dispatch
through the same interface, so targets are matched by module identity rather
than by `layer_idx`, and the row length is checked against the text sequence.
"""

import inspect

import numpy as np
import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

_STATE = {"targets": {}, "rows": {}, "splice": False, "early_exit": False, "last": None}
_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]


class _EarlyExit(Exception):
    """raised once the last requested layer has been seen"""


# --------------------------------------------------------------------------
def decoder_layers(model):
    """The language model's decoder layers of a VLM, across transformers layouts."""
    for path in ("model.language_model.layers", "language_model.model.layers",
                 "model.model.layers", "language_model.layers", "model.layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if isinstance(obj, torch.nn.ModuleList) and len(obj) > 0:
            return obj
    raise RuntimeError(f"cannot locate the decoder layers of {type(model).__name__}")


def image_token_span(input_ids, token_id):
    """(start, end) of the first contiguous run of image tokens.

    Qwen and InternVL put delimiter tokens between consecutive images, so with a
    multi-image prompt this returns the first image.  LLaVA-OneVision does not,
    so its runs merge -- `llava_ov_methods.visual_layout` detects that from the
    token count and refuses.  The map functions take one image per prompt.
    """
    idx = (input_ids[0] == token_id).nonzero(as_tuple=False).flatten().tolist()
    if not idx:
        raise ValueError(f"no image token {token_id} in the prompt")
    start = end = idx[0]
    for i in idx:
        if i == end:
            end += 1
        elif i > end:
            break
    return start, end


def _repeat_kv(x, n):
    if n == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n, s, d).reshape(b, h * n, s, d)


def _capture_sdpa(module, query, key, value, attention_mask=None, *args, **kwargs):
    # signature stays flexible on purpose: decoder layers pass attention_mask
    # positionally, vision towers pass it as a keyword (and add is_causal etc.)
    layer = _STATE["targets"].get(id(module))
    if layer is None or query.shape[2] == 1:
        return _ORIG_SDPA(module, query, key, value, attention_mask, *args, **kwargs)

    scaling = kwargs.get("scaling")
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    k = _repeat_kv(key, module.num_key_value_groups)
    scores = torch.matmul(query[:, :, -1:, :], k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, -1:, : k.shape[2]]
    row = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)  # [B, H, 1, L]
    _STATE["rows"][layer] = row

    if _STATE["early_exit"] and layer == _STATE["last"]:
        raise _EarlyExit

    out, weights = _ORIG_SDPA(module, query, key, value, attention_mask, *args, **kwargs)
    if _STATE["splice"]:
        # rebuild the last position from the captured row so autograd reaches it
        v = _repeat_kv(value, module.num_key_value_groups)
        last = torch.matmul(row, v).transpose(1, 2)          # [B, 1, H, D]
        out = torch.cat([out[:, :-1], last.to(out.dtype)], dim=1)
    return out, weights


class capture_attention:
    """Capture the last attention row of `layers` (int or iterable) of `model`."""

    def __init__(self, model, layers, splice=False, early_exit=False):
        self.layers = (layers,) if isinstance(layers, int) else tuple(layers)
        if splice and len(self.layers) != 1:
            raise ValueError("splice=True supports exactly one layer")
        blocks = decoder_layers(model)
        for l in self.layers:
            if not 0 <= l < len(blocks):
                raise ValueError(f"layer {l} out of range (model has {len(blocks)})")
        self.targets = {id(blocks[l].self_attn): l for l in self.layers}
        self.splice, self.early_exit = splice, early_exit

    def __enter__(self):
        _STATE.update(targets=self.targets, rows={}, splice=self.splice,
                      early_exit=self.early_exit, last=max(self.layers))
        ALL_ATTENTION_FUNCTIONS.register("sdpa", _capture_sdpa)
        return self

    def __exit__(self, exc_type, *_):
        ALL_ATTENTION_FUNCTIONS.register("sdpa", _ORIG_SDPA)
        self.rows = _STATE["rows"]
        _STATE.update(targets={}, splice=False, early_exit=False, last=None)
        return exc_type is _EarlyExit

    def __getitem__(self, layer):
        rows = getattr(self, "rows", None) or _STATE["rows"]
        if layer not in rows:
            raise RuntimeError(f"layer {layer} was never reached")
        return rows[layer]

    @property
    def row(self):
        return self[self.layers[0]]


# --------------------------------------------------------------------------
def to_model(inputs, model):
    """Move a BatchFeature to the model, casting only the float tensors."""
    return {k: (v.to(model.device, model.dtype) if torch.is_floating_point(v)
                else v.to(model.device))
            for k, v in inputs.items()}


def _forward_kwargs(model):
    # skip the vocab-sized projection over every position where supported
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        return {"logits_to_keep": 1}
    return {}


def attention_vectors(model, inputs, span, layers, early_exit=True):
    """One forward -> {layer: 1D attention over the image tokens, mean over heads}."""
    layers = (layers,) if isinstance(layers, int) else tuple(layers)
    n_text = inputs["input_ids"].shape[1]
    with torch.no_grad(), capture_attention(model, layers, early_exit=early_exit) as cap:
        model(**to_model(inputs, model), **_forward_kwargs(model))
    out = {}
    for l in layers:
        row = cap[l]
        if row.shape[-1] != n_text:
            raise RuntimeError(
                f"captured a row of length {row.shape[-1]} but the prompt is {n_text} "
                "tokens -- the wrong attention stack was intercepted")
        out[l] = row[0, :, 0, span[0]:span[1]].mean(0).float().cpu().numpy()
    return out


def gradient_vector(model, inputs, span, layer):
    """att * relu(d loss / d att) for the last row, mean over heads."""
    inputs = to_model(inputs, model)
    n_text = inputs["input_ids"].shape[1]
    with capture_attention(model, layer, splice=True) as cap:
        logits = model(**inputs, **_forward_kwargs(model)).logits[:, -1, :]
        row = cap.row
        if row.shape[-1] != n_text:
            raise RuntimeError("the wrong attention stack was intercepted")
        loss = -torch.nn.CrossEntropyLoss()(logits, torch.argmax(logits, dim=1))
        grads = torch.autograd.grad(loss, row)[0]
    vals = (row * F.relu(grads))[0, :, 0, span[0]:span[1]].mean(0)
    return vals.float().detach().cpu().numpy()
