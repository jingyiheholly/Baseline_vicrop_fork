"""
Localisation sanity-check for the visual-cropping backends.

For each V* item it computes the importance map, turns it into a crop with the
same `bbox_from_att_image_adaptive` the benchmark run uses, and asks whether
that crop actually contains the annotated target object.  A centre crop of the
same size is scored alongside as the do-nothing baseline.

    python eval_vstar_ov.py --n 20 --model llava_ov --region hires
    python eval_vstar_ov.py --n 24 --model internvl3_5 --layers 20,24,28,32
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from utils import bbox_from_att_image_adaptive

# model key -> checkpoint fragment, loader class, methods module, and the
# rel_att sweep / grad_att / pure_grad entry points (None = not implemented)
BACKENDS = {
    "llava_ov": dict(
        frag="models--llava-hf--llava-onevision-qwen2-7b-ov-hf",
        cls="LlavaOnevisionForConditionalGeneration", mod="llava_ov_methods",
        sweep="rel_attention_sweep_llava_ov", prep="prepare_llava_ov_input", grad_att="gradient_attention_llava_ov",
        pure_grad="pure_gradient_llava_ov", region="hires"),
    "qwen2_vl": dict(
        frag="models--Qwen--Qwen2-VL-7B-Instruct",
        cls="Qwen2VLForConditionalGeneration", mod="qwen_vl_methods",
        sweep="rel_attention_sweep_qwen_vl", prep="prepare_qwen_vl_input", grad_att="gradient_attention_qwen_vl",
        pure_grad=None, region=None),
    "qwen2_5_vl": dict(
        frag="models--Qwen--Qwen2.5-VL-7B-Instruct",
        cls="Qwen2_5_VLForConditionalGeneration", mod="qwen_vl_methods",
        sweep="rel_attention_sweep_qwen_vl", prep="prepare_qwen_vl_input",
        grad_att="gradient_attention_qwen_vl",
        pure_grad=None, region=None),
    "internvl3_5": dict(
        frag="models--OpenGVLab--InternVL3_5-8B-HF",
        cls="InternVLForConditionalGeneration", mod="internvl_methods",
        sweep="rel_attention_sweep_internvl", prep="prepare_internvl_input", grad_att="gradient_attention_internvl",
        pure_grad=None, region="hires"),
}

# roots are env-overridable so this runs on a machine without /data2
MODELS_DIR = os.environ.get("MLLMS_KNOW_MODELS", "/data2/hejin/models")
VSTAR_DIR = os.environ.get("MLLMS_KNOW_VSTAR", "/data2/hejin/dataset")


def snapshot(frag):
    """Local HF snapshot dir for a cached repo, or the plain hub id as a fallback."""
    hits = glob.glob(f"{MODELS_DIR}/{frag}/snapshots/*")
    return hits[0] if hits else frag.replace("models--", "").replace("--", "/", 1).replace("--", "/")


GENERAL = "Write a general description of the image. Answer the question using a single word or phrase."


def load_items(n, categories):
    items = []
    for cat in categories:
        for jp in sorted(glob.glob(os.path.join(VSTAR_DIR, cat, "*.json"))):
            meta = json.load(open(jp))
            img = jp[:-5] + ".jpg"
            if not os.path.exists(img) or not meta.get("bbox"):
                continue
            items.append({"image": img, "question": meta["question"], "bbox": meta["bbox"]})
    return items[:n] if n else items


def contains(crop, box, scale):
    """fraction of the (scaled) GT box area that falls inside the crop"""
    x, y, w, h = [v * scale for v in box]
    x1, y1, x2, y2 = crop
    ix = max(0, min(x + w, x2) - max(x, x1))
    iy = max(0, min(y + h, y2) - max(y, y1))
    return (ix * iy) / max(w * h, 1e-6)


def centre_bbox(size, side):
    w, h = size
    side = min(side, w, h)
    return (w // 2 - side // 2, h // 2 - side // 2, w // 2 + side // 2, h // 2 + side // 2)


def main(args):
    import importlib
    import transformers
    be = BACKENDS[args.model]
    lom = importlib.import_module(be["mod"])
    sweep_fn = getattr(lom, be["sweep"])

    snap = args.model_id or snapshot(be["frag"])
    print(f"loading {args.model} from {snap} on {args.device} ...", flush=True)
    model = getattr(transformers, be["cls"]).from_pretrained(
        snap, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa").to(args.device).eval()
    processor = AutoProcessor.from_pretrained(snap)

    items = load_items(args.n, args.categories.split(","))
    layers = [int(l) for l in args.layers.split(",")]
    # Qwen has a single token block, so it has no region choice (region=None)
    regions = args.region.split(",") if args.region else [be["region"]]
    print(f"{len(items)} items, layers={layers}, regions={regions}, method={args.method}")

    hits = {}
    base_hits = []
    t0 = time.time()

    for i, it in enumerate(items):
        image = Image.open(it["image"]).convert("RGB")
        scale = 1.0
        if args.max_side and max(image.size) > args.max_side:
            scale = args.max_side / max(image.size)
            image = image.resize((int(image.size[0] * scale), int(image.size[1] * scale)))
        prompt = f'{it["question"]} Answer the question using a single word or phrase.'

        if args.method == "rel_att":
            # every layer x region from a single pair of forward passes
            maps = sweep_fn(image, prompt, GENERAL, model, processor,
                            layers=layers, regions=regions)
        else:
            name = be[args.method]
            if name is None:
                raise ValueError(f"{args.method} is not implemented for {args.model}")
            fn = getattr(lom, name)
            maps = {(l, r): fn(image, prompt, GENERAL, model, processor, region=r, att_layer=l)
                    for l in layers for r in regions}

        for key, att in maps.items():
            bbox = bbox_from_att_image_adaptive(att, image.size, bbox_size=lom.IMAGE_RESOLUTION)
            hits.setdefault(key, []).append(max(contains(bbox, b, scale) for b in it["bbox"]))
            side = bbox[2] - bbox[0]

        base_hits.append(max(contains(centre_bbox(image.size, side), b, scale) for b in it["bbox"]))
        done = "  ".join(f"L{l}{'/' + r[:2] if r else ''}={np.mean([c > 0.5 for c in v]):.2f}"
                         for (l, r), v in hits.items())
        print(f"[{i+1}/{len(items)}] {os.path.basename(it['image'])} "
              f"{image.size} {done}  centre={np.mean([c > 0.5 for c in base_hits]):.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print("\n=== target inside crop (coverage > 0.5) ===")
    for (l, r), v in sorted(hits.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        c = np.array(v)
        print(f"  layer {l:>2} {str(r):>5}: hit={np.mean(c > 0.5):.3f}  mean coverage={c.mean():.3f}")
    b = np.array(base_hits)
    print(f"  centre crop      : hit={np.mean(b > 0.5):.3f}  mean coverage={b.mean():.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--categories", type=str, default="direct_attributes,relative_position")
    p.add_argument("--method", type=str, default="rel_att",
                   choices=["rel_att", "grad_att", "pure_grad"])
    p.add_argument("--model", type=str, default="llava_ov", choices=list(BACKENDS))
    p.add_argument("--region", type=str, default=None,
                   help="comma-separated; llava_ov: base,hires,both -- internvl3_5: hires,thumb,both")
    p.add_argument("--layers", type=str, default="14")
    p.add_argument("--max_side", type=int, default=0, help="downscale long side (0 = keep)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model_id", type=str, default=None)
    main(p.parse_args())
