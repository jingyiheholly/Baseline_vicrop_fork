"""
Select ATT_LAYER the way the paper does: on a held-out set of TextVQA samples.

    "we select a target layer (in LLM and connector) based on a small held-out
     set of samples in TextVQA and use its relative attention as the importance
     map for visual cropping"                         -- Zhang et al., ICLR 2025

This matters because picking the layer on the benchmark you then report is
selection-on-test.  Choosing it here, on TextVQA, leaves V*/POPE/GQA/... clean
and turns the layer into a transfer rather than a fit.

Uses the authors' own release `jrzhang/TextVQA_GT_bbox`, which carries the 10
VQA annotator answers (so `get_score.get_acc` applies directly) and a GT box per
sample (so the localisation proxy can be scored on the same run).

Two criteria are reported per layer:
  * accuracy  -- VQA metric of the crop-augmented answer.  This is the paper's
                 criterion and the one to select on.
  * hit rate  -- how often the crop contains the GT box.  Cheap proxy; on V* it
                 varied far more across layers than accuracy did, so it is
                 reported alongside to show whether the two agree.

    python select_layer_textvqa.py --model llava_ov --n 100 --layers 16,20,22,24
"""

import argparse
import importlib
import time

import numpy as np
import torch
import transformers
from datasets import load_dataset
from transformers import AutoProcessor

from eval_vstar_ov import BACKENDS, GENERAL, snapshot, contains
from get_score import get_acc
from utils import bbox_from_att_image_adaptive

DATASET = "jrzhang/TextVQA_GT_bbox"


def main(args):
    be = BACKENDS[args.model]
    lom = importlib.import_module(be["mod"])
    sweep_fn, prep = getattr(lom, be["sweep"]), getattr(lom, be["prep"])

    snap = args.model_id or snapshot(be["frag"])
    print(f"loading {args.model} on {args.device} ...", flush=True)
    model = getattr(transformers, be["cls"]).from_pretrained(
        snap, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa").to(args.device).eval()
    processor = AutoProcessor.from_pretrained(snap)

    # a fixed random subset = the "small held-out set"
    ds = load_dataset(DATASET)["train"]
    idx = np.random.default_rng(args.seed).permutation(len(ds))[:args.n]
    layers = [int(l) for l in args.layers.split(",")]
    regions = args.region.split(",") if args.region else [be["region"]]
    print(f"{len(idx)} of {len(ds)} TextVQA samples (seed {args.seed}), "
          f"layers={layers}, regions={regions}", flush=True)

    def generate(images, text):
        inputs = prep(images, text, processor).to(model.device, torch.bfloat16)
        out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        return processor.batch_decode(trimmed, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0].strip()

    acc, hit = {}, {}
    base_acc = []
    t0 = time.time()

    for n, i in enumerate(idx):
        row = ds[int(i)]
        image = row["image"].convert("RGB")
        answers, box = row["answer"], row["bbox"]
        prompt = f'{row["question"]} Answer the question using a single word or phrase.'

        base_acc.append(get_acc(generate(image, prompt), answers))
        maps = sweep_fn(image, prompt, GENERAL, model, processor,
                        layers=layers, regions=regions)

        for key, att in maps.items():
            bbox = bbox_from_att_image_adaptive(att, image.size,
                                                bbox_size=lom.IMAGE_RESOLUTION)
            crop = image.crop(bbox)
            acc.setdefault(key, []).append(get_acc(generate([image, crop], prompt), answers))
            hit.setdefault(key, []).append(contains(bbox, box, 1.0))

        if (n + 1) % 10 == 0 or n == len(idx) - 1:
            best = max(acc, key=lambda k: np.mean(acc[k]))
            print(f"[{n+1}/{len(idx)}] plain={np.mean(base_acc):5.2f} "
                  f"best={best} {np.mean(acc[best]):5.2f} ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n=== {args.model}: TextVQA held-out ({len(idx)} samples) ===")
    print(f"  {'layer':>12}  {'accuracy':>8}  {'hit rate':>8}")
    print(f"  {'no crop':>12}  {np.mean(base_acc):8.2f}  {'-':>8}")
    for key in sorted(acc, key=lambda k: (k[0], str(k[1]))):
        l, r = key
        tag = f"{l}" + (f"/{r}" if r else "")
        print(f"  {tag:>12}  {np.mean(acc[key]):8.2f}  {np.mean(np.array(hit[key]) > 0.5):8.3f}")

    best = max(acc, key=lambda k: np.mean(acc[k]))
    by_hit = max(hit, key=lambda k: np.mean(np.array(hit[k]) > 0.5))
    print(f"\n  selected by ACCURACY   : layer {best[0]}"
          + (f" region {best[1]}" if best[1] else "")
          + f"  ({np.mean(acc[best]):.2f} vs {np.mean(base_acc):.2f} no-crop)")
    print(f"  would-be by HIT RATE   : layer {by_hit[0]}"
          + (f" region {by_hit[1]}" if by_hit[1] else "")
          + f"  ({'same' if by_hit == best else 'DIFFERENT -- the proxy disagrees'})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="llava_ov", choices=list(BACKENDS))
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--layers", type=str, required=True)
    p.add_argument("--region", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model_id", type=str, default=None)
    main(p.parse_args())
