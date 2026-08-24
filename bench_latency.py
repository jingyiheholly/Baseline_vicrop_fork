"""
Per-sample latency of the visual-cropping pipeline, broken down by stage.

The pipeline as run.py executes it, per question:

    plain     1 generation on the full image                (what you pay anyway)
    map       2 forward passes for rel_att (question +      <- method overhead
              general prompt), early-exited at ATT_LAYER
    crop      bbox search on the map, PIL crop (CPU only)   <- method overhead
    recrop    1 generation on [full image, crop]            <- replaces `plain`
                                                               at inference time

So the honest overhead figure is total/plain: what one answer costs with the
method versus without it.  All GPU timings are taken with cuda.synchronize().

    python bench_latency.py --model llava_ov --task hrbench8k --n 20
"""

import argparse
import glob
import importlib
import json
import os
import time

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor

from eval_vstar_ov import BACKENDS, GENERAL, snapshot
from info import task_to_image_path, task_to_question_path
from utils import bbox_from_att_image_adaptive


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main(args):
    be = BACKENDS[args.model]
    lom = importlib.import_module(be["mod"])
    prep = getattr(lom, be["prep"])
    rel_fn = getattr(lom, [n for n in dir(lom)
                           if n.startswith("rel_attention") and "sweep" not in n][0])

    snap = snapshot(be["frag"])
    model = getattr(transformers, be["cls"]).from_pretrained(
        snap, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa").to(args.device).eval()
    processor = AutoProcessor.from_pretrained(snap)

    data = json.load(open(task_to_question_path[args.task]))[: args.n + args.warmup]
    img_dir = task_to_image_path[args.task]

    def generate(images, text):
        inputs = prep(images, text, processor).to(model.device, torch.bfloat16)
        out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        return int(inputs["input_ids"].shape[1])

    T = {k: [] for k in ("plain", "map", "crop", "recrop", "total")}
    ntok = []

    for i, d in enumerate(data):
        image = Image.open(os.path.join(img_dir, d["image_path"])).convert("RGB")
        q = d.get("short_question", d["question"])
        prompt = f'{d["question"]} Answer the question using a single word or phrase.'
        short = f'{q} Answer the question using a single word or phrase.'

        sync(); t0 = time.perf_counter()
        n_in = generate(image, prompt)
        sync(); t1 = time.perf_counter()
        att = rel_fn(image, short, GENERAL, model, processor)
        sync(); t2 = time.perf_counter()
        bbox = bbox_from_att_image_adaptive(att, image.size, bbox_size=lom.IMAGE_RESOLUTION)
        crop = image.crop(bbox)
        t3 = time.perf_counter()
        generate([image, crop], prompt)
        sync(); t4 = time.perf_counter()

        if i < args.warmup:          # first call pays cudnn/alloc warmup
            continue
        T["plain"].append(t1 - t0)
        T["map"].append(t2 - t1)
        T["crop"].append(t3 - t2)
        T["recrop"].append(t4 - t3)
        T["total"].append(t4 - t0)
        ntok.append(n_in)

    n = len(T["plain"])
    print(f"\n=== {args.model}  {args.task}  (n={n}, warmup={args.warmup}, "
          f"{args.device}, mean prompt tokens {np.mean(ntok):.0f}) ===")
    for k in ("plain", "map", "crop", "recrop", "total"):
        v = np.array(T[k])
        print(f"  {k:8s} {v.mean():7.3f} s  +/- {v.std():5.3f}   "
              f"({100*v.mean()/np.mean(T['total']):5.1f}% of total)")
    ov = np.mean(T["total"]) / np.mean(T["plain"])
    print(f"  overhead vs a plain answer: {ov:.2f}x   "
          f"(method-only cost {np.mean(T['map'])+np.mean(T['crop']):.3f} s/sample)")

    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps({"model": args.model, "task": args.task, "n": n,
                                "mean_tokens": float(np.mean(ntok)),
                                **{k: float(np.mean(v)) for k, v in T.items()},
                                "overhead_x": float(ov)}) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llava_ov", choices=list(BACKENDS))
    p.add_argument("--task", default="vstar", choices=list(task_to_question_path))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="data/results/latency.jsonl")
    main(p.parse_args())
