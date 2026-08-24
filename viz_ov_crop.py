"""
Visualise the LLaVA-OneVision importance map and the crop it produces.

    python viz_ov_crop.py --n 3 --out /tmp/ov_crop.png

Left column: image with the annotated target (green) and the selected crop
(red).  Right column: the anyres relative-attention map resampled onto the
image.
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

import llava_ov_methods as lom
from eval_vstar_ov import GENERAL, VSTAR_DIR, load_items
from utils import bbox_from_att_image_adaptive


def main(args):
    snap = args.model_id or glob.glob(
        "/data2/hejin/models/models--llava-hf--llava-onevision-qwen2-7b-ov-hf/snapshots/*")[0]
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        snap, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa").to(args.device).eval()
    processor = AutoProcessor.from_pretrained(snap)

    items = load_items(args.n, args.categories.split(","))
    fig, axes = plt.subplots(len(items), 2, figsize=(11, 4.2 * len(items)))
    axes = np.atleast_2d(axes)

    for ax_row, it in zip(axes, items):
        image = Image.open(it["image"]).convert("RGB")
        prompt = f'{it["question"]} Answer the question using a single word or phrase.'
        att = lom.rel_attention_llava_ov(image, prompt, GENERAL, model, processor,
                                         region=args.region, att_layer=args.layer)
        bbox = bbox_from_att_image_adaptive(att, image.size, bbox_size=lom.IMAGE_RESOLUTION)

        ax_row[0].imshow(image)
        for x, y, w, h in it["bbox"]:
            ax_row[0].add_patch(Rectangle((x, y), w, h, ec="lime", fc="none", lw=2))
        ax_row[0].add_patch(Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1],
                                      ec="red", fc="none", lw=2))
        ax_row[0].set_title(f'{it["question"]}\ncrop={bbox} (red)  target=green', fontsize=8)

        ax_row[1].imshow(image, alpha=0.45)
        ax_row[1].imshow(att, extent=(0, image.size[0], image.size[1], 0),
                         cmap="jet", alpha=0.55, interpolation="bilinear")
        ax_row[1].set_title(f'rel_att layer {args.layer} region {args.region} {att.shape}',
                            fontsize=8)
        for ax in ax_row:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("wrote", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--categories", type=str, default="direct_attributes")
    p.add_argument("--region", type=str, default="hires")
    p.add_argument("--layer", type=int, default=lom.ATT_LAYER)
    p.add_argument("--out", type=str, default="/tmp/ov_crop.png")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model_id", type=str, default=None)
    main(p.parse_args())
