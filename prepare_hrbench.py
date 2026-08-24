"""
Build HR-Bench 4K / 8K in the repo's data format, restricted to the dedup200
subset already used elsewhere in this project.

HR-Bench ships as parquet with base64 JPEGs; run.py wants images on disk, so
they are extracted once.  4K and 8K share question text, answer and index for
all 200 rows (checked), so the same subset indexes both.

Question text is assembled in the V* multiple-choice format so that
`get_score.evaluate_vstar` scores it unchanged.  `short_question` keeps the bare
question -- that is what the attention map is computed from, and the A/B/C/D
block would otherwise dominate the prompt.

    python prepare_hrbench.py            # both resolutions
"""

import argparse
import base64
import io
import json
import os

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

SRC = os.environ.get("MLLMS_KNOW_HRBENCH", "/data2/hejin/hr-bench")
DEDUP = os.environ.get("MLLMS_KNOW_DEDUP200",
                      "/data2/hejin/hooked/extracted_nouns_hrbench_dedup200.csv")
SUFFIX = "Answer with the option's letter from the given choices directly."


def build(tag, out_dir, limit=None):
    keep = pd.read_csv(DEDUP)
    meta = keep.set_index("index")
    idx = list(meta.index)[:limit] if limit else list(meta.index)

    img_dir = os.path.join(SRC, f"images_{tag}")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    tbl = pq.read_table(f"{SRC}/hr_bench_{tag}.parquet").to_pandas().set_index("index")
    rows = []
    for i in tqdm(idx, desc=f"hrbench{tag}", ncols=90):
        r = tbl.loc[i]
        path = os.path.join(img_dir, f"{i:04d}.jpg")
        if not os.path.exists(path):
            Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB").save(
                path, quality=95)
        options = "\n".join(f"({L}) {r[L]}" for L in "ABCD")
        rows.append({
            "id": f"{i:010d}",
            "question": f'{r["question"]}\n{options}\n{SUFFIX}',
            "short_question": r["question"],
            # get_acc is the VQA 10-annotator metric, so repeat the label
            "labels": [r["answer"]] * 10,
            "image_path": f"{i:04d}.jpg",
            "category": r["category"],
            "n_objects_required": str(meta.loc[i, "n_objects_required"]),
            "question_type": str(meta.loc[i, "question_type"]),
        })

    with open(os.path.join(out_dir, "data.json"), "w") as f:
        json.dump(rows, f, indent=2)
    sizes = [Image.open(os.path.join(img_dir, r["image_path"])).size for r in rows[:5]]
    print(f"  {len(rows)} items -> {out_dir}/data.json ; images -> {img_dir}")
    print(f"  first image sizes: {sizes}")
    return img_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tags", default="4k,8k")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    for tag in a.tags.split(","):
        build(tag, f"./data/hrbench{tag}", a.limit)
