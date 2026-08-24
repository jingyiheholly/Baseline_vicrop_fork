"""
Full results table across every model x task result file present.

Reads data/results/*.json, scores each the V* way, and prints accuracy without
and with the crop, plus discordant counts and an exact McNemar p.  Missing runs
are shown as "--" rather than omitted, so the table says what is not yet done.

    python results_table.py
    python results_table.py --group n_objects_required
"""

import argparse
import glob
import json
import os
from math import comb

from get_score import get_index

MODELS = ["llava_ov", "qwen2_5_vl", "internvl3_5"]
TASKS = ["vstar", "hrbench4k", "hrbench8k"]
LAYER = {"llava_ov": 20, "qwen2_5_vl": 22, "internvl3_5": 34}
# TextVQA is the selection set, scored separately by select_layer_textvqa.py
TEXTVQA = {"llava_ov": (79.05, 80.85), "qwen2_5_vl": (87.25, 87.60),
           "internvl3_5": (79.25, 81.05)}


def score(path):
    rows = []
    for x in json.load(open(path)):
        cands = x["question"].split("\n")[1:-1]
        gt = x["labels"][0]
        r = dict(x)
        r["plain"] = "ABCD"[get_index(x["original_answer"], cands)] == gt
        r["crop"] = "ABCD"[get_index(x["crop_answer"], cands)] == gt
        rows.append(r)
    return rows


def mcnemar(rows):
    b = sum(1 for r in rows if r["plain"] and not r["crop"])
    c = sum(1 for r in rows if not r["plain"] and r["crop"])
    tot, k = b + c, min(b, c)
    p = min(1.0, sum(comb(tot, i) for i in range(k + 1)) / 2 ** tot * 2) if tot else 1.0
    n = len(rows)
    return (100 * sum(r["plain"] for r in rows) / n,
            100 * sum(r["crop"] for r in rows) / n, c, b, p)


def cell(rows):
    if rows is None:
        return f"{'--':>28}"
    pl, cr, f, b, p = mcnemar(rows)
    star = "*" if p < 0.05 else " "
    return f"{pl:5.1f} -> {cr:5.1f} ({cr-pl:+5.2f}){star} {f:2d}/{b:<2d} p={p:.3f}"


def main(args):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    data = {}
    for m in MODELS:
        for t in TASKS:
            path = f"data/results/{m}-{t}-{args.method}.json"
            data[(m, t)] = score(path) if os.path.exists(path) else None

    print(f"\nmethod={args.method}   plain -> +crop (delta)  fixed/broke  exact McNemar p"
          f"   [* = p<0.05]")
    print(f"ATT_LAYER selected on held-out TextVQA: "
          + ", ".join(f"{m}={LAYER[m]}" for m in MODELS))

    print(f"\n{'':<14}" + "".join(f"{t:>34}" for t in TASKS))
    for m in MODELS:
        print(f"{m:<14}" + "".join(f"{cell(data[(m,t)]):>34}" for t in TASKS))

    print(f"\n-- TextVQA (the layer-selection set, n=200, no McNemar available) --")
    for m in MODELS:
        pl, cr = TEXTVQA[m]
        print(f"{m:<14}{pl:5.1f} -> {cr:5.1f} ({cr-pl:+5.2f})")

    if args.group:
        for g in args.group.split(","):
            print(f"\n=== by {g} ===")
            vals = sorted({str(r[g]) for rows in data.values() if rows
                           for r in rows if g in r})
            for v in vals:
                print(f"\n  {g} = {v}")
                print(f"  {'':<12}" + "".join(f"{t:>34}" for t in TASKS))
                for m in MODELS:
                    cells = []
                    for t in TASKS:
                        rows = data[(m, t)]
                        sub = [r for r in rows if str(r.get(g)) == v] if rows else None
                        cells.append(cell(sub) if sub and len(sub) >= 5 else f"{'--':>28}")
                    print(f"  {m:<12}" + "".join(f"{c:>34}" for c in cells))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="rel_att")
    p.add_argument("--group", default=None,
                   help="comma-separated: category,n_objects_required,question_type")
    main(p.parse_args())
