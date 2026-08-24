"""
Per-group accuracy with an exact McNemar test, from a run.py result file.

Works for any multiple-choice task scored the V* way (V*, HR-Bench 4K/8K).
Breaks the result down by every grouping field present in the data, so the
single-window failure mode shows up directly: on V* that is `category`
(direct_attributes vs relative_position), on HR-Bench `category`
(single vs cross) and `n_objects_required`.

    python vstar_report.py --model llava_ov --task hrbench4k
"""

import argparse
import json
from math import comb

from get_score import get_index

GROUPS = ["category", "n_objects_required", "question_type"]


def mcnemar(rows):
    """(plain %, crop %, fixed, broke, two-sided exact p)"""
    b = sum(1 for r in rows if r["plain"] and not r["crop"])
    c = sum(1 for r in rows if not r["plain"] and r["crop"])
    tot, k = b + c, min(b, c)
    p = min(1.0, sum(comb(tot, i) for i in range(k + 1)) / 2 ** tot * 2) if tot else 1.0
    n = len(rows)
    return (100 * sum(r["plain"] for r in rows) / n,
            100 * sum(r["crop"] for r in rows) / n, c, b, p)


def line(tag, rows):
    plain, crop, fixed, broke, p = mcnemar(rows)
    print(f"  {tag:28s} n={len(rows):3d}  {plain:5.2f} -> {crop:5.2f} ({crop - plain:+5.2f})  "
          f"fixed={fixed:2d} broke={broke:2d}  p={p:.3f}")


def main(args):
    path = f"data/results/{args.model}-{args.task}-{args.method}.json"
    data = json.load(open(path))
    rows = []
    for x in data:
        cands = x["question"].split("\n")[1:-1]
        gt = x["labels"][0]
        r = dict(x)
        r["plain"] = "ABCD"[get_index(x["original_answer"], cands)] == gt
        r["crop"] = "ABCD"[get_index(x["crop_answer"], cands)] == gt
        rows.append(r)

    print(f"\n=== {args.model}  {args.task}  ({len(rows)} items, {args.method}) ===")
    line("ALL", rows)
    for g in GROUPS:
        vals = sorted({str(r[g]) for r in rows if g in r})
        if len(vals) < 2:
            continue
        print(f"  -- by {g} --")
        for v in vals:
            sub = [r for r in rows if str(r.get(g)) == v]
            if len(sub) >= 5:
                line(f"{g}={v}", sub)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", default="vstar")
    p.add_argument("--method", default="rel_att")
    main(p.parse_args())
