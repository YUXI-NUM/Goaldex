"""Aggregate per-seed evaluation JSONs into the paper's "mean ± std over seeds" format ([G] Sec. 4: 3 seeds).

    python scripts/tools/aggregate_eval.py logs/rsl_rl/goaldex_teacher/<run>/eval_model_XXXX_seed*.json
    python scripts/tools/aggregate_eval.py logs/student/goaldex_student/<run>/eval_student_seed*.json
    python scripts/tools/aggregate_eval.py logs/student/goaldex_student/<run>/eval_recon_seed*.json

Every numeric top-level field (and every numeric field one level down, e.g. per-object CS or recon mean) is
averaged over the files; the spread is the standard deviation of the per-seed values (ASSUMPTION: [G] does not
say whether "±" is the std over seeds or over episodes; population std, ddof=0).
"""

import argparse
import json
import math
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+")
parser.add_argument("--out", default=None, help="Optional path for the aggregated JSON.")
args = parser.parse_args()

runs = []
for f in args.files:
    with open(f) as fh:
        runs.append(json.load(fh))
seeds = [r.get("seed") for r in runs]
if len(set(seeds)) != len(seeds):
    print(f"[WARN] duplicate seeds: {seeds}")
incomplete = [f for f, r in zip(args.files, runs) if r.get("complete") is False]
if incomplete:
    print(f"[WARN] incomplete evaluations (hit --max_steps): {incomplete}")


def numeric_leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            yield prefix + k, float(v)
        elif isinstance(v, dict):
            yield from numeric_leaves(v, prefix + k + "/")


keys = {}
for r in runs:
    for k, v in numeric_leaves(r):
        if k in ("seed",):
            continue
        keys.setdefault(k, []).append(v)

agg = {"num_seeds": len(runs), "seeds": seeds, "metrics": {}}
print(f"{'metric':55s} {'mean':>12s} {'std':>10s}  n")
for k, vals in sorted(keys.items()):
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        continue
    m = statistics.fmean(vals)
    s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    agg["metrics"][k] = {"mean": m, "std": s, "n": len(vals)}
    print(f"{k:55s} {m:12.4f} {s:10.4f}  {len(vals)}")
if args.out:
    with open(args.out, "w") as fh:
        json.dump(agg, fh, indent=2)
    print(f"-> {args.out}")
