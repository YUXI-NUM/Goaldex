"""Print selected scalars from an rsl_rl TensorBoard run at regular iteration intervals.

    python scripts/tools/summarize_tb.py logs/rsl_rl/goaldex_teacher/<run> --every 50
"""

import argparse

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT_TAGS = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Metrics/object_pose/consecutive_success",
    "Curriculum/performance/cs_avg",
    "Curriculum/performance/progress",
    "Episode_Termination/object_dropped",
    "Episode_Termination/success_window",
    "Episode_Termination/max_consecutive_success",
    "Policy/mean_noise_std",
]

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--every", type=int, default=50)
parser.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
args = parser.parse_args()

acc = EventAccumulator(args.run_dir, size_guidance={"scalars": 0})
acc.Reload()
available = set(acc.Tags()["scalars"])
tags = [t for t in args.tags if t in available]
series = {t: {e.step: e.value for e in acc.Scalars(t)} for t in tags}
steps = sorted(set().union(*[s.keys() for s in series.values()])) if series else []
short = [t.split("/")[-1][:14] for t in tags]
print("iter  " + " ".join(f"{s:>14s}" for s in short))
for it in steps:
    if it % args.every == 0 or it == steps[-1]:
        print(f"{it:5d} " + " ".join(f"{series[t].get(it, float('nan')):14.4f}" for t in tags))
