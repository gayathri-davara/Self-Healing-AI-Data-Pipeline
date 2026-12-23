"""Phase 2 gate: does the CPU overload make training wait for data?

    python check_problem.py results/baseline.csv
"""
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/baseline.csv"
df = pd.read_csv(path).iloc[30:]  # leave out start-up steps
rows = {}
for phase, g in df.groupby("phase"):
    rows[phase] = {"steps": len(g),
                   "wait_share": g.wait_ms.sum() / g.step_ms.sum(),
                   "images_per_s": g.images_per_s.median()}
print(pd.DataFrame(rows).T.round(2).to_string())

if "normal" not in rows or "stress" not in rows:
    raise SystemExit("\nNeed both normal and overload steps. Check the --stress setting.")
n, s = rows["normal"], rows["stress"]
if n["wait_share"] > 0.15:
    print(f"\nTraining already waits {n['wait_share']:.0%} of the time without any overload: "
          "the data pipeline is a bottleneck on this machine.")
if s["wait_share"] >= n["wait_share"] + 0.10 and s["images_per_s"] <= 0.8 * n["images_per_s"]:
    print(f"\nREPRODUCED: waiting rises from {n['wait_share']:.0%} to {s['wait_share']:.0%} "
          f"and speed falls from {n['images_per_s']:.0f} to {s['images_per_s']:.0f} images/s. "
          "Move on to Phase 3.")
else:
    print("\nNOT REPRODUCED: the overload did not clearly starve the GPU. Try --workers 1, "
          "a larger --batch-size, or --dataset imagenette, then run this again.")
