"""Charts and recovery score.  python benchmarks/plot_results.py"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

runs = {n: pd.read_csv(f"results/{n}.csv") for n in ("default", "hand_tuned", "adaptive")
        if os.path.exists(f"results/{n}.csv")}
if not runs:
    raise SystemExit("No results found. Run benchmarks/run_all.py first.")

plt.figure(figsize=(11, 5))
for name, df in runs.items():
    plt.plot(df.step, df.images_per_s.rolling(20, min_periods=1).median(), label=name)
first = next(iter(runs.values()))
plt.fill_between(first.step, 0, 1, where=first.phase == "stress", alpha=0.12,
                 color="red", transform=plt.gca().get_xaxis_transform(), label="CPU overload")
plt.xlabel("step")
plt.ylabel("images per second")
plt.legend()
plt.tight_layout()
plt.savefig("results/throughput.png", dpi=150)

table = pd.DataFrame({
    name: {phase: len(g) * 1000 / g.step_ms.sum() for phase, g in df.iloc[30:].groupby("phase")}
    for name, df in runs.items()}).T
print("Steps per second:\n", table.round(2))

if all("gpu_util" in df for df in runs.values()):
    gpu = pd.DataFrame({
        name: {p: pd.to_numeric(g.gpu_util, errors="coerce").mean() for p, g in df.groupby("phase")}
        for name, df in runs.items()}).T
    if gpu.notna().any().any():
        print("\nMean GPU utilization (%):\n", gpu.round(0))

print("\nValidation accuracy after training:")
for name in runs:
    path = f"results/{name}_summary.json"
    if os.path.exists(path):
        with open(path) as f:
            print(f"  {name}: {json.load(f)['val_accuracy']:.1%}")

events = "results/adaptive_events.jsonl"
if os.path.exists(events):
    with open(events) as f:
        kept = [e for e in map(json.loads, f) if e["kind"] == "keep"]
    print("\nRecoveries:")
    for i, e in enumerate(kept, 1):
        line = f"  {i}: {e['recovery_s']:.1f} s"
        lost = (e["healthy_rate"] or 0) - e["stalled_rate"]
        if lost > 0:
            line += f", recovered {(e['rate'] - e['stalled_rate']) / lost:.0%} of lost speed"
        print(line)
    if not kept:
        print("  none")
print("\nChart saved to results/throughput.png")
