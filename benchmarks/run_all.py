"""Run default, hand-tuned and adaptive pipelines under the same overload.

    python benchmarks/run_all.py --tuned-workers 4
"""
import argparse
import os
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--tuned-workers", type=int, default=4,
               help="best worker count you found by hand")
args = p.parse_args()

if os.path.exists("results/adaptive_memory.json"):
    os.remove("results/adaptive_memory.json")  # every comparison starts with no memory

runs = [("train_baseline.py", "default", 0),
        ("train_baseline.py", "hand_tuned", args.tuned_workers),
        ("train_adaptive.py", "adaptive", 2)]
for script, name, workers in runs:
    print(f"\n===== {name} =====")
    subprocess.run([sys.executable, script, "--name", name, "--workers", str(workers),
                    "--steps", str(args.steps)], check=True)
