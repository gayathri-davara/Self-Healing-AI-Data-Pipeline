"""Training with the self-healing pipeline.

    python train_adaptive.py              # Imagenette, the only dataset
    python train_adaptive.py --smoke-test # random images, only to check the code runs
"""
import argparse
import csv
import json
import os
import time

import psutil
import torch
import torch.nn as nn

from pipeline.controller import Controller
from pipeline.data import Feeder, GpuAugment, make_val_dataset
from pipeline.gpu import GpuMeter
from pipeline.memory import RecoveryMemory
from pipeline.model import make_model
from pipeline.monitor import Monitor
from stress.cpu_stress import start_stress, stop_stress


def parse_args(run_name):
    cpus = os.cpu_count() or 2
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-test", action="store_true",
                   help="random images instead of Imagenette: checks the code only, not for results")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-workers", type=int, default=min(8, cpus))
    p.add_argument("--stress", default="300:600,900:1200",
                   help="overload periods as start:end steps, or 'none'")
    p.add_argument("--stress-procs", type=int, default=2 * cpus)
    p.add_argument("--threshold", type=float, default=0.15,
                   help="share of time spent waiting that counts as a slowdown")
    p.add_argument("--window", type=int, default=30, help="steps per measurement")
    p.add_argument("--name", default=run_name, help="name for the result files")
    return p.parse_args()


def evaluate(model, device, use_amp, smoke):
    """Accuracy on the validation images, measured once after training has finished."""
    loader = torch.utils.data.DataLoader(
        make_val_dataset(smoke), batch_size=128, num_workers=min(4, os.cpu_count() or 1))
    model.eval()
    right = total = 0
    with torch.no_grad(), torch.autocast(device.type, enabled=use_amp):
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            right, total = right + (pred == y).sum().item(), total + len(y)
    return right / total


def main(adaptive=True):
    args = parse_args("adaptive" if adaptive else "baseline")
    os.makedirs("results", exist_ok=True)
    periods = [] if args.stress == "none" else [
        tuple(map(int, part.split(":"))) for part in args.stress.split(",")]

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if not use_amp:
        print("No GPU found: the code will run, but timings will not reflect a GPU system.")

    feeder = Feeder(args.batch_size, args.workers, smoke=args.smoke_test)
    gpu_augment = GpuAugment().to(device)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    controller = None
    if adaptive:
        controller = Controller(
            feeder, Monitor(args.batch_size, args.window),
            RecoveryMemory(f"results/{args.name}_memory.json"),
            f"results/{args.name}_events.jsonl", args.max_workers,
            gpu_available=use_amp, threshold=args.threshold)

    log = open(f"results/{args.name}.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "phase", "wait_ms", "step_ms", "images_per_s",
                     "cpu_percent", "gpu_util", "workers", "aug", "loss"])
    stress = []
    meter = GpuMeter() if use_amp else None
    psutil.cpu_percent()
    try:
        for step in range(args.steps):
            active = any(a <= step < b for a, b in periods)
            if active and not stress:
                stress = start_stress(args.stress_procs)
                print(f"--- CPU overload ON at step {step} ---")
            elif stress and not active:
                stop_stress(stress)
                stress = []
                print(f"--- CPU overload OFF at step {step} ---")

            t0 = time.perf_counter()
            x, y = feeder.next()
            t1 = time.perf_counter()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if feeder.aug == "gpu":
                x = gpu_augment(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if use_amp:
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            wait, total = t1 - t0, t2 - t0
            cpu = psutil.cpu_percent()
            writer.writerow([step, "stress" if stress else "normal",
                             f"{wait * 1000:.2f}", f"{total * 1000:.2f}",
                             f"{args.batch_size / total:.1f}", cpu,
                             meter.read() if meter else "", feeder.workers, feeder.aug, f"{loss.item():.4f}"])
            log.flush()
            if controller:
                controller.observe(step, wait, total, cpu)
            if step % 50 == 0:
                print(f"step {step:5d}  wait {wait * 1000:7.1f} ms  "
                      f"{args.batch_size / total:7.0f} images/s  {feeder.config}")
    finally:
        stop_stress(stress)
        log.close()
    accuracy = evaluate(model, device, use_amp, args.smoke_test)
    print(f"Validation accuracy: {accuracy:.1%}")
    with open(f"results/{args.name}_summary.json", "w") as f:
        json.dump({"name": args.name, "steps": args.steps, "val_accuracy": round(accuracy, 4),
                   "final_config": feeder.config, "smoke_test": args.smoke_test}, f, indent=2)
    print(f"Saved results/{args.name}.csv")


if __name__ == "__main__":
    main()
