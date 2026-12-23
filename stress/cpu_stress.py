"""Deliberately overload the CPU.  Standalone: python stress/cpu_stress.py --seconds 60"""
import argparse
import multiprocessing as mp
import os
import time


def burn():
    while True:
        pass


def start_stress(n):
    procs = [mp.Process(target=burn, daemon=True) for _ in range(n)]
    for p in procs:
        p.start()
    return procs


def stop_stress(procs):
    for p in procs:
        p.terminate()
    for p in procs:
        p.join()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seconds", type=int, default=60)
    a.add_argument("--procs", type=int, default=2 * (os.cpu_count() or 1))
    args = a.parse_args()
    running = start_stress(args.procs)
    try:
        time.sleep(args.seconds)
    finally:
        stop_stress(running)
