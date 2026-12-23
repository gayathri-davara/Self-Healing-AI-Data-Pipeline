"""Same training and CPU overload, with the self-healing turned off.

    python train_baseline.py --workers 2
"""
from train_adaptive import main

if __name__ == "__main__":
    main(adaptive=False)
