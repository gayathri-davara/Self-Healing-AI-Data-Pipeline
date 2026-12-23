"""Keeps per-step timings and summarises the most recent ones."""
from collections import deque


class Monitor:
    def __init__(self, batch_size, window=30):
        self.batch_size = batch_size
        self.rows = deque(maxlen=window)

    def add(self, wait_s, total_s, cpu):
        self.rows.append((wait_s, total_s, cpu))

    def clear(self):
        self.rows.clear()

    def full(self):
        return len(self.rows) == self.rows.maxlen

    def stats(self):
        n = len(self.rows)
        wait = sum(r[0] for r in self.rows)
        total = sum(r[1] for r in self.rows)
        return {"wait_fraction": wait / total,
                "rate": n * self.batch_size / total,
                "cpu": sum(r[2] for r in self.rows) / n}
