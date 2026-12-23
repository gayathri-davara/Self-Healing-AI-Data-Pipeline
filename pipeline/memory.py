"""Remembers which fix worked for which kind of slowdown."""
import json
import os


class RecoveryMemory:
    def __init__(self, path):
        self.path = path
        self.items = []
        if os.path.exists(path):
            with open(path) as f:
                self.items = json.load(f)

    def match(self, cause, stats):
        """Closest earlier slowdown with the same cause, or None."""
        best, best_distance = None, None
        for item in self.items:
            dw = abs(item["wait_fraction"] - stats["wait_fraction"])
            dc = abs(item["cpu"] - stats["cpu"])
            if item["cause"] != cause or dw > 0.25 or dc > 15:
                continue
            distance = dw / 0.25 + dc / 15
            if best is None or distance < best_distance:
                best, best_distance = item["config"], distance
        return best

    def save(self, cause, stats, config):
        entry = {"cause": cause, "wait_fraction": round(stats["wait_fraction"], 3),
                 "cpu": round(stats["cpu"], 1), "config": config}
        self.items = [i for i in self.items
                      if not (i["cause"] == cause and i["config"] == config)]
        self.items.append(entry)
        with open(self.path, "w") as f:
            json.dump(self.items, f, indent=2)
