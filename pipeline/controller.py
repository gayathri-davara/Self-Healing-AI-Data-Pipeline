"""The self-healing loop: detect -> try a fix -> verify -> keep or roll back."""
import json
import time

from .actions import candidates, describe
from .diagnose import diagnose


class Controller:
    def __init__(self, feeder, monitor, memory, events_path, max_workers,
                 gpu_available, threshold=0.15, settle=10, gain=1.05):
        self.feeder, self.monitor, self.memory = feeder, monitor, memory
        self.max_workers, self.gpu_available = max_workers, gpu_available
        self.threshold, self.settle, self.gain = threshold, settle, gain
        self.original = feeder.config
        self.skip = settle      # steps to ignore (start-up or a loader rebuild)
        self.trial = None
        self.cooldown = 0
        self.suspect = False
        self.healthy_rate = None
        self.fixed_at_cpu = 0.0
        self.events = open(events_path, "w")

    def log(self, step, kind, message, **extra):
        print(f"[step {step}] {message}")
        event = {"step": step, "kind": kind, "message": message, **extra}
        self.events.write(json.dumps(event) + "\n")
        self.events.flush()

    def apply(self, config):
        self.feeder.configure(**config)
        self.monitor.clear()
        self.skip = self.settle

    def observe(self, step, wait_s, total_s, cpu):
        if self.skip:
            self.skip -= 1
            return
        self.monitor.add(wait_s, total_s, cpu)
        self.cooldown = max(0, self.cooldown - 1)
        if not self.monitor.full():
            return
        stats = self.monitor.stats()
        if self.trial:
            self._judge(step, stats)
        else:
            self._watch(step, stats)

    def _watch(self, step, stats):
        cause = diagnose(stats, self.threshold)
        if cause is None:
            self.suspect = False
            if (self.feeder.config != self.original
                    and stats["cpu"] < self.fixed_at_cpu - 25):
                self.log(step, "restore", "Pressure has gone, restoring original settings")
                self.apply(self.original)
            else:
                self.healthy_rate = stats["rate"]
            return
        if self.cooldown:
            return
        if not self.suspect:
            # This window may mix normal and slow steps: measure again before acting.
            self.suspect = True
            self.monitor.clear()
            return
        self.suspect = False
        options = candidates(cause, self.feeder.config, self.max_workers, self.gpu_available)
        remembered = self.memory.match(cause, stats)
        if remembered and remembered != self.feeder.config:
            options = [remembered] + [o for o in options if o != remembered]
        if not options:
            return
        self.log(step, "detect",
                 f"Slowdown ({cause}): waiting {stats['wait_fraction']:.0%} of the time, "
                 f"CPU {stats['cpu']:.0f}%" + (" - seen before" if remembered else ""),
                 rate=stats["rate"], healthy_rate=self.healthy_rate)
        self.trial = {"cause": cause, "stats": stats, "old": self.feeder.config,
                      "options": options, "started": time.perf_counter(),
                      "start_step": step}
        self._next_option(step)

    def _next_option(self, step):
        new = self.trial["options"].pop(0)
        self.trial["new"] = new
        self.log(step, "try", "Trying: " + describe(self.trial["old"], new))
        self.apply(new)

    def _judge(self, step, stats):
        t = self.trial
        before = t["stats"]["rate"]
        change = stats["rate"] / before - 1
        if stats["cpu"] < t["stats"]["cpu"] - 25:
            # The overload ended mid-trial, so any speed gain proves nothing.
            self.apply(t["old"])
            self.log(step, "discard", "Conditions changed during the trial, undoing it")
            self.trial, self.suspect = None, False
            return
        if stats["rate"] >= before * self.gain:
            seconds = time.perf_counter() - t["started"]
            self.log(step, "keep",
                     f"Kept: {describe(t['old'], t['new'])} ({change:+.0%} images/s, "
                     f"{seconds:.1f} s after detection)",
                     rate=stats["rate"], stalled_rate=before,
                     healthy_rate=self.healthy_rate, recovery_s=seconds,
                     recovery_steps=step - t["start_step"])
            self.memory.save(t["cause"], t["stats"], t["new"])
            self.fixed_at_cpu = t["stats"]["cpu"]
            self.trial, self.cooldown = None, 50
            return
        self.log(step, "rollback", f"Rolled back ({change:+.0%} images/s)")
        if t["options"]:
            self._next_option(step)
        else:
            self.apply(t["old"])
            self.log(step, "give_up", "No fix helped, keeping previous settings")
            self.trial, self.cooldown = None, 200
