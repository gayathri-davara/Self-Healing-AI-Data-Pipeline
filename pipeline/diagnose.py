"""Decides whether the GPU is starved and what the likely cause is."""


def diagnose(stats, threshold=0.15, busy_cpu=85.0):
    """Return None (healthy), 'cpu' (CPU saturated) or 'loading' (waiting with
    spare CPU: disk reads or too few workers)."""
    if stats["wait_fraction"] <= threshold:
        return None
    return "cpu" if stats["cpu"] >= busy_cpu else "loading"
