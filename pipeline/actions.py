"""Candidate fixes for each cause. A fix is a new loader configuration."""


def candidates(cause, config, max_workers, gpu_available):
    w, aug = config["workers"], config["aug"]
    more = {"workers": min(max_workers, max(1, w * 2)), "aug": aug}
    fewer = {"workers": w // 2, "aug": aug}
    to_gpu = {"workers": w, "aug": "gpu"}

    if cause == "cpu":
        options = ([to_gpu] if gpu_available else []) + [more, fewer]
    else:
        options = [more] + ([to_gpu] if gpu_available else [])
    unique = []
    for option in options:
        if option != config and option not in unique:
            unique.append(option)
    return unique


def describe(old, new):
    parts = []
    if new["workers"] != old["workers"]:
        parts.append(f"workers {old['workers']} -> {new['workers']}")
    if new["aug"] != old["aug"]:
        parts.append(f"augmentation {old['aug'].upper()} -> {new['aug'].upper()}")
    return ", ".join(parts)
