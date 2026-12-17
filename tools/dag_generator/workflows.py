"""Application-inspired DAG topologies and workflow runtime profiles."""

import random


APPLICATIONS = ("gaussian_elimination", "fft", "montage", "cybershake", "ligo")

# Mean and variance in seconds, from the scientific-workflows execution profiles.
PROFILES = {
    "project": (13.59, 0.06),
    "diff_fit": (10.59, 0.01),
    "concat_fit": (13.60, 0.0),
    "background_model": (10.88, 0.0),
    "background": (10.74, 0.03),
    "image_table": (10.69, 0.0),
    "add": (30.34, 0.0),
    "shrink": (12.26, 0.0),
    "jpeg": (10.96, 0.0),
    "extract_sgt": (355.31, 180000.0),
    "seismogram": (63.35, 438.0),
    "zip_seismograms": (942.37, 0.0),
    "peak_value": (1.36, 3.91),
    "zip_peak": (398.79, 0.0),
    "template_bank": (18.14, 0.18),
    "inspiral": (460.21, 297000.0),
    "thinca": (5.37, 0.06),
    "trigger_bank": (5.11, 0.0),
}


def task_count(mode: str, size: int) -> int:
    if mode not in APPLICATIONS:
        raise ValueError(f"unknown application: {mode}")
    if size < 1:
        raise ValueError("application size must be at least 1")
    if mode in ("gaussian_elimination", "fft", "montage") and size < 2:
        raise ValueError(f"{mode} size must be at least 2")
    if mode == "gaussian_elimination":
        return (size - 1) * (size + 2) // 2
    if mode == "fft":
        if size & (size - 1):
            raise ValueError("fft size must be a power of two")
        return 2 * size - 1 + size * (size.bit_length() - 1)
    if mode == "montage":
        return 6 + 2 * size + size * (size - 1) // 2
    if mode == "cybershake":
        return 2 * size + 4
    return 4 * size + 4


def make_topology(mode: str, size: int, rng: random.Random):
    expected_count = task_count(mode, size)
    profiles = []
    edges = []

    def add(profile=None):
        profiles.append(profile)
        return len(profiles)

    def connect(source, target):
        edges.append((source, target))

    if mode == "gaussian_elimination":
        for i in range(1, size):
            pivot = add()
            if i != 1:
                connect(pivot - size + i - 1, pivot)
            for _ in range(i, size):
                node = add()
                connect(pivot, node)
                if i != 1:
                    connect(node - size + i - 1, node)
    elif mode == "fft":
        recursive = [add() for _ in range(2 * size - 1)]
        for index in range(1, len(recursive)):
            connect(recursive[(index - 1) // 2], recursive[index])
        previous = recursive[size - 1:]
        for stage in range(size.bit_length() - 1):
            current = [add() for _ in range(size)]
            for index, node in enumerate(current):
                connect(previous[index], node)
                connect(previous[index ^ (1 << stage)], node)
            previous = current
    elif mode == "montage":
        projects = [add("project") for _ in range(size)]
        differences = []
        for i in range(size):
            for j in range(i + 1, size):
                node = add("diff_fit")
                connect(projects[i], node)
                connect(projects[j], node)
                differences.append(node)
        concat = add("concat_fit")
        for node in differences:
            connect(node, concat)
        model = add("background_model")
        connect(concat, model)
        backgrounds = [add("background") for _ in range(size)]
        for project, background in zip(projects, backgrounds):
            connect(project, background)
            connect(model, background)
        image_table = add("image_table")
        for background in backgrounds:
            connect(background, image_table)
        previous = image_table
        for profile in ("add", "shrink", "jpeg"):
            node = add(profile)
            connect(previous, node)
            previous = node
    elif mode == "cybershake":
        extracts = [add("extract_sgt") for _ in range(2)]
        seismograms = [add("seismogram") for _ in range(size)]
        zip_seismograms = add("zip_seismograms")
        peaks = [add("peak_value") for _ in range(size)]
        zip_peaks = add("zip_peak")
        for seismogram, peak in zip(seismograms, peaks):
            connect(rng.choice(extracts), seismogram)
            connect(seismogram, zip_seismograms)
            connect(seismogram, peak)
            connect(peak, zip_peaks)
    else:
        templates = [add("template_bank") for _ in range(size)]
        inspirals = [add("inspiral") for _ in range(size)]
        first_thinca = [add("thinca") for _ in range(2)]
        triggers = [add("trigger_bank") for _ in range(size)]
        second_inspirals = [add("inspiral") for _ in range(size)]
        last_thinca = [add("thinca") for _ in range(2)]
        for template, inspiral, trigger, second in zip(templates, inspirals, triggers, second_inspirals):
            choice = rng.randrange(2)
            connect(template, inspiral)
            connect(inspiral, first_thinca[choice])
            connect(first_thinca[choice], trigger)
            connect(trigger, second)
            connect(second, last_thinca[choice])

    if len(profiles) != expected_count:
        raise RuntimeError(f"{mode} topology has an unexpected task count")
    predecessors = [0] * len(profiles)
    successors = [[] for _ in profiles]
    for source, target in edges:
        predecessors[target - 1] += 1
        successors[source - 1].append(target)
    current = [i + 1 for i, count in enumerate(predecessors) if count == 0]
    levels = []
    while current:
        levels.append(tuple(current))
        following = []
        for node in current:
            for successor in successors[node - 1]:
                predecessors[successor - 1] -= 1
                if predecessors[successor - 1] == 0:
                    following.append(successor)
        current = sorted(following)
    if sum(map(len, levels)) != expected_count:
        raise RuntimeError(f"{mode} topology contains a cycle")
    return tuple(levels), tuple(sorted(edges)), tuple(profiles)
