#!/usr/bin/env python3
"""Scheduler for ours reruns on rebuilt data.

Role A (A6000): seeds 1,2,3,4; 4 workers/GPU.
Role B (4090): seeds 5,6,2026,42,2048,3407; 12 workers/GPU.
"""
import datetime
import os
import subprocess
import time

ROLE = os.environ.get("REBUILD_ROLE", "a")
ROOT = os.getcwd()
OUT = os.path.join(ROOT, "outputs/v2/rebuild_20261205")
os.makedirs(OUT, exist_ok=True)

if ROLE == "a":
    SEEDS = [1, 2, 3, 4, 5, 6]
    SLOTS_PER_GPU = 2
    GPU_IDS = [0, 1, 2, 3]
    HELPER = os.path.join(ROOT, "scripts/v2/run_one_ours_rebuild.sh")
else:
    SEEDS = [2026, 42, 2048, 3407]
    SLOTS_PER_GPU = 2
    GPU_IDS = [2, 3]
    HELPER = os.path.join(ROOT, "scripts/v2/run_one_ours_rebuild_4090.sh")

METHODS = ["base", "step2", "step3d", "combo"]
SETTINGS = [("Setting1_M_clean", "M"),
            ("Setting1_M_dev_clean", "M_dev"),
            ("Setting1_M3_clean", "M3")]

jobs = []
for method in METHODS:
    for setting, tag in SETTINGS:
        for seed in SEEDS:
            name = "%s_%s_s%s" % (method, tag, seed)
            jobs.append((method, setting, seed, name))

log_path = os.path.join(OUT, "scheduler_%s.log" % ROLE)


def log(msg):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done(name):
    return os.path.exists(os.path.join(OUT, name, "head_ft.json"))


free_gpus = []
for i in GPU_IDS:
    free_gpus.extend(["cuda:%d" % i] * SLOTS_PER_GPU)

active = []
next_job = 0
completed = 0
failed = []
log("START role=%s jobs=%d slots=%d (%d/GPU)" %
    (ROLE, len(jobs), len(free_gpus), SLOTS_PER_GPU))

while next_job < len(jobs) or active:
    while next_job < len(jobs) and free_gpus:
        method, setting, seed, name = jobs[next_job]
        next_job += 1
        if done(name):
            log("SKIP %s" % name)
            completed += 1
            continue
        gpu = free_gpus.pop(0)
        p = subprocess.Popen(
            ["bash", HELPER, method, setting, str(seed), gpu],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        active.append([p, gpu, name])
        log("LAUNCH %s gpu=%s" % (name, gpu))

    time.sleep(10)

    still = []
    for p, gpu, name in active:
        code = p.poll()
        if code is None:
            still.append([p, gpu, name])
        else:
            free_gpus.append(gpu)
            if code == 0:
                completed += 1
                log("DONE %s gpu=%s" % (name, gpu))
            else:
                failed.append((name, code))
                log("FAIL %s gpu=%s code=%s" % (name, gpu, code))
    active = still

log("FINISH role=%s completed=%d failed=%d" % (ROLE, completed, len(failed)))
if failed:
    with open(os.path.join(OUT, "failures_%s.txt" % ROLE), "w", encoding="utf-8") as f:
        for name, code in failed:
            f.write("%s\t%s\n" % (name, code))
