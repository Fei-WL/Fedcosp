#!/usr/bin/env python3
"""Scheduler: run all baselines on two A6000 GPUs with many parallel workers."""
import os
import subprocess
import time
import datetime

ROOT = "/home/fwl/Project/fedcosp"
OUT = os.path.join(ROOT, "outputs/v2/rebuild_20261204")
HELPER = os.path.join(ROOT, "scripts/v2/run_one_baseline_rebuild.sh")
SLOTS_PER_GPU = 10

METHODS = ["fedsc", "fedtgp", "fedgp", "fedproto", "fedbn", "fedprox"]
SETTINGS = [("Setting1_M_clean", "M"),
            ("Setting1_M_dev_clean", "M_dev"),
            ("Setting1_M3_clean", "M3")]
SEEDS = [1, 2, 3, 4, 5, 6, 2026, 42, 2048, 3407]

os.makedirs(OUT, exist_ok=True)

jobs = []
for method in METHODS:
    for setting, tag in SETTINGS:
        for seed in SEEDS:
            name = "%s_%s_s%s" % (method, tag, seed)
            jobs.append((method, setting, seed, name))

log_path = os.path.join(OUT, "scheduler.log")


def log(msg):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done(name):
    return os.path.exists(os.path.join(OUT, name, "head_ft.json"))


free_gpus = ["cuda:0"] * SLOTS_PER_GPU + ["cuda:1"] * SLOTS_PER_GPU

active = []  # [proc, gpu, name]
next_job = 0
completed = 0
failed = []
log("START scheduler jobs=%d slots=%d (%d/GPU)" % (len(jobs), len(free_gpus), SLOTS_PER_GPU))

while next_job < len(jobs) or active:
    # launch into free slots
    while next_job < len(jobs) and free_gpus:
        method, setting, seed, name = jobs[next_job]
        next_job += 1
        if done(name):
            log("SKIP %s (already complete)" % name)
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
    for item in active:
        p, gpu, name = item
        code = p.poll()
        if code is None:
            still.append(item)
        else:
            free_gpus.append(gpu)
            if code == 0:
                completed += 1
                log("DONE %s gpu=%s" % (name, gpu))
            else:
                failed.append((name, code))
                log("FAIL %s gpu=%s code=%s" % (name, gpu, code))
    active = still

log("FINISH completed=%d failed=%d" % (completed, len(failed)))
if failed:
    with open(os.path.join(OUT, "scheduler_failures.txt"), "w", encoding="utf-8") as f:
        for name, code in failed:
            f.write("%s\t%s\n" % (name, code))
