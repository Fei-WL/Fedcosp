#!/usr/bin/env python3
"""1-seed x 3-mask ACPP ablation sweep on A6000."""
import datetime
import os
import subprocess
import time

ROOT = os.getcwd()
OUT = os.path.join(ROOT, "outputs/v2/acpp_ablation_20261205")
os.makedirs(OUT, exist_ok=True)
HELPER = os.path.join(ROOT, "scripts/v2/run_one_acpp_ablation.sh")
SLOTS_PER_GPU = 6
GPU_IDS = [0, 1, 2, 3]
VARIANTS = ["full", "no_vis", "no_rcenter", "rscale1",
            "no_graph", "beta0", "bn_fedbn", "bn_global"]
SETTINGS = [("Setting1_M_clean", "M"),
            ("Setting1_M_dev_clean", "M_dev"),
            ("Setting1_M3_clean", "M3")]
SEED = 1

jobs = []
for variant in VARIANTS:
    for setting, tag in SETTINGS:
        jobs.append((variant, setting, "%s_%s_s%s" % (variant, tag, SEED)))

log_path = os.path.join(OUT, "scheduler.log")


def log(msg):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done(name):
    return os.path.exists(os.path.join(OUT, name, "summary.json"))


free_gpus = []
for i in GPU_IDS:
    free_gpus.extend(["cuda:%d" % i] * SLOTS_PER_GPU)

active = []
next_job = 0
completed = 0
failed = []
log("START ACPP ablation jobs=%d slots=%d" % (len(jobs), len(free_gpus)))

while next_job < len(jobs) or active:
    while next_job < len(jobs) and free_gpus:
        variant, setting, name = jobs[next_job]
        next_job += 1
        if done(name):
            log("SKIP %s" % name)
            completed += 1
            continue
        gpu = free_gpus.pop(0)
        p = subprocess.Popen(
            ["bash", HELPER, variant, setting, str(SEED), gpu],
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
                log("DONE %s" % name)
            else:
                failed.append((name, code))
                log("FAIL %s code=%s" % (name, code))
    active = still

log("FINISH completed=%d failed=%d" % (completed, len(failed)))
if failed:
    with open(os.path.join(OUT, "failures.txt"), "w", encoding="utf-8") as f:
        for name, code in failed:
            f.write("%s\t%s\n" % (name, code))
