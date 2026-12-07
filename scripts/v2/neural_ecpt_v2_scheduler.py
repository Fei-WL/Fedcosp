#!/usr/bin/env python3
"""Versioned neural-ECPT pilot: donor/mean/Procrustes + neural ranks 4/8/16.

3 checkpoint seeds x 3 masks; head and transport seeds fixed at 1234.
"""
import datetime
import os
import subprocess
import time

ROOT = os.getcwd()
OUT = os.path.join(ROOT, "outputs/v2/neural_ecpt_v2_20261207")
HELPER = os.path.join(ROOT, "scripts/v2/run_one_neural_ecpt_v2.sh")
VARIANTS = ["donor", "mean", "procrustes", "neural_r4", "neural_r8", "neural_r16"]
SETTINGS = [("Setting1_M_clean", "M"),
            ("Setting1_M_dev_clean", "M_dev"),
            ("Setting1_M3_clean", "M3")]
SEEDS = [1, 2, 3]
GPUS = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
SLOTS_PER_GPU = 4

os.makedirs(OUT, exist_ok=True)
jobs = []
for variant in VARIANTS:
    for setting, tag in SETTINGS:
        for seed in SEEDS:
            jobs.append((variant, setting, seed, "%s_%s_s%s" % (variant, tag, seed)))

log_path = os.path.join(OUT, "scheduler.log")
def log(m):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def done(name):
    return os.path.exists(os.path.join(OUT, name, "summary.json"))

free = []
for g in GPUS:
    free.extend([g] * SLOTS_PER_GPU)
active = []
nxt = 0
ok = 0
bad = []
log("START jobs=%d slots=%d" % (len(jobs), len(free)))

while nxt < len(jobs) or active:
    while nxt < len(jobs) and free:
        variant, setting, seed, name = jobs[nxt]
        nxt += 1
        if done(name):
            log("SKIP " + name); ok += 1; continue
        gpu = free.pop(0)
        p = subprocess.Popen(
            ["bash", HELPER, variant, setting, str(seed), gpu],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        active.append([p, gpu, name]); log("LAUNCH %s gpu=%s" % (name, gpu))
    time.sleep(10)
    still = []
    for p, gpu, name in active:
        c = p.poll()
        if c is None:
            still.append([p, gpu, name])
        else:
            free.append(gpu)
            if c == 0:
                ok += 1; log("DONE " + name)
            else:
                bad.append((name, c)); log("FAIL %s code=%s" % (name, c))
    active = still

log("FINISH ok=%d bad=%d" % (ok, len(bad)))
if bad:
    with open(os.path.join(OUT, "failures.txt"), "w", encoding="utf-8") as f:
        for name, code in bad:
            f.write("%s\t%s\n" % (name, code))
