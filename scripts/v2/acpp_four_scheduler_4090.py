#!/usr/bin/env python3
"""4090 four-variant scheduler: one variant per GPU, 3 concurrent runs."""
import argparse
import datetime
import os
import subprocess
import time

ROOT = os.getcwd()
OUT = os.path.join(ROOT, "outputs/v2/acpp_four_20261206")
HELPER = os.path.join(ROOT, "scripts/v2/run_one_acpp_four_4090.sh")
SETTINGS = [("Setting1_M_clean", "M"),
            ("Setting1_M_dev_clean", "M_dev"),
            ("Setting1_M3_clean", "M3")]
SEEDS = [1, 2, 3]
SLOTS = 3

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True,
                choices=["acpp_v2", "lite_gauss", "graph44", "perclient"])
ap.add_argument("--gpu", required=True, choices=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

jobs = []
for setting, tag in SETTINGS:
    for seed in SEEDS:
        jobs.append((setting, seed, "%s_%s_s%s" % (args.variant, tag, seed)))

log_path = os.path.join(OUT, "scheduler_%s.log" % args.variant.replace(":", "_"))


def log(msg):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done(name):
    return os.path.exists(os.path.join(OUT, name, "summary.json"))


active = []
next_job = 0
completed = 0
failed = []
log("START variant=%s gpu=%s jobs=%d slots=%d" % (args.variant, args.gpu, len(jobs), SLOTS))

while next_job < len(jobs) or active:
    while next_job < len(jobs) and len(active) < SLOTS:
        setting, seed, name = jobs[next_job]
        next_job += 1
        if done(name):
            log("SKIP %s" % name)
            completed += 1
            continue
        p = subprocess.Popen(
            ["bash", HELPER, args.variant, setting, str(seed), args.gpu],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        active.append([p, name])
        log("LAUNCH %s" % name)
    time.sleep(10)
    still = []
    for p, name in active:
        code = p.poll()
        if code is None:
            still.append([p, name])
        else:
            if code == 0:
                completed += 1
                log("DONE %s" % name)
            else:
                failed.append((name, code))
                log("FAIL %s code=%s" % (name, code))
    active = still

log("FINISH variant=%s completed=%d failed=%d" % (args.variant, completed, len(failed)))
if failed:
    with open(os.path.join(OUT, "failures_%s.txt" % args.variant), "w", encoding="utf-8") as f:
        for name, code in failed:
            f.write("%s\t%s\n" % (name, code))
