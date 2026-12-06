#!/usr/bin/env python3
"""Rerun prototype baselines after B11 EMA normalization fix.

Methods: FedProto, FedTGP, FedGP, FedProto+groupBN, FedTGP+groupBN.
10 paired seeds x 3 masks; 2 workers per GPU.
"""
import datetime, os, subprocess, time

ROOT = os.getcwd()
OUT = os.path.join(ROOT, "outputs/v2/fixed_baselines_20261206")
HELPER = os.path.join(ROOT, "scripts/v2/run_one_fixed_baseline_4090.sh")
METHODS = ["fedgp", "fedproto_gbn", "fedtgp_gbn"]
SETTINGS = [("Setting1_M_clean", "M"),
            ("Setting1_M_dev_clean", "M_dev"),
            ("Setting1_M3_clean", "M3")]
SEEDS = [1, 2, 3, 4, 5, 6, 2026, 42, 2048, 3407]
GPUS = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
SLOTS_PER_GPU = 4

os.makedirs(OUT, exist_ok=True)
jobs = []
for method in METHODS:
    for setting, tag in SETTINGS:
        for seed in SEEDS:
            jobs.append((method, setting, seed, "%s_%s_s%s" % (method, tag, seed)))

log_path = os.path.join(OUT, "scheduler.log")
def log(m):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def done(name):
    return os.path.exists(os.path.join(OUT, name, "head_ft.json"))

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
        method, setting, seed, name = jobs[nxt]
        nxt += 1
        if done(name):
            log("SKIP " + name)
            ok += 1
            continue
        gpu = free.pop(0)
        p = subprocess.Popen(["bash", HELPER, method, setting, str(seed), gpu],
                             cwd=ROOT, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        active.append([p, gpu, name])
        log("LAUNCH %s gpu=%s" % (name, gpu))
    time.sleep(8)
    still = []
    for p, gpu, name in active:
        c = p.poll()
        if c is None:
            still.append([p, gpu, name])
        else:
            free.append(gpu)
            if c == 0:
                ok += 1
                log("DONE " + name)
            else:
                bad.append((name, c))
                log("FAIL %s code=%s" % (name, c))
    active = still

log("FINISH ok=%d bad=%d" % (ok, len(bad)))
if bad:
    with open(os.path.join(OUT, "failures.txt"), "w", encoding="utf-8") as f:
        for name, code in bad:
            f.write("%s\t%s\n" % (name, code))
