"""Verify the rebuilt RotateBearing Setting1 / masks / clean protocols.

Checks (read-only):
  1. Setting1 client inventory, class names, shapes, finite values.
  2. Unified processing metadata in desc.json.
  3. Mask manifests: all checks true; TRAIN/VAL only visible classes; TEST all classes.
  4. Clean protocol: CLEAN_SCALER exists; visible TRAIN is standardized (~0 mean, ~1 std);
     no hidden classes in TRAIN/VAL; TEST finite.
  5. Static check: process.py files use per-window AWGN, no TEST-only AWGN.
Exit code 1 on any hard failure.
"""
import json
import os
import re
import sys

import numpy as np

ROOT = r"E:\Code\RotateBearing"
BASE = os.path.join(ROOT, "00Base")
SETTING = os.path.join(BASE, "Setting1")

EXPECTED = {
    "Client1": 4, "Client2": 4, "Client3": 4, "Client4": 4,
    "Client5": 5, "Client6": 5,
    "Client7": 10, "Client8": 10, "Client9": 10,
    "Client10": 9, "Client11": 9, "Client12": 9,
    "Client13": 9, "Client14": 9,
}
MASK_SEEDS = {"Setting1_M": 3407, "Setting1_M_dev": 2025, "Setting1_M3": 7777}
FAIL = []
WARN = []


def check(ok, msg):
    if ok:
        print("  OK  ", msg)
    else:
        print("  FAIL", msg)
        FAIL.append(msg)


def load(path):
    return np.load(path, mmap_mode="r")


def audit_setting():
    print("\n== Setting1 inventory ==")
    for client, k in EXPECTED.items():
        d = os.path.join(SETTING, client)
        check(os.path.isdir(d), "%s exists" % client)
        if not os.path.isdir(d):
            continue
        desc = json.load(open(os.path.join(d, "desc.json"), encoding="utf-8"))
        check(len(desc["class_names"]) == k, "%s classes=%d" % (client, len(desc["class_names"])))
        for split in ("TRAIN", "VAL", "TEST"):
            x = load(os.path.join(d, "%s_inputs.npy" % split))
            y = load(os.path.join(d, "%s_labels.npy" % split))
            n = x.shape[0]
            check(n == len(y) and n > 0, "%s %s n=%d" % (client, split, n))
            check(bool(np.isfinite(np.asarray(x[:8], dtype=np.float32)).all()),
                  "%s %s finite sample" % (client, split))
        check(desc.get("snr_train") == 10.0, "%s snr_train=10" % client)
        check(desc.get("snr_test") is None, "%s snr_test=None" % client)
        check(desc.get("awgn_granularity") == "per_window", "%s per_window AWGN" % client)
        check(desc.get("noise_policy", "").startswith("TRAIN-only"),
              "%s noise policy TRAIN-only" % client)


def audit_masks():
    print("\n== Masks ==")
    for name, seed in MASK_SEEDS.items():
        d = os.path.join(BASE, name)
        check(os.path.isdir(d), "%s exists" % name)
        if not os.path.isdir(d):
            continue
        mpath = os.path.join(d, "MANIFEST.json")
        check(os.path.exists(mpath), "%s MANIFEST exists" % name)
        if not os.path.exists(mpath):
            continue
        m = json.load(open(mpath, encoding="utf-8"))
        check(m.get("seed") == seed, "%s seed=%s" % (name, seed))
        checks = m.get("checks", {})
        bool_ok = all(bool(v) for k, v in checks.items() if k != "details")
        details = checks.get("details") or []
        check(bool_ok and not details, "%s manifest checks all true" % name)
        for group in m["groups"].values():
            for client, info in group.get("clients", {}).items():
                hidden = set(int(v) for v in info.get("hidden", []))
                seen = set(int(v) for v in info.get("seen", []))
                k = int(group["num_classes"])
                check(seen | hidden == set(range(k)),
                      "%s %s seen|hidden=all" % (name, client))
                for split in ("TRAIN", "VAL"):
                    y = np.load(os.path.join(d, client, "%s_labels.npy" % split))
                    present = set(int(v) for v in np.unique(y))
                    check(present == seen,
                          "%s %s %s labels=seen" % (name, client, split))
                    check(not (present & hidden),
                          "%s %s %s hidden absent" % (name, client, split))
                y = np.load(os.path.join(d, client, "TEST_labels.npy"))
                check(set(int(v) for v in np.unique(y)) == set(range(k)),
                      "%s %s TEST all classes" % (name, client))
                check(all(os.path.exists(os.path.join(d, client, f))
                          for f in ("TRAIN_inputs.npy", "VAL_inputs.npy", "TEST_inputs.npy")),
                      "%s %s arrays exist" % (name, client))


def audit_clean():
    print("\n== Clean protocols ==")
    for protocol in MASK_SEEDS:
        d = os.path.join(BASE, protocol + "_clean")
        check(os.path.isdir(d), "%s exists" % (protocol + "_clean"))
        if not os.path.isdir(d):
            continue
        m = json.load(open(os.path.join(BASE, protocol, "MANIFEST.json"), encoding="utf-8"))
        for group in m["groups"].values():
            for client, info in group.get("clients", {}).items():
                cdir = os.path.join(d, client)
                sp = os.path.join(cdir, "CLEAN_SCALER.npz")
                check(os.path.exists(sp), "%s %s CLEAN_SCALER" % (protocol, client))
                tr = np.load(os.path.join(cdir, "TRAIN_inputs.npy"))
                mean = float(tr.mean())
                std = float(tr.std())
                check(abs(mean) < 0.05 and abs(std - 1.0) < 0.05,
                      "%s %s clean train mean/std=%.3f/%.3f" % (protocol, client, mean, std))
                seen = set(int(v) for v in info.get("seen", []))
                y = np.load(os.path.join(cdir, "TRAIN_labels.npy"))
                check(set(int(v) for v in np.unique(y)) == seen,
                      "%s %s clean train seen only" % (protocol, client))
                te = np.load(os.path.join(cdir, "TEST_inputs.npy"))
                check(bool(np.isfinite(np.asarray(te[:8], dtype=np.float32)).all()),
                      "%s %s clean test finite" % (protocol, client))


def audit_static():
    print("\n== Static processing pattern ==")
    paths = {
        "CWRU": os.path.join(ROOT, "CWRU", "process.py"),
        "SEU": os.path.join(ROOT, "SEU", "process.py"),
        "SDUST": os.path.join(ROOT, "SDUST", "process.py"),
        "HUST": os.path.join(ROOT, "HUST", "process.py"),
    }
    for name, p in paths.items():
        t = open(p, encoding="utf-8").read()
        check("random_awgn_augmentation_windows" in t, "%s uses per-window AWGN" % name)
        check("add_awgn(test_data" not in t, "%s has no TEST-only AWGN" % name)
        # old pre-window call should be gone
        check("train_data = random_awgn_augmentation(" not in t,
              "%s no segment-level AWGN" % name)
    seu = open(paths["SEU"], encoding="utf-8").read()
    check("trim_start" in seu and "args.trim_start" in seu, "SEU supports trim_start")
    check("x[int(len(x) * trim" not in seu, "SEU trim uses matdata (expected)")
    utils = open(os.path.join(ROOT, "utils.py"), encoding="utf-8").read()
    check("def random_awgn_augmentation_windows" in utils,
          "utils has per-window augmentation")


if __name__ == "__main__":
    audit_setting()
    audit_masks()
    audit_clean()
    audit_static()
    print("\n== SUMMARY ==")
    print("FAIL=%d WARN=%d" % (len(FAIL), len(WARN)))
    if FAIL:
        for msg in FAIL[:20]:
            print("  FAIL:", msg)
        sys.exit(1)
    print("  all checks passed")
