"""Build federated gearbox datasets with the same preprocessing protocol as the
bearing Setting1 data.

Protocol fixed to the current bearing data:
  * one channel
  * resample to 10 kHz
  * 1024-point windows, stride 0.5
  * chronological 60/20/20 split inside each raw file
  * per-window AWGN on TRAIN only: p=0.5, SNR ~ U(8, 12) dB
  * StandardScaler fitted on TRAIN only
  * per-client class balance (every class capped to the smallest class count)

SAFETY: this script is DRY-RUN by default.  It reads and plans only; it writes
nothing unless ``--execute`` is passed.  The intended workflow is:
  1. review this script and config;
  2. run ``--execute``;
  3. point the training config at ``output_root``.

Examples:
  python scripts/gearbox/prepare_gearbox_federated.py \
      --config configs/gearbox/prepare_setting_g1.json

  python scripts/gearbox/prepare_gearbox_federated.py \
      --config configs/gearbox/prepare_setting_g1.json --execute

Output layout (written only with --execute):
  <output_root>/<ClientName>/
      desc.json
      TRAIN_inputs.npy  TRAIN_labels.npy  TRAIN_ids.npy
      VAL_inputs.npy    VAL_labels.npy    VAL_ids.npy
      TEST_inputs.npy   TEST_labels.npy   TEST_ids.npy
  <output_root>/manifest.json
"""
import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import zipfile
from fractions import Fraction

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler

SPLITS = ("TRAIN", "VAL", "TEST")


# ---------------------------------------------------------------------------
# basic utilities
# ---------------------------------------------------------------------------

def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resample_signal(x, orig_freq, target_freq):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if orig_freq is None or target_freq is None:
        return x
    if abs(float(orig_freq) - float(target_freq)) < 1e-9:
        return x
    ratio = Fraction(float(target_freq) / float(orig_freq)).limit_denominator(100000)
    out = resample_poly(x, ratio.numerator, ratio.denominator)
    return np.asarray(out, dtype=np.float64)


def chronological_split(x, train_ratio=0.6, val_ratio=0.2):
    n = int(x.shape[0])
    a = int(n * train_ratio)
    b = int(n * (train_ratio + val_ratio))
    return x[:a], x[a:b], x[b:]


def make_windows(segment, seq_len, stride):
    step = int(round(seq_len * stride))
    if step <= 0:
        raise ValueError("stride must produce a positive step")
    if segment.shape[0] < seq_len:
        return np.empty((0, seq_len, 1), dtype=np.float64)
    starts = np.arange(0, segment.shape[0] - seq_len + 1, step)
    out = np.stack([segment[s:s + seq_len] for s in starts], axis=0)
    return out[:, :, None].astype(np.float64)


def add_awgn(signal, snr_db, rng):
    signal = np.asarray(signal, dtype=np.float64)
    centered = signal - np.mean(signal)
    sig_power = np.mean(centered ** 2)
    if sig_power < 1e-12:
        return signal.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, math.sqrt(noise_power), size=signal.shape)
    return signal + noise


def random_awgn_windows(windows, mean_snr, snr_range, p, rng):
    out = np.array(windows, copy=True)
    for i in range(out.shape[0]):
        if rng.random() < p:
            snr_db = rng.uniform(mean_snr - snr_range, mean_snr + snr_range)
            out[i, :, 0] = add_awgn(out[i, :, 0], snr_db, rng)
    return out.astype(np.float64, copy=False)


def balance_by_class(inputs, labels, ids, class_names, rng):
    """Cap each class to the smallest per-class count (bearing _BAL style)."""
    counts = [int(np.sum(labels == c)) for c in range(len(class_names))]
    if min(counts) <= 0:
        raise ValueError("a class has zero windows before balancing: %s" % counts)
    per = min(counts)
    keep = []
    for c in range(len(class_names)):
        pos = np.flatnonzero(labels == c)
        chosen = rng.choice(pos, size=per, replace=False)
        keep.append(np.sort(chosen))
    idx = np.sort(np.concatenate(keep))
    return inputs[idx], labels[idx], ids[idx], counts


# ---------------------------------------------------------------------------
# dataset readers
# ---------------------------------------------------------------------------

def read_sdust(path, channel):
    """SDUST .mat: Signal.y_values -> [N, 6] vibration channels."""
    data = loadmat(path)
    if "Signal" not in data:
        raise ValueError("SDUST file has no Signal field: %s" % path)
    signal = data["Signal"][0, 0]
    values = np.asarray(signal["y_values"][0, 0]["values"])
    values = np.squeeze(values)
    if values.ndim == 1:
        values = values[:, None]
    if channel >= values.shape[1]:
        raise IndexError("SDUST channel %d out of range %s" % (channel, values.shape))
    return values[:, channel].astype(np.float64)


def read_hust(path, channel):
    """HUST .txt: header, then columns [time, 4 channels]."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        header = []
        start = None
        for i, line in enumerate(f):
            header.append(line.rstrip("\n"))
            if "Time (seconds) and Data Channels" in line:
                start = i + 1
                break
    if start is None:
        raise ValueError("HUST header marker missing: %s" % path)
    arr = np.loadtxt(path, skiprows=start, usecols=(channel + 1,), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def read_phm_zip(path, channel):
    """PHM zip contains one txt with columns [input accel, output accel, tach]."""
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
        if len(names) != 1:
            raise ValueError("expected exactly one txt in %s, got %s" % (path, names))
        text = zf.read(names[0]).decode("utf-8", errors="ignore")
    arr = np.loadtxt(io.StringIO(text), usecols=(channel,), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64).reshape(-1)


# ---------------------------------------------------------------------------
# dataset file enumerators
# ---------------------------------------------------------------------------

def enumerate_sdust(cfg):
    root = cfg["root"]
    class_map = cfg["classes"]
    token_to_client = {v["token"]: k for k, v in cfg["clients"].items()}
    items = []
    for raw_dir, class_name in class_map.items():
        d = os.path.join(root, raw_dir)
        if not os.path.isdir(d):
            raise FileNotFoundError("SDUST class directory missing: %s" % d)
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".mat"):
                continue
            tokens = fn[:-4].split()
            if len(tokens) < 2:
                raise ValueError("unexpected SDUST filename: %s" % fn)
            token = tokens[1]
            if token not in token_to_client:
                raise ValueError("unexpected SDUST client token %r in %s" % (token, fn))
            items.append({
                "client": token_to_client[token],
                "class": class_name,
                "path": os.path.join(d, fn),
                "source": os.path.relpath(os.path.join(d, fn), root).replace("\\", "/"),
                "runner": "SDUST",
                "read": read_sdust,
            })
    return items


def enumerate_hust(cfg):
    root = cfg["root"]
    class_map = cfg["classes"]
    speed_to_client = {v["speed"]: k for k, v in cfg["clients"].items()}
    items = []
    for fn in sorted(os.listdir(root)):
        if not fn.endswith(".txt"):
            continue
        m = re.match(r"([HBM])_(\d+)_(\d+)\.txt$", fn)
        if not m:
            # variable-speed L0-L4 files are intentionally not used in the
            # fixed five-client plan
            continue
        prefix, speed, _run = m.group(1), m.group(2), m.group(3)
        if speed not in speed_to_client:
            raise ValueError("unexpected HUST speed %r in %s" % (speed, fn))
        if prefix not in class_map:
            raise ValueError("unexpected HUST class %r in %s" % (prefix, fn))
        items.append({
            "client": speed_to_client[speed],
            "class": class_map[prefix],
            "path": os.path.join(root, fn),
            "source": fn,
            "runner": "HUST",
            "read": read_hust,
        })
    return items


def enumerate_phm(cfg):
    root = cfg["root"]
    class_map = cfg["classes"]
    client_lookup = {}
    for cid, spec in cfg["clients"].items():
        client_lookup[(str(spec["speed"]), str(spec["load"]))] = cid
    items = []
    for folder in sorted(os.listdir(root)):
        d = os.path.join(root, folder)
        if not os.path.isdir(d):
            continue
        if folder not in class_map:
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".zip"):
                continue
            m = re.match(r".*_(\d+)hz_(High|Low)_(\d+)\.zip$", fn, re.IGNORECASE)
            if not m:
                raise ValueError("unexpected PHM filename: %s" % fn)
            speed, load, _run = m.group(1), m.group(2).title(), m.group(3)
            key = (speed, load)
            if key not in client_lookup:
                raise ValueError("unexpected PHM client %s in %s" % (key, fn))
            items.append({
                "client": client_lookup[key],
                "class": class_map[folder],
                "path": os.path.join(d, fn),
                "source": "%s/%s" % (folder, fn),
                "runner": "PHM",
                "read": read_phm_zip,
            })
    return items


ENUMERATORS = {
    "SDUST": enumerate_sdust,
    "HUST": enumerate_hust,
    "PHM": enumerate_phm,
}


# ---------------------------------------------------------------------------
# client assembly
# ---------------------------------------------------------------------------

def validate_signal(signal, source):
    if signal.size == 0:
        raise ValueError("empty signal: %s" % source)
    if not np.all(np.isfinite(signal)):
        raise ValueError("NaN/Inf in raw signal: %s" % source)


def _finite(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be numeric" % name)
    if not math.isfinite(value):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return value


def dataset_signature(dcfg, cfg):
    """Dataset-specific configuration that must not change under overwrite."""
    return {
        "channel": int(dcfg["channel"]),
        "orig_freq": float(dcfg["orig_freq"]),
        "valid_channels": [int(v) for v in dcfg["valid_channels"]],
        "classes": dict(dcfg["classes"]),
        "clients": dict(dcfg["clients"]),
        "taxonomy_mode": dcfg.get("taxonomy_mode", "default"),
        "seq_len": int(cfg["seq_len"]),
        "stride": float(cfg["stride"]),
        "target_freq": int(cfg["target_freq"]),
        "split": [float(cfg["train_ratio"]), float(cfg["val_ratio"]),
                  float(cfg["test_ratio"])],
        "snr_train": cfg["snr_train"],
        "snr_range": float(cfg["snr_range"]),
        "snr_p": float(cfg["snr_p"]),
        "seed": int(cfg["seed"]),
    }


def validate_config(cfg):
    for key in ("seq_len", "stride", "train_ratio", "val_ratio", "test_ratio",
                "target_freq", "snr_train", "snr_range", "snr_p"):
        if key not in cfg:
            raise KeyError("config missing %s" % key)
    if int(cfg["seq_len"]) <= 0:
        raise ValueError("seq_len must be positive")
    if not (0.0 < _finite(cfg["stride"], "stride") <= 1.0):
        raise ValueError("stride must be in (0, 1]")
    total = sum(_finite(cfg[k], k) for k in
                ("train_ratio", "val_ratio", "test_ratio"))
    if abs(total - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1, got %.12f" % total)
    for name in ("train_ratio", "val_ratio", "test_ratio"):
        if _finite(cfg[name], name) <= 0:
            raise ValueError("%s must be positive" % name)
    if _finite(cfg["target_freq"], "target_freq") <= 0:
        raise ValueError("target_freq must be positive")
    if cfg["snr_train"] is not None:
        _finite(cfg["snr_train"], "snr_train")
    if _finite(cfg["snr_range"], "snr_range") < 0:
        raise ValueError("snr_range must be >= 0")
    p = _finite(cfg["snr_p"], "snr_p")
    if not (0.0 <= p <= 1.0):
        raise ValueError("snr_p must be in [0, 1]")
    for name, dcfg in cfg["datasets"].items():
        valid = dcfg.get("valid_channels")
        if not valid:
            raise KeyError("%s missing valid_channels" % name)
        if int(dcfg["channel"]) not in [int(v) for v in valid]:
            raise ValueError("%s channel=%d not in valid_channels=%s" %
                             (name, int(dcfg["channel"]), valid))
        if _finite(dcfg["orig_freq"], name + ".orig_freq") <= 0:
            raise ValueError("%s orig_freq must be positive" % name)


def build_client(client_id, class_names, items, cfg, dataset_cfg, rng):
    seen = {s: {"inputs": [], "labels": [], "ids": []} for s in SPLITS}
    class_files = {name: [] for name in class_names}
    source_ids = {}
    class_index = {name: i for i, name in enumerate(class_names)}
    for item in items:
        cls = item["class"]
        if cls not in class_index:
            raise ValueError("unknown class %r for client %s" % (cls, client_id))
        label = class_index[cls]
        signal = item["read"](item["path"], dataset_cfg["channel"])
        validate_signal(signal, item["source"])
        # Split in the ORIGINAL time domain first.  Resampling each split
        # separately prevents the polyphase filter from using samples that
        # belong to the neighboring split.
        chunks = chronological_split(signal, cfg["train_ratio"], cfg["val_ratio"])
        for split, chunk in zip(SPLITS, chunks):
            chunk = resample_signal(chunk, dataset_cfg["orig_freq"], cfg["target_freq"])
            windows = make_windows(chunk, cfg["seq_len"], cfg["stride"])
            if windows.shape[0] == 0:
                raise ValueError("zero windows: client=%s file=%s split=%s" % (
                    client_id, item["source"], split))
            if split == "TRAIN" and cfg["snr_train"] is not None:
                windows = random_awgn_windows(
                    windows, cfg["snr_train"], cfg["snr_range"], cfg["snr_p"], rng)
            seen[split]["inputs"].append(windows)
            seen[split]["labels"].append(np.full(windows.shape[0], label, dtype=np.int32))
            seen[split]["ids"].append(np.full(windows.shape[0], item["source"], dtype=object))
        class_files[cls].append(item["source"])
        source_ids[item["source"]] = item["source"]

    result = {}
    counts_before = {}
    counts_after = {}
    for split in SPLITS:
        inputs = np.concatenate(seen[split]["inputs"], axis=0)
        labels = np.concatenate(seen[split]["labels"], axis=0).astype(np.int32)
        ids = np.concatenate(seen[split]["ids"], axis=0).astype(str)
        counts_before[split] = [int(np.sum(labels == c)) for c in range(len(class_names))]
        if cfg["balance"] == "class":
            inputs, labels, ids, _ = balance_by_class(
                inputs, labels, ids, class_names, rng)
        counts_after[split] = [int(np.sum(labels == c)) for c in range(len(class_names))]
        result[split] = (inputs, labels, ids)

    # Match the bearing protocol: fit StandardScaler on TRAIN only, then apply
    # the same scaler to VAL/TEST.  Never fit on VAL/TEST.
    scaler_stats = None
    if cfg["normalize"]:
        scaler = StandardScaler()
        scaler.fit(result["TRAIN"][0].squeeze(-1))
        scaler_stats = {
            "mean": scaler.mean_.astype(np.float64).tolist(),
            "scale": scaler.scale_.astype(np.float64).tolist(),
        }
        for split in SPLITS:
            inputs, labels, ids = result[split]
            inputs = np.expand_dims(scaler.transform(inputs.squeeze(-1)), axis=-1)
            result[split] = (inputs.astype(np.float64), labels, ids)
    return result, counts_before, counts_after, class_files, source_ids, scaler_stats


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------

def replace_dir(tmp_dir, out_dir):
    """Stage a client directory, then swap it into place.

    Recovery rule: if a previous run crashed after renaming ``out_dir`` to
    ``out_dir.old`` but before moving ``tmp_dir`` in, ``out_dir`` is missing
    and ``.old`` is the only copy.  Restore it first; never delete it blindly.
    """
    backup = out_dir + ".old"
    if os.path.isdir(backup):
        if os.path.isdir(out_dir):
            # Previous transaction completed; the backup is stale.
            shutil.rmtree(backup)
        else:
            # Previous transaction was interrupted after the rename.
            os.replace(backup, out_dir)
    if os.path.isdir(out_dir):
        os.replace(out_dir, backup)
    try:
        os.replace(tmp_dir, out_dir)
    except Exception:
        if os.path.isdir(backup) and not os.path.isdir(out_dir):
            os.replace(backup, out_dir)
        raise
    if os.path.isdir(backup):
        shutil.rmtree(backup)


def save_client(out_dir, client_id, raw_client_name, source_group, result,
                class_names, cfg, dataset_cfg, counts_before, counts_after,
                class_files, source_ids, scaler_stats):
    os.makedirs(out_dir, exist_ok=True)
    for split in SPLITS:
        inputs, labels, ids = result[split]
        np.save(os.path.join(out_dir, split + "_inputs.npy"), inputs)
        np.save(os.path.join(out_dir, split + "_labels.npy"), labels)
        np.save(os.path.join(out_dir, split + "_ids.npy"), ids)

    desc = {
        "name": client_id,
        "source_group": source_group,
        "raw_client_name": raw_client_name,
        "dataset": dataset_cfg["dataset_name"],
        "task": "gearbox_" + raw_client_name,
        "class_names": class_names,
        "normal_local_index": 0,
        "seen_class_ids": list(range(len(class_names))),
        "equal_length": True,
        "seq_len": int(cfg["seq_len"]),
        "num_nodes": 1,
        "num_features": 1,
        "shape": "[num_samples, seq_len, num_features]",
        "missing": False,
        "filling_missing": "NA",
        "norm_each_channel": True,
        "target_freq": cfg["target_freq"],
        "orig_freq": dataset_cfg["orig_freq"],
        "snr_tested": cfg["snr_train"],
        "stride": cfg["stride"],
        "split": {
            "train_ratio": cfg["train_ratio"],
            "val_ratio": cfg["val_ratio"],
            "test_ratio": cfg["test_ratio"],
            "mode": "chronological split within each raw file",
        },
        "normalize": cfg["normalize"],
        "normalization": "StandardScaler fitted on TRAIN_inputs.squeeze(-1)",
        "scaler": scaler_stats,
        "sampling_rate_tag": cfg["target_freq"],
        "channel": dataset_cfg["channel"],
        "balance": cfg["balance"],
        "class_files": class_files,
        "source_ids": source_ids,
        "snr_train": cfg["snr_train"],
        "snr_test": None,
        "awgn_granularity": "per_window",
        "noise_policy": "TRAIN-only per-window AWGN; VAL/TEST clean",
        "counts_before_balance": counts_before,
        "counts_after_balance": counts_after,
    }
    with open(os.path.join(out_dir, "desc.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(desc, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--datasets", default="SDUST,HUST,PHM",
                    help="comma-separated subset of SDUST,HUST,PHM")
    ap.add_argument("--execute", action="store_true",
                    help="actually write .npy/desc.json; default is read-only dry run")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow writing into a non-empty output root")
    ap.add_argument("--output-root", default=None,
                    help="override config output_root")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.output_root:
        cfg["output_root"] = args.output_root
    requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
    for name in requested:
        if name not in cfg["datasets"]:
            raise ValueError("dataset %s not in config" % name)
    validate_config(cfg)

    if args.execute:
        root = cfg["output_root"]
        if os.path.isdir(root) and os.listdir(root) and not args.overwrite:
            raise SystemExit("output root is not empty: %s (use --overwrite)" % root)
        os.makedirs(root, exist_ok=True)
    else:
        print("[DRY RUN] no files will be written")

    # Stable flat ClientN ids over the FULL config, so a partial run
    # (--datasets HUST) keeps the same ClientN as a full run.
    all_pairs = []
    for ds_name, ds_cfg in cfg["datasets"].items():
        for raw_name in ds_cfg["clients"]:
            all_pairs.append((ds_name, raw_name))
    client_id_map = {"%s/%s" % pair: "Client%d" % (i + 1)
                     for i, pair in enumerate(all_pairs)}

    manifest_path = os.path.join(cfg["output_root"], "manifest.json")
    if args.execute and os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {"datasets": {}}
    new_protocol = {
        "seq_len": cfg["seq_len"],
        "stride": cfg["stride"],
        "split": [cfg["train_ratio"], cfg["val_ratio"], cfg["test_ratio"]],
        "target_freq": cfg["target_freq"],
        "snr_train": cfg["snr_train"],
        "snr_range": cfg["snr_range"],
        "snr_p": cfg["snr_p"],
        "normalize": cfg["normalize"],
        "balance": cfg["balance"],
        "seed": cfg["seed"],
    }
    if args.execute:
        old_protocol = manifest.get("protocol")
        if old_protocol is not None and old_protocol != new_protocol:
            raise SystemExit(
                "protocol mismatch against existing output; use a new output root "
                "or rebuild the whole SettingG1")
        old_map = manifest.get("client_id_map")
        if old_map is not None and old_map != client_id_map:
            raise SystemExit(
                "client_id_map mismatch against existing output; use a new output root")
    manifest["protocol"] = new_protocol
    manifest["client_id_map"] = client_id_map
    dataset_signatures = {
        name: dataset_signature(cfg["datasets"][name], cfg)
        for name in requested
    }
    if args.execute:
        for name, sig in dataset_signatures.items():
            old_ds = manifest.get("datasets", {}).get(name)
            if old_ds is None:
                continue
            old_sig = old_ds.get("config")
            if old_sig is None or old_sig != sig:
                raise SystemExit(
                    "dataset config mismatch for %s against existing output; "
                    "use a new output root or rebuild the whole setting" % name)

    for dataset_name in requested:
        dcfg = cfg["datasets"][dataset_name]
        items_all = ENUMERATORS[dataset_name](dcfg)
        # deterministic ordering by client/class/source
        items_all.sort(key=lambda x: (x["client"], x["class"], x["source"]))
        clients = list(dcfg["clients"].keys())
        class_names = list(dict.fromkeys(dcfg["classes"].values()))
        print("=" * 80)
        print("%s: %d raw files, %d clients, %d classes" % (
            dataset_name, len(items_all), len(clients), len(class_names)))

        ds_manifest = {"clients": {}, "raw_files": len(items_all),
                       "taxonomy_mode": dcfg.get("taxonomy_mode", "default"),
                       "config": dataset_signatures[dataset_name]}
        for cid in clients:
            client_items = [x for x in items_all if x["client"] == cid]
            if not client_items:
                raise ValueError("client %s has no files" % cid)
            global_id = client_id_map["%s/%s" % (dataset_name, cid)]
            print("  %-16s -> %-8s raw files=%d" % (cid, global_id, len(client_items)))
            ds_manifest["clients"][global_id] = {
                "raw_client_name": cid,
                "raw_files": len(client_items),
                "class_names": class_names,
            }
            if not args.execute:
                continue

            stable = int(hashlib.sha1(cid.encode("utf-8")).hexdigest()[:8], 16) % 100000
            rng = np.random.default_rng(cfg["seed"] + stable)
            result, before, after, class_files, source_ids, scaler_stats = build_client(
                cid, class_names, client_items, cfg, dcfg, rng)
            out_dir = os.path.join(cfg["output_root"], global_id)
            tmp_dir = out_dir + ".tmp"
            if os.path.isdir(tmp_dir):
                shutil.rmtree(tmp_dir)
            save_client(tmp_dir, global_id, cid, dataset_name, result, class_names,
                        cfg, dcfg, before, after, class_files, source_ids, scaler_stats)
            replace_dir(tmp_dir, out_dir)
            ds_manifest["clients"][global_id].update({
                "counts_before_balance": before,
                "counts_after_balance": after,
            })
            print("    -> %s" % out_dir)

        manifest["datasets"][dataset_name] = ds_manifest

    if args.execute:
        # Atomic replace: never leave a half-written root manifest.
        tmp_path = manifest_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, manifest_path)
        print("saved manifest:", manifest_path)
    else:
        print("[DRY RUN] code path complete; no data written")


if __name__ == "__main__":
    main()
