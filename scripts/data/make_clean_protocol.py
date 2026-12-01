"""把已有协议目录重标准化为“仅在可见类 TRAIN 上拟合 scaler”的干净版本。

原理：原协议数据 x_std 是用 Setting1 全 TRAIN（含后来被隐藏的类）拟合的
StandardScaler（逐位置 mean/std）标准化后的结果。对协议 TRAIN（已只剩可见类）
重新计算逐位置 mean/std，再对 TRAIN/VAL/TEST/SUPPORT 做 x_clean = (x_std - mean_v) / std_v，
在数学上**严格等价于**对原始信号只在可见类 TRAIN 上重新拟合 StandardScaler：
    x_std = (x_raw - μ_o)/σ_o
    mean_v = (μ_v - μ_o)/σ_o, std_v = σ_v/σ_o
    => x_clean = (x_raw - μ_v)/σ_v
隐藏类的 μ_o/σ_o 在代数上抵消，因此不再泄漏隐藏类统计量。

用法：
  python -m scripts.data.make_clean_protocol --data-root .../RotateBearing \
      --protocol Setting1_M --out Setting1_M_clean
  # 支持集（用 M 协议可见 TRAIN 的 scaler）
  python -m scripts.data.make_clean_protocol --data-root .../RotateBearing \
      --protocol Setting1_M --out Setting1_M_clean \
      --support Setting1_M1S --support-out Setting1_M1S_clean
"""

import argparse
import json
import os
import shutil

import numpy as np

SPLITS = ("TRAIN", "VAL", "TEST")


def load_desc(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_desc(path, desc):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(desc, handle, ensure_ascii=False, indent=4)


def fit_scaler(train_inputs):
    """逐位置 mean/std（与 sklearn StandardScaler(ddof=0) 一致）。"""
    x = np.asarray(train_inputs, dtype=np.float64).squeeze(-1)  # [N, L]
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float64)
    return mean.astype(np.float64), std.astype(np.float64)


def transform_inputs(inputs, mean, std):
    arr = np.asarray(inputs, dtype=np.float64)
    shape = arr.shape
    x = arr.squeeze(-1)
    x = (x - mean[None, :]) / std[None, :]
    return x.reshape(shape).astype(np.float64)


def clean_client(src_dir, dst_dir, protocol_name):
    os.makedirs(dst_dir, exist_ok=True)
    train = np.load(os.path.join(src_dir, "TRAIN_inputs.npy"))
    mean, std = fit_scaler(train)
    np.savez(os.path.join(dst_dir, "CLEAN_SCALER.npz"), mean=mean, std=std)
    for split in SPLITS:
        inp_path = os.path.join(src_dir, "%s_inputs.npy" % split)
        if not os.path.exists(inp_path):
            continue
        arr = np.load(inp_path)
        np.save(os.path.join(dst_dir, "%s_inputs.npy" % split),
                transform_inputs(arr, mean, std))
        for suffix in ("labels", "ids"):
            src_file = os.path.join(src_dir, "%s_%s.npy" % (split, suffix))
            if os.path.exists(src_file):
                shutil.copyfile(src_file, os.path.join(dst_dir, "%s_%s.npy" % (split, suffix)))
    desc = load_desc(os.path.join(src_dir, "desc.json"))
    desc["normalize"] = True
    desc["normalization"] = ("StandardScaler fitted on visible-class TRAIN_inputs only "
                             "(clean protocol; hidden-class statistics excluded)")
    desc["clean_protocol"] = {"source": protocol_name,
                              "scaler": "per-position mean/std over visible-class TRAIN",
                              "stats_file": "CLEAN_SCALER.npz"}
    save_desc(os.path.join(dst_dir, "desc.json"), desc)
    # 校验：TRAIN 逐位置均值≈0、标准差≈1，标签/ids 未变
    tr = np.load(os.path.join(dst_dir, "TRAIN_inputs.npy")).squeeze(-1)
    return {"client": os.path.basename(src_dir),
            "train_mean_abs_max": float(np.abs(tr.mean(axis=0)).max()),
            "train_std_dev_max": float(np.abs(tr.std(axis=0) - 1.0).max()),
            "n_train": int(tr.shape[0])}


def clean_support(src_support, dst_support, protocol_dir):
    os.makedirs(dst_support, exist_ok=True)
    for client in sorted(os.listdir(src_support)):
        src_client = os.path.join(src_support, client)
        if not os.path.isdir(src_client):
            continue
        proto_client = os.path.join(protocol_dir, client)
        stats = os.path.join(proto_client, "CLEAN_SCALER.npz")
        if not os.path.exists(stats):
            raise FileNotFoundError("缺少 %s 的 CLEAN_SCALER.npz，请先 clean 主协议" % client)
        sc = np.load(stats)
        mean, std = sc["mean"], sc["std"]
        dst_client = os.path.join(dst_support, client)
        os.makedirs(dst_client, exist_ok=True)
        for name in ("SUPPORT_inputs.npy", "SUPPORT_labels.npy", "SUPPORT_ids.npy",
                     "support_desc.json"):
            src_file = os.path.join(src_client, name)
            if not os.path.exists(src_file):
                continue
            if name == "SUPPORT_inputs.npy":
                arr = np.load(src_file)
                np.save(os.path.join(dst_client, name), transform_inputs(arr, mean, std))
            else:
                shutil.copyfile(src_file, os.path.join(dst_client, name))
        desc_path = os.path.join(dst_client, "support_desc.json")
        if os.path.exists(desc_path):
            desc = load_desc(desc_path)
            desc["normalization"] = ("StandardScaler fitted on visible-class TRAIN_inputs "
                                     "of the clean protocol")
            save_desc(desc_path, desc)
    return {"clients": len([c for c in os.listdir(dst_support)
                            if os.path.isdir(os.path.join(dst_support, c))])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None,
                        help="RotateBearing 根目录（默认读 FEDCOSP_DATA_ROOT）")
    parser.add_argument("--base-dir", default="00Base")
    parser.add_argument("--protocol", required=True, help="源协议目录名，如 Setting1_M")
    parser.add_argument("--out", required=True, help="输出协议目录名，如 Setting1_M_clean")
    parser.add_argument("--support", default=None, help="源支持集目录名，如 Setting1_M1S")
    parser.add_argument("--support-out", default=None, help="输出支持集目录名")
    parser.add_argument("--copy-manifest", action="store_true",
                        help="复制源协议根目录的 MANIFEST.json 等文件")
    args = parser.parse_args()

    root = args.data_root or os.environ.get("FEDCOSP_DATA_ROOT")
    if not root:
        raise SystemExit("需要 --data-root 或 FEDCOSP_DATA_ROOT")
    base = os.path.join(root, args.base_dir)
    src = os.path.join(base, args.protocol)
    dst = os.path.join(base, args.out)
    os.makedirs(dst, exist_ok=True)

    reports = []
    for client in sorted(os.listdir(src)):
        src_client = os.path.join(src, client)
        if not os.path.isdir(src_client):
            continue
        if not os.path.exists(os.path.join(src_client, "TRAIN_inputs.npy")):
            continue
        reports.append(clean_client(src_client, os.path.join(dst, client), args.protocol))

    if args.copy_manifest:
        for name in os.listdir(src):
            src_file = os.path.join(src, name)
            if os.path.isfile(src_file) and name.startswith("MANIFEST"):
                shutil.copyfile(src_file, os.path.join(dst, name))
                with open(os.path.join(dst, name), "r", encoding="utf-8") as handle:
                    manifest = json.load(handle)
                manifest["clean_protocol"] = True
                manifest["normalization"] = ("StandardScaler fitted on visible-class "
                                             "TRAIN_inputs only")
                save_desc(os.path.join(dst, name), manifest)

    summary = {"protocol": args.protocol, "out": args.out, "clients": reports}
    if args.support and args.support_out:
        summary["support"] = clean_support(os.path.join(base, args.support),
                                           os.path.join(base, args.support_out), dst)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
