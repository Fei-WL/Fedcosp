#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FedCoSP 第一阶段（代码迁移）验收脚本。

检查 IMPLEMENTATION_PLAN.md §4「第一步：迁移已有代码」的两条迁移完成条件：

  1. 完整迁移清单可追溯：逐个校验 MIGRATION_MANIFEST.json 中 94 个文件的
     SHA-256 与 git blob 哈希；给出 --source-repo 时再与来源提交的对象比对。
  2. 上游分类入口的 import 能在新工程解析：扫描全部迁移模块，并检查
     exp.exp_classification 的依赖闭包与 Exp_Classification 符号。
  3. 附带工程自检：用 run.py 的真实 argparse 默认值构造分类模型，在随机张量上
     做一次前向，检查 [B, L, C] + padding_mask -> [B, K] 的调用协议。

本脚本不使用任何数据集、不训练、不产生实验结果，只做工程检查。
运行环境无关：本地 Windows（base Anaconda）与 A6000（conda torch 环境）共用同一份代码。

用法::

    python tests/verify_phase1_migration.py
    python tests/verify_phase1_migration.py --source-repo /home/fwl/Project/time-series-lib
    python tests/verify_phase1_migration.py --device cpu
"""

import sys

sys.dont_write_bytecode = True  # 不在仓库里生成 __pycache__

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "MIGRATION_MANIFEST.json")
SOURCE_COMMIT = "001f421bb716e0f48112fba2505f9359b468703b"

# 迁移时已确认、且不在分类入口闭包内的模块；它们导入失败不算本轮验收失败。
EXPECTED_IMPORT_FAILURES = {
    "models.Roformer": "上游文件使用 transformers 包内部相对导入，脱离 transformers 无法独立导入",
    "utils.ADFtest": "依赖 arch，requirements.txt 未声明，迁移代码中无引用",
}

# 这 6 个非分类 exp 模块未迁移。2026-10-11 起 run.py 已不再 import 它们
# （见 MIGRATION_MANIFEST.json 的 deviations），run.py 只驱动分类任务。
RUN_PY_MISSING_MODULES = [
    "exp.exp_long_term_forecasting",
    "exp.exp_imputation",
    "exp.exp_short_term_forecasting",
    "exp.exp_anomaly_detection",
    "exp.exp_classification_cl",
    "exp.exp_classification_v2",
]

CLOSURE_TARGETS = [
    "exp.exp_basic",
    "exp.exp_classification",
    "data_provider.data_factory",
    "utils.tools",
    "utils.losses",
    "models",
]

SHAPE_MODELS = ["CNNLSTM", "WDCNN", "Transformer", "PatchTST", "iTransformer"]


def git_blob_sha1(data):
    """git 存储对象使用的 blob 哈希（sha1("blob <len>\\0" + data)）。"""
    header = b"blob " + str(len(data)).encode("ascii") + b"\x00"
    return hashlib.sha1(header + data).hexdigest()


def section(title):
    print("")
    print("=" * 72)
    print(title)
    print("=" * 72)


def check_environment(device):
    import platform

    import torch

    print("python      :", platform.python_version(), "->", sys.executable)
    print("platform    :", platform.platform())
    print("torch       :", torch.__version__)
    print("torch cuda  :", torch.version.cuda)
    print("cuda avail  :", torch.cuda.is_available())
    print("device count:", torch.cuda.device_count())
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        print("  gpu %d     : %s  free %.1f GiB / %.1f GiB"
              % (index, torch.cuda.get_device_name(index), free / 2 ** 30, total / 2 ** 30))
    print("selected    :", device)
    if device.type == "cuda":
        print("device name :", torch.cuda.get_device_name(device))


def pick_device(spec):
    import torch

    if spec == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if spec != "auto":
        return torch.device(spec)
    best = max(range(torch.cuda.device_count()),
               key=lambda i: torch.cuda.mem_get_info(i)[0])
    return torch.device("cuda:%d" % best)


def check_manifest(source_repo, commit):
    """校验迁移清单：目标文件字节、来源提交对象、来源仓库（可选）。"""
    with io.open(MANIFEST_PATH, encoding="utf-8") as handle:
        manifest = json.load(handle)
    entries = manifest["files"]
    deviations = dict((item["path"], item) for item in manifest.get("deviations", []))
    removed = set()
    for item in manifest.get("removals", []):
        removed.update(entry["path"] for entry in item["files"])
    print("manifest    :", MANIFEST_PATH)
    print("source commit:", manifest["source"]["commit"])
    print("entries     :", len(entries))
    print("已删除      :", len(removed))

    problems = []
    normalized = []
    deviated = []
    for entry in entries:
        rel = entry["target_path"]
        path = os.path.join(ROOT, rel.replace("/", os.sep))
        if rel in removed:
            if os.path.exists(path):
                problems.append("REMOVED BUT PRESENT %s" % rel)
            continue
        if not os.path.isfile(path):
            problems.append("MISSING %s" % rel)
            continue
        # 迁移之后经确认改过的文件，按 deviations 里记录的当前值校验
        record = deviations.get(rel, {}).get("current", entry)
        with open(path, "rb") as handle:
            data = handle.read()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == record["sha256"]:
                normalized.append(rel)          # CRLF 检出，内容一致
                data = data.replace(b"\r\n", b"\n")
            else:
                problems.append("SHA256 MISMATCH %s" % rel)
                continue
        if git_blob_sha1(data) != record["git_blob_sha1"]:
            problems.append("BLOB MISMATCH %s" % rel)
        if rel in deviations:
            deviated.append(rel)

    present = len(entries) - len(removed) - len([p for p in problems if p.startswith("MISSING")])
    print("sha256 ok   : %d/%d 个仍存在的迁移文件" % (present, len(entries) - len(removed)))
    if removed:
        print("按 removals 已删除: %d 个（原因见 manifest.removals）" % len(removed))
    for rel in deviated:
        print("迁移后有意偏离: %s（按 manifest.deviations 校验）" % rel)
    if normalized:
        print("crlf-normalized (内容一致，仅检出换行不同): %d 个，例如 %s"
              % (len(normalized), normalized[0]))

    if source_repo:
        print("-" * 72)
        print("source repo :", source_repo)
        try:
            resolved = subprocess.check_output(
                ["git", "-C", source_repo, "rev-parse", "--verify", commit + "^{commit}"],
                stderr=subprocess.STDOUT).decode("utf-8").strip()
            print("resolved    :", resolved)
        except subprocess.CalledProcessError as exc:
            problems.append("SOURCE COMMIT UNRESOLVED %s (%s)"
                            % (commit, exc.output.decode("utf-8", "replace").strip()))
            resolved = None
        if resolved:
            tree = {}
            raw = subprocess.check_output(
                ["git", "-C", source_repo, "ls-tree", "-r", commit]).decode("utf-8")
            for line in raw.splitlines():
                meta, path = line.split("\t", 1)
                _mode, _type, blob = meta.split()
                tree[path] = blob
            diff = [e["source_path"] for e in entries
                    if tree.get(e["source_path"]) != e["git_blob_sha1"]]
            print("source blobs: %d/%d 与来源提交一致" % (len(entries) - len(diff), len(entries)))
            for path in diff:
                problems.append("SOURCE BLOB DIFF %s" % path)

    for problem in problems:
        print("  !! %s" % problem)
    return not problems


def all_migrated_modules():
    modules = []
    for base in ("models", "layers", "utils", "data_provider", "exp"):
        for name in sorted(os.listdir(os.path.join(ROOT, base))):
            if not name.endswith(".py"):
                continue
            stem = name[:-3]
            modules.append(base if stem == "__init__" else "%s.%s" % (base, stem))
    return modules


def check_imports():
    modules = all_migrated_modules()
    failures = {}
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            failures[name] = "%s: %s" % (type(exc).__name__, exc)

    unexpected = sorted(m for m in failures if m not in EXPECTED_IMPORT_FAILURES)
    known = sorted(m for m in failures if m in EXPECTED_IMPORT_FAILURES)
    print("imported    : %d/%d" % (len(modules) - len(failures), len(modules)))
    for name in known:
        print("  已知缺口   : %s -> %s" % (name, failures[name]))
        print("               %s" % EXPECTED_IMPORT_FAILURES[name])
    for name in unexpected:
        print("  !! 非预期失败: %s -> %s" % (name, failures[name]))
    return not unexpected


def check_closure():
    ok = True
    for name in CLOSURE_TARGETS:
        try:
            importlib.import_module(name)
            print("  ok   %s" % name)
        except Exception as exc:  # noqa: BLE001
            ok = False
            print("  FAIL %s -> %s: %s" % (name, type(exc).__name__, exc))
    try:
        from exp.exp_classification import Exp_Classification  # noqa: F401
        print("  ok   exp.exp_classification.Exp_Classification")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print("  FAIL Exp_Classification -> %s: %s" % (type(exc).__name__, exc))

    try:
        importlib.import_module("run")
        print("  note import run 成功（上游单机入口可整体导入）")
    except Exception as exc:  # noqa: BLE001
        print("  note import run 失败（已知限制）: %s: %s" % (type(exc).__name__, exc))
        print("       未迁移的模块: %s" % ", ".join(RUN_PY_MISSING_MODULES))
    return ok


def load_run_args():
    """只执行 run.py 里的 argparse 段，取得上游真实默认参数。"""
    with io.open(os.path.join(ROOT, "run.py"), encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    start = next(i for i, l in enumerate(lines) if "parser = argparse.ArgumentParser" in l)
    stop = next(i for i, l in enumerate(lines) if "args = parser.parse_args()" in l)
    body = [l[4:] if l.startswith("    ") else l for l in lines[start:stop]]
    namespace = {"__name__": "run_parser_section", "argparse": argparse}
    exec(compile("\n".join(body), "run.py[parser]", "exec"), namespace)
    args, _unknown = namespace["parser"].parse_known_args([
        "--task_name", "classification", "--is_training", "0",
        "--model_id", "phase1_probe", "--model", "CNNLSTM", "--data", "CWRU"])
    return args


def check_shapes(device, batch_size, seq_len, channels, num_class):
    import torch

    args = load_run_args()
    args.task_name = "classification"
    args.seq_len = seq_len
    args.enc_in = channels
    args.num_class = num_class
    args.batch_size = batch_size
    args.use_gpu = device.type == "cuda"
    args.use_multi_gpu = False
    args.gpu = device.index or 0

    ok = True
    for name in SHAPE_MODELS:
        try:
            module = importlib.import_module("models.%s" % name)
            model = module.Model(args).float().to(device).eval()
            x = torch.randn(batch_size, seq_len, channels, device=device)
            mask = torch.ones(batch_size, seq_len, device=device)
            with torch.no_grad():
                out = model(x, mask, None, None)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            good = tuple(logits.shape) == (batch_size, num_class)
            ok = ok and good
            print("  %-18s %s -> %s   tuple=%-5s %s"
                  % (name, tuple(x.shape), tuple(logits.shape),
                     isinstance(out, (tuple, list)), "ok" if good else "SHAPE MISMATCH"))
        except Exception as exc:  # noqa: BLE001
            ok = False
            print("  %-18s FAIL %s: %s" % (name, type(exc).__name__, exc))
            traceback.print_exc()
    return ok


def main():
    parser = argparse.ArgumentParser(description="FedCoSP 第一阶段迁移验收")
    parser.add_argument("--source-repo", default=None,
                        help="来源仓库路径；给出时额外与来源提交对象比对")
    parser.add_argument("--source-commit", default=SOURCE_COMMIT)
    parser.add_argument("--device", default="auto",
                        help="auto | cpu | cuda | cuda:N（auto 选显存最空闲的 GPU）")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--num-class", type=int, default=2)
    args = parser.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    device = pick_device(args.device)

    section("运行环境")
    check_environment(device)

    section("检查 1/3 迁移清单可追溯")
    manifest_ok = check_manifest(args.source_repo, args.source_commit)

    section("检查 2/3 迁移模块导入与分类入口闭包")
    imports_ok = check_imports()
    print("-" * 72)
    closure_ok = check_closure()

    section("检查 3/3 分类输入协议自检 [B,L,C] + padding_mask -> [B,K]")
    shapes_ok = check_shapes(device, args.batch_size, args.seq_len,
                             args.channels, args.num_class)

    section("结论")
    for name, passed in (("迁移清单可追溯", manifest_ok),
                         ("迁移模块导入", imports_ok),
                         ("分类入口闭包", closure_ok),
                         ("分类输入协议", shapes_ok)):
        print("  %-16s %s" % (name, "PASS" if passed else "FAIL"))
    verdict = manifest_ok and imports_ok and closure_ok and shapes_ok
    print("")
    print("VERDICT:", "PASS" if verdict else "FAIL")
    print("（工程自检，不使用数据集、不训练，不能作为实验结果）")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
