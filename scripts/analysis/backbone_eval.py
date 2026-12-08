"""Helpers for backbone-aware evaluation of v2 checkpoints.

Training summaries record the resolved backbone name and model params.  Eval
scripts must restore both before constructing the model; otherwise a ResNet
checkpoint can be silently loaded into a SmallCNN with strict=False.
"""
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def restore_backbone(cfg, run_dir, override=None):
    """Apply the checkpoint's backbone name/params to a config.

    Resolution order: CLI override > training summary > config default.
    """
    summary_path = os.path.join(REPO, run_dir, "summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        name = summary.get("backbone")
        if name:
            cfg.setdefault("model", {})["backbone"] = str(name)
        params = summary.get("backbone_params") or {}
        if params:
            cfg.setdefault("model", {}).setdefault("params", {}).update(params)
        effective = summary.get("backbone_effective") or {}
        kwargs = effective.get("kwargs") or {}
        if kwargs:
            cfg.setdefault("model", {}).setdefault("params", {})["backbone_kwargs"] = dict(kwargs)
    if override:
        cfg.setdefault("model", {})["backbone"] = str(override)
    return cfg


def check_backbone_coverage(model, state):
    """Ensure every backbone tensor of the model exists in the checkpoint slice."""
    model_keys = set(model.state_dict().keys())
    missing = [k for k in model_keys if k.startswith("backbone.") and k not in state]
    if missing:
        raise RuntimeError(
            "backbone checkpoint missing keys: %s. "
            "The checkpoint was probably trained with a different backbone."
            % (missing[:8],))
    return state


def check_backbone_load(result):
    """Raise if a checkpoint supplied backbone tensors the model did not use."""
    bad = [k for k in getattr(result, "unexpected_keys", []) if k.startswith("backbone.")]
    if bad:
        raise RuntimeError(
            "backbone checkpoint mismatch; unexpected keys: %s. "
            "Restore --backbone / backbone_kwargs from the training summary."
            % (bad[:8],))
    return result
