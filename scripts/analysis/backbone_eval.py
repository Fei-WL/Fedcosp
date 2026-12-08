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
        # New summaries write both top-level and config_effective; old/partial
        # summaries may only have the nested copy.
        nested = summary.get("config_effective") or {}
        name = summary.get("backbone") or nested.get("backbone")
        if name:
            cfg.setdefault("model", {})["backbone"] = str(name)
        params = (summary.get("backbone_params")
                  or nested.get("backbone_params") or {})
        if params:
            cfg.setdefault("model", {}).setdefault("params", {}).update(params)
        effective = (summary.get("backbone_effective")
                     or nested.get("backbone_effective") or {})
        kwargs = effective.get("kwargs") or {}
        if kwargs:
            cfg.setdefault("model", {}).setdefault("params", {})["backbone_kwargs"] = dict(kwargs)
    if override:
        cfg.setdefault("model", {})["backbone"] = str(override)
    return cfg


def check_backbone_coverage(model, *states):
    """Ensure every backbone tensor exists in the checkpoint slices.

    ``split_state`` keeps BN running stats (and ``num_batches_tracked``) in the
    private slice when ``share_bn_buffers`` is false, so shared+private must be
    checked together.
    """
    present = set()
    for state in states:
        present.update(state.keys())
    model_keys = set(model.state_dict().keys())
    missing = [k for k in model_keys if k.startswith("backbone.") and k not in present]
    if missing:
        raise RuntimeError(
            "backbone checkpoint missing keys: %s. "
            "The checkpoint was probably trained with a different backbone."
            % (missing[:8],))
    return states[0] if len(states) == 1 else states


def check_backbone_load(result):
    """Raise if a checkpoint supplied backbone tensors the model did not use."""
    bad = [k for k in getattr(result, "unexpected_keys", []) if k.startswith("backbone.")]
    if bad:
        raise RuntimeError(
            "backbone checkpoint mismatch; unexpected keys: %s. "
            "Restore --backbone / backbone_kwargs from the training summary."
            % (bad[:8],))
    return result
