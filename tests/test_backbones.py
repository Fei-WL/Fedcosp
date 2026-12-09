import torch

from v2.backbones import (ResNet1D, Transformer1D, build_backbone,
                          count_parameters, convert_norm)


def test_resnet1d_shape_and_finite():
    model = ResNet1D(in_channels=1, width=8, out_dim=32,
                     blocks=(1, 1, 1, 1))
    x = torch.randn(2, 1024, 1)
    y = model(x)
    assert y.shape == (2, 32)
    assert torch.isfinite(y).all()
    assert count_parameters(model) < 1_000_000


def test_transformer1d_shape_and_finite():
    model = Transformer1D(in_channels=1, width=8, out_dim=32, d_model=32,
                          nhead=4, num_layers=1, dim_feedforward=64,
                          patch_size=16, patch_stride=8)
    x = torch.randn(2, 1024, 1)
    y = model(x)
    assert y.shape == (2, 32)
    assert torch.isfinite(y).all()
    assert count_parameters(model) < 1_000_000


def test_registry_and_aliases():
    assert isinstance(build_backbone("resnet1d", width=8, out_dim=16),
                      ResNet1D)
    assert isinstance(build_backbone("transformer", width=8, out_dim=16,
                                     d_model=32, nhead=4),
                      Transformer1D)


def test_resnet_norm_conversion_keeps_forward():
    model = convert_norm(ResNet1D(in_channels=1, width=8, out_dim=16,
                                  blocks=(1, 1, 1, 1)), "gn")
    y = model(torch.randn(2, 512, 1))
    assert y.shape == (2, 16)
    assert torch.isfinite(y).all()


def test_unknown_backbone_raises():
    try:
        build_backbone("not_a_backbone")
    except ValueError as exc:
        assert "未知骨干" in str(exc)
    else:
        raise AssertionError("unknown backbone must raise")

def test_restore_backbone_from_summary(tmp_path):
    import json
    from scripts.analysis.backbone_eval import restore_backbone
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({
        "backbone": "resnet1d",
        "backbone_params": {"backbone_out_dim": 64},
        "backbone_effective": {"kwargs": {"width": 16, "blocks": [1, 1, 1, 1]}},
    }), encoding="utf-8")
    cfg = {"model": {"backbone": "smallcnn", "params": {}}}
    restore_backbone(cfg, str(run_dir))
    assert cfg["model"]["backbone"] == "resnet1d"
    assert cfg["model"]["params"]["backbone_out_dim"] == 64
    assert cfg["model"]["params"]["backbone_kwargs"]["width"] == 16


def test_backbone_load_mismatch_is_not_silent():
    from scripts.analysis.backbone_eval import check_backbone_load
    from v2.pipeline import load_state
    from v2.backbones import ResNet1D, SmallCNN1D
    src = ResNet1D(width=8, out_dim=32, blocks=(1, 1, 1, 1))
    dst = SmallCNN1D(width=8, out_dim=32)
    try:
        result = load_state(dst, src.state_dict())
        check_backbone_load(result)
    except RuntimeError:
        return
    raise AssertionError("mismatched backbone must raise")

def test_restore_backbone_from_nested_effective(tmp_path):
    import json
    from scripts.analysis.backbone_eval import restore_backbone
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({
        "config_effective": {
            "backbone": "transformer1d",
            "backbone_params": {"backbone_out_dim": 32},
            "backbone_effective": {"kwargs": {"d_model": 64, "nhead": 4}},
        }
    }), encoding="utf-8")
    cfg = {"model": {"backbone": "smallcnn", "params": {}}}
    restore_backbone(cfg, str(run_dir))
    assert cfg["model"]["backbone"] == "transformer1d"
    assert cfg["model"]["params"]["backbone_out_dim"] == 32
    assert cfg["model"]["params"]["backbone_kwargs"]["d_model"] == 64


def test_backbone_coverage_checks_shared_and_private():
    from scripts.analysis.backbone_eval import check_backbone_coverage
    from v2.backbones import SmallCNN1D
    model = SmallCNN1D(width=8, out_dim=32)
    state = model.state_dict()
    # Simulate BN buffers in the private slice and weights in shared.
    shared = {k: v for k, v in state.items() if not k.endswith("running_mean")}
    private = {k: v for k, v in state.items() if k.endswith("running_mean")}
    check_backbone_coverage(model, shared, private)

def _train_step(model, x, y, lr=1e-3):
    import torch
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    opt.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)
    opt.step()
    loss2 = torch.nn.functional.cross_entropy(model(x), y)
    assert torch.isfinite(loss2)
    return float(loss), float(loss2)


def test_resnet_backward_and_optimizer_step():
    torch.manual_seed(7)
    model = ResNet1D(in_channels=1, width=8, out_dim=16,
                     blocks=(1, 1, 1, 1), dropout=0.1)
    x = torch.randn(4, 512, 1)
    y = torch.randint(0, 4, (4,))
    _train_step(model, x, y)


def test_transformer_backward_and_optimizer_step():
    torch.manual_seed(7)
    model = Transformer1D(in_channels=1, out_dim=16, d_model=32, nhead=4,
                          num_layers=1, dim_feedforward=64,
                          patch_size=16, patch_stride=8, dropout=0.1)
    x = torch.randn(4, 512, 1)
    y = torch.randint(0, 4, (4,))
    _train_step(model, x, y)


def test_resnet_checkpoint_roundtrip():
    torch.manual_seed(11)
    model = ResNet1D(in_channels=1, width=8, out_dim=16,
                     blocks=(1, 1, 1, 1))
    model.eval()
    x = torch.randn(2, 256, 1)
    with torch.no_grad():
        before = model(x)
    clone = ResNet1D(in_channels=1, width=8, out_dim=16,
                     blocks=(1, 1, 1, 1))
    clone.load_state_dict(model.state_dict())
    clone.eval()
    with torch.no_grad():
        after = clone(x)
    assert torch.allclose(before, after, atol=1e-6)

def test_transformer_uses_mean_pooling_not_cls():
    model = Transformer1D(in_channels=1, out_dim=16, d_model=32, nhead=4,
                          num_layers=1, dim_feedforward=64,
                          patch_size=16, patch_stride=8)
    assert not hasattr(model, "cls_token")
    assert model.backbone_kwargs["pooling"] == "mean"
    y = model(torch.randn(2, 512, 1))
    assert y.shape == (2, 16)


def test_transformer_rejects_too_many_patches():
    model = Transformer1D(in_channels=1, out_dim=16, d_model=32, nhead=4,
                          num_layers=1, dim_feedforward=64,
                          patch_size=16, patch_stride=8, max_patches=8)
    try:
        model(torch.randn(2, 1024, 1))
    except ValueError as exc:
        assert "max_patches" in str(exc)
    else:
        raise AssertionError("too many patches must raise")

def test_transformer_pooling_argument_is_validated():
    model = Transformer1D(in_channels=1, out_dim=16, d_model=32, nhead=4,
                          num_layers=1, dim_feedforward=64, pooling="mean")
    assert model(torch.randn(2, 256, 1)).shape == (2, 16)
    try:
        Transformer1D(in_channels=1, out_dim=16, d_model=32, nhead=4,
                      num_layers=1, dim_feedforward=64, pooling="cls")
    except ValueError as exc:
        assert "pooling='mean'" in str(exc)
    else:
        raise AssertionError("unsupported pooling must raise")
