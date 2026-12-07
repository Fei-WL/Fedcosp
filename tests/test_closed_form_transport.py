"""Regression tests for the closed-form prototype transports."""
import torch

from scripts.analysis.stage2_transport import (
    LowRankTransport,
    _mean_transport,
    _procrustes_transport,
    _ridge_transport,
)


def _identity_episode():
    torch.manual_seed(0)
    x = torch.randn(3, 128)
    y = x.clone()  # identity domain
    p = torch.randn(128)
    return {
        "donor_shared": [x],
        "target_shared": [y],
        "donor_proto": [p],
        "mean_donor": torch.nn.functional.normalize(p, dim=0),
    }


def test_mean_transport_identity():
    ep = _identity_episode()
    pred = _mean_transport(ep)
    target = torch.nn.functional.normalize(ep["donor_proto"][0], dim=0)
    assert float((pred * target).sum()) > 0.9999


def test_ridge_transport_identity_preserves_orthogonal_direction():
    ep = _identity_episode()
    pred = _ridge_transport(ep)
    target = torch.nn.functional.normalize(ep["donor_proto"][0], dim=0)
    assert float((pred * target).sum()) > 0.9999


def test_procrustes_transport_identity_preserves_orthogonal_direction():
    ep = _identity_episode()
    pred = _procrustes_transport(ep)
    target = torch.nn.functional.normalize(ep["donor_proto"][0], dim=0)
    assert float((pred * target).sum()) > 0.9999

def test_low_rank_transport_is_not_overparameterized():
    model = LowRankTransport(1026, 128, rank=16)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 30000

def _gate_episode():
    torch.manual_seed(1)
    x = torch.randn(3, 128)
    return {
        "donor_shared": [x, x + 0.01],
        "target_shared": [x + 0.02, x + 0.03],
        "donor_proto": [torch.randn(128), torch.randn(128)],
        "source": "CWRU",
    }


def test_seu_single_donor_falls_back_to_donor():
    from scripts.analysis.stage2_transport import reliability_weight
    ep = _gate_episode()
    ep["source"] = "SEU"
    ep["donor_shared"] = ep["donor_shared"][:1]
    ep["target_shared"] = ep["target_shared"][:1]
    ep["donor_proto"] = ep["donor_proto"][:1]
    assert reliability_weight(ep, "seu_fallback") == 0.0
    assert reliability_weight(ep, "heuristic") == 0.0


def test_gate_opens_for_multi_donor_multi_shared():
    from scripts.analysis.stage2_transport import reliability_weight
    ep = _gate_episode()
    assert reliability_weight(ep, "seu_fallback") == 1.0
    assert 0.0 < reliability_weight(ep, "heuristic") <= 1.0

def test_hard_gate_is_structural_not_source_specific():
    from scripts.analysis.stage2_transport import reliability_weight
    ep = _gate_episode()
    assert reliability_weight(ep, "hard") == 1.0
    ep1 = _gate_episode()
    ep1["source"] = "SEU"
    ep1["donor_shared"] = ep1["donor_shared"][:1]
    ep1["target_shared"] = ep1["target_shared"][:1]
    ep1["donor_proto"] = ep1["donor_proto"][:1]
    assert reliability_weight(ep1, "hard") == 0.0
