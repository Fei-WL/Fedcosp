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
