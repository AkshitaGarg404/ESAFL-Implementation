"""
Unit tests: each paper equation checked against small hand-computed numbers.

Run:  python -m pytest tests -q
"""

import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from esafl.aggregation import aoi_weights, fedavg_weights, weighted_average  # noqa: E402
from esafl.algorithms import assign_layers, layer_is_active, update_deadline  # noqa: E402
from esafl.client import mcp_grad  # noqa: E402
from esafl.config import load_config  # noqa: E402
from esafl.vehicles import VehicularNetwork, dbm_to_watt  # noqa: E402


@pytest.fixture
def cfg():
    return load_config(os.path.join(ROOT, "config.env"))


# ------------------------------------------------------------------ Eq. (12)
def test_deadline_grows_when_too_few_uploads():
    # 4 + 0.1 * (25 - 20)/25 * 4 = 4.08
    assert update_deadline(4.0, 20, 25, 0.1, 0.5, 1e9) == pytest.approx(4.08)


def test_deadline_shrinks_and_is_clamped():
    assert update_deadline(4.0, 30, 25, 0.1, 0.5, 1e9) == pytest.approx(3.92)
    assert update_deadline(0.5, 50, 25, 1.0, 0.5, 1e9) == pytest.approx(0.5)   # clamp


# ------------------------------------------------------------------ Eq. (13)
def test_layer_assignment_boundaries():
    # sigma*(j-1) < t_k <= sigma*j  with sigma = 4
    delays = np.array([0.5, 4.0, 4.01, 12.0, 12.5])
    assert assign_layers(delays, 4.0).tolist() == [1, 1, 2, 3, 4]


# ------------------------------------------------------------------ Eqs. (14)-(15)
def test_layer_schedule_modulo():
    layers = np.array([1, 2, 3, 4])
    assert layer_is_active(6, layers).tolist() == [True, True, True, False]
    assert layer_is_active(4, layers).tolist() == [True, True, False, True]


# ------------------------------------------------------------------ Eqs. (16), (21)
def test_aoi_weights():
    # lambda^a * |D|: 2^1*100 = 200, 2^2*100 = 400
    assert aoi_weights([100, 100], [1, 2], 2.0) == [200.0, 400.0]


def test_lambda_one_equals_fedavg():
    assert aoi_weights([800, 1200], [1, 5], 1.0) == fedavg_weights([800, 1200])


def test_weighted_average():
    a = {"w": torch.tensor([0.0, 0.0])}
    b = {"w": torch.tensor([3.0, 6.0])}
    out = weighted_average([a, b], [1.0, 2.0])          # (0*1 + 3*2)/3 = 2, (0 + 12)/3 = 4
    assert torch.allclose(out["w"], torch.tensor([2.0, 4.0]))


# ------------------------------------------------------------------ Eq. (17)-(18), MCP
def test_mcp_gradient():
    mu, gamma = 1.0, 3.0                                 # flat beyond |w| > gamma*mu = 3
    w = torch.tensor([-1.0, 0.0, 1.5, 4.0])
    # sign(w)*(mu - |w|/gamma): -1*(1 - 1/3), 0, 1*(1 - 0.5), 0
    expected = torch.tensor([-2 / 3, 0.0, 0.5, 0.0])
    assert torch.allclose(mcp_grad(w, mu, gamma), expected)


# ------------------------------------------------------------------ Eqs. (6)-(11)
def _single_cv(cfg, x0, y, D=1000, C=2e9, f=2e9):
    """A 1-CV network with hand-set attributes."""
    c = cfg.copy_with(NUM_CVS=1)
    net = VehicularNetwork(c, [D], np.random.default_rng(0))
    net.x0[:] = x0
    net.y[:] = y
    net.C[:] = C * c.CPU_CYCLES_CALIBRATION
    net.f[:] = f
    net.t_comp = c.THETA * np.log2(1 / c.EPSILON) * net.C * D / net.f
    return net


def test_dbm_conversion():
    assert dbm_to_watt(30) == pytest.approx(1.0)
    assert dbm_to_watt(-100) == pytest.approx(1e-13)


def test_eq6_computation_delay(cfg):
    net = _single_cv(cfg, 0, 0, D=1000, C=2e9, f=2e9)
    expected = 1 * math.log2(1e6) * (2e9 * cfg.CPU_CYCLES_CALIBRATION) * 1000 / 2e9
    assert net.t_comp[0] == pytest.approx(expected)


def test_eq7_eq8_position_and_distance(cfg):
    net = _single_cv(cfg, x0=-100.0, y=30.0)
    # after 2 s at 20 m/s: x = -100 + 40 = -60
    assert net.position_x(2.0)[0] == pytest.approx(-60.0)
    assert net.distance(2.0)[0] == pytest.approx(math.sqrt(60 ** 2 + 30 ** 2 + 10 ** 2))


def test_wraparound_and_boundary_crossing(cfg):
    net = _single_cv(cfg, x0=240.0, y=0.0)
    # 1 s later x would be 260 -> wraps to -240, and an upload in (0, 1] is lost
    assert net.position_x(1.0)[0] == pytest.approx(-240.0)
    assert bool(net.crossed_boundary(0.0, 1.0)[0]) is True
    assert bool(net.crossed_boundary(0.0, 0.4)[0]) is False


def test_eq9_eq10_rate_and_upload_delay(cfg):
    net = _single_cv(cfg, x0=0.0, y=100.0)
    d = math.sqrt(100 ** 2 + 10 ** 2)                       # metres
    h = 10 ** (-(128.1 + 37.6 * math.log10(d / 1000)) / 10)  # 3GPP, d in km
    snr = dbm_to_watt(17) * h * d ** (-2) / dbm_to_watt(-100)
    R = 20e6 * math.log2(1 + snr)
    assert net.rate(0.0)[0] == pytest.approx(R)
    assert net.upload_delay(0.0)[0] == pytest.approx(1e5 / R)


def test_eq11_total_delay(cfg):
    net = _single_cv(cfg, x0=0.0, y=100.0)
    # upload starts after computation -> rate evaluated at T + t_comp
    expected = net.t_comp[0] + net.upload_delay(net.t_comp)[0]
    assert net.total_delay(0.0)[0] == pytest.approx(expected)


# ------------------------------------------------------------------ config loader
def test_config_types_and_override(cfg):
    assert cfg.NUM_CVS == 50 and isinstance(cfg.NUM_CVS, int)
    assert cfg.LEARNING_RATE == pytest.approx(0.005)
    assert cfg.USE_EXTRA_PATHLOSS is True
    c2 = load_config(os.path.join(ROOT, "config.env"), ["LAMBDA=0.75"])
    assert c2.LAMBDA == pytest.approx(0.75)
    with pytest.raises(KeyError):
        load_config(os.path.join(ROOT, "config.env"), ["NOT_A_KEY=1"])


# ------------------------------------------------------------------ Non-IID split (§VI-A-1)
def test_non_iid_partition(cfg):
    from esafl.data import _partition_non_iid
    labels = np.repeat(np.arange(10), 6000)
    parts = _partition_non_iid(labels, cfg, np.random.default_rng(0))
    assert len(parts) == cfg.NUM_CVS
    for p in parts:
        assert cfg.SAMPLES_PER_CV_MIN <= len(p) <= cfg.SAMPLES_PER_CV_MAX
        counts = np.bincount(labels[p], minlength=10)
        top = np.sort(counts)[::-1]
        # the 2-3 majority classes hold >= MAJORITY_FRACTION of the samples
        assert top[:3].sum() / len(p) >= cfg.MAJORITY_FRACTION - 0.01
