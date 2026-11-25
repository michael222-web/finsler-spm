"""Accuracy tests against analytic first-arrival traveltimes (run: pytest -q)."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from finsler_spm import Shape, Model, Graph, analytic_group_velocity, group_table
import pytest


@pytest.mark.parametrize("eps,delta,tilt", [(0, 0, 0), (0.2, 0.1, 0), (0.2, 0.1, 60), (0.25, -0.05, 45)])
def test_homogeneous_ti(eps, delta, tilt):
    v0, L = 2000.0, 60.0
    t = np.deg2rad(tilt)
    m = Model(np.full((30, 60), 1 / v0), np.zeros((30, 60)), np.full((30, 60), t), 1.0, Shape([(eps, delta)]))
    g = Graph(L, L / 2, 1.0, R=6)
    T, _, _ = g.solve(m, [g.node_at(L / 2, 0)])
    x = (np.arange(g.N) % g.nx) - L / 2
    z = np.arange(g.N) // g.nx
    r = np.hypot(x, z)
    Ta = r / (v0 * analytic_group_velocity(eps, delta, np.arctan2(x, z) - t))
    ok = r > 5
    rel = (T[0][ok] - Ta[ok]) / Ta[ok]
    assert rel.min() > -1e-6          # only table-interpolation error can make it negative
    assert rel.mean() < 1e-3 and rel.max() < 1e-2


def test_two_layer_head_wave():
    v1, v2, H = 800.0, 3000.0, 6.0
    s = np.where(np.arange(30)[:, None] < H, 1 / v1, 1 / v2) * np.ones((1, 120))
    m = Model(s, np.zeros_like(s), np.zeros_like(s), 1.0, Shape([(0, 0)]))
    g = Graph(120, 30, 0.5, R=5)
    T, _, _ = g.solve(m, [g.node_at(0, 0)])
    xr = np.arange(2, 120.1, 2.0)
    Tn = np.array([T[0, g.node_at(x, 0)] for x in xr])
    Ta = np.minimum(xr / v1, xr / v2 + 2 * H * np.cos(np.arcsin(v1 / v2)) / v1)
    assert np.max(np.abs(Tn - Ta) / Ta) < 1e-3


def test_shape_matrix_equals_direct_weights():
    rng = np.random.default_rng(0)
    s = 1 / rng.uniform(800, 4000, (15, 60))
    cls = rng.integers(0, 2, (15, 60))
    tilt = rng.uniform(0, np.pi, (15, 60))
    m = Model(s, cls, tilt, 2.0, Shape([(0, 0), (0.2, 0.1)]))
    g = Graph(120, 30, 1.0, R=4)
    E = g.shape_matrix(m)
    assert np.allclose(E @ s.ravel(), g.weights(m), rtol=1e-12)


def test_cusp_rejected():
    with pytest.raises(ValueError):
        group_table(0.3, -0.15)
