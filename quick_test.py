"""Quick test (about 5 s): checks the Finsler shortest-path solver against the
analytic traveltime in a homogeneous tilted TI medium, checks that the shape
matrix E reproduces the direct edge weights, and runs a two-iteration
inversion on the paper's test model.

Run:  python quick_test.py
Expected last line:  ALL QUICK TESTS PASSED
"""
import numpy as np
from finsler_spm import Shape, Model, Graph, analytic_group_velocity

# 1) homogeneous tilted TI medium vs analytic solution
eps, delta, tilt, v0 = 0.2, 0.1, np.deg2rad(60), 2000.0
m = Model(np.full((30, 60), 1 / v0), np.zeros((30, 60), int), np.full((30, 60), tilt), 1.0, Shape([(eps, delta)]))
g = Graph(60, 30, 1.0, R=6)
T, _, _ = g.solve(m, [g.node_at(30, 0)])
x = (np.arange(g.N) % g.nx) - 30.0
z = (np.arange(g.N) // g.nx) * 1.0
r = np.hypot(x, z)
Ta = r / (v0 * analytic_group_velocity(eps, delta, np.arctan2(x, z) - tilt))
ok = r > 5
rel = (T[0][ok] - Ta[ok]) / Ta[ok]
print(f"1) traveltime error vs analytic: mean {100 * rel.mean():.3f} %, max {100 * np.abs(rel).max():.3f} %")
assert rel.mean() < 1e-3

# 2) shape matrix: w = E s equals the direct edge weights
E = g.shape_matrix(m)
w_direct = g.weights(m)
diff = np.max(np.abs(E @ m.s.ravel() - w_direct) / w_direct)
print(f"2) shape matrix vs direct weights: max relative difference {diff:.1e}")
assert diff < 1e-10

# 3) short inversion on the test model of the paper
from invert import true_model, invert_E, metrics, z1, z2, LX, LZ, SRC, REC, SIGMA
tm, *_ = true_model(0.2, 0.1, 0)
gt = Graph(LX, LZ, 0.5, R=6)
sn = [gt.node_at(xs, 0) for xs in SRC]
rn = np.array([gt.node_at(xr, 0) for xr in REC])
Tt, _, _ = gt.solve(tm, sn)
t_obs = Tt[:, rn] + np.random.default_rng(0).normal(0, SIGMA, (len(sn), len(rn)))

def finsler(X, Z):
    lay2 = (Z >= z1(X)) & (Z < z2(X))
    return Shape([(0, 0), (0.2, 0.1)]), lay2.astype(int), np.zeros(X.shape)

s, X, Z, chi = invert_E(t_obs, finsler, gt, sn, rn, 30.0, niter=2)
print(f"3) two-iteration Finsler inversion: chi {chi[0]:.1f} -> {chi[-1]:.1f}")
assert chi[-1] < chi[0]
print("ALL QUICK TESTS PASSED")
