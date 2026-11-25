import numpy as np, json, time
from finsler_spm import *

res = {}
# --- (a) homogeneous tilted TI: SPM vs analytic, varying h and R
L = 60.0
v0 = 2000.0
cases = [(0.0, 0.0, 0.0), (0.15, 0.05, 0.0), (0.15, 0.05, np.deg2rad(30)), (0.25, -0.05, np.deg2rad(45))]
for eps, dl, tilt in cases:
    for h, R in [(1.0, 3), (1.0, 5), (0.5, 5), (0.5, 8)]:
        shape = Shape([(eps, dl)])
        ncx = int(L / 1.0); ncz = int(L / 2 / 1.0)
        m = Model(np.full((ncz, ncx), 1 / v0), np.zeros((ncz, ncx)), np.full((ncz, ncx), tilt), 1.0, shape)
        g = Graph(L, L / 2, h, R=R)
        s_node = g.node_at(L / 2, 0.0)
        t0 = time.time()
        T, P, A = g.solve(m, [s_node])
        T = T[0]
        xs = (np.arange(g.N) % g.nx) * h - L / 2
        zs = (np.arange(g.N) // g.nx) * h
        r = np.hypot(xs, zs)
        psi = np.arctan2(xs, zs) - tilt
        Ta = r / (v0 * analytic_group_velocity(eps, dl, psi))
        ok = r > 5
        rel = (T[ok] - Ta[ok]) / Ta[ok]
        key = f"hom eps={eps} delta={dl} tilt={np.rad2deg(tilt):.0f} h={h} R={R}"
        res[key] = dict(mean_rel=float(rel.mean()), max_rel=float(np.abs(rel).max()),
                        edges=int(g.src.size), sec=round(time.time() - t0, 2))
        print(key, res[key])

# --- (b) two-layer isotropic: head wave vs analytic
v1, v2, H = 800.0, 3000.0, 6.0
shape = Shape([(0.0, 0.0)])
ncx, ncz = 120, 30
s = np.where(np.arange(ncz)[:, None] < H, 1 / v1, 1 / v2) * np.ones((1, ncx))
m = Model(s, np.zeros_like(s), np.zeros_like(s), 1.0, shape)
for h, R in [(1.0, 5), (0.5, 5), (0.5, 8), (0.25, 8)]:
    g = Graph(120, 30, h, R=R)
    T, P, A = g.solve(m, [g.node_at(0, 0)])
    xr = np.arange(2, 120.1, 2.0)
    Tn = np.array([T[0, g.node_at(x, 0)] for x in xr])
    ic = np.arcsin(v1 / v2)
    Ta = np.minimum(xr / v1, xr / v2 + 2 * H * np.cos(ic) / v1)
    rel = (Tn - Ta) / Ta
    key = f"2layer h={h} R={R}"
    res[key] = dict(mean_rel=float(rel.mean()), max_rel=float(np.abs(rel).max()))
    print(key, res[key])
json.dump(res, open("results_verify.json", "w"), indent=1)
