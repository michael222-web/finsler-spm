"""Forward experiment: first-arrival differences between a Finsler (tilted TI)
and an isotropic description of the middle layer of a strong-contrast
near-surface model."""
import numpy as np, json, itertools
from finsler_spm import *

LX, LZ, DX, H, R = 120.0, 30.0, 1.0, 0.5, 6
V1, V2, V3 = 800.0, 2200.0, 4500.0
Z1, Z2 = 4.0, 14.0
SRC = np.arange(0, 120.1, 10.0)
REC = np.arange(0, 120.1, 2.0)

ncx, ncz = int(LX / DX), int(LZ / DX)
zc = (np.arange(ncz) + 0.5) * DX
layer = np.where(zc < Z1, 0, np.where(zc < Z2, 1, 2))[:, None] * np.ones((1, ncx), int)
s = np.choose(layer, [1 / V1, 1 / V2, 1 / V3])
g = Graph(LX, LZ, H, R=R)
src_nodes = [g.node_at(x, 0) for x in SRC]
rec_nodes = np.array([g.node_at(x, 0) for x in REC])


def picks(eps, delta, tilt_deg):
    shape = Shape([(0.0, 0.0), (eps, delta)])
    cls = (layer == 1).astype(int)
    tilt = np.where(layer == 1, np.deg2rad(tilt_deg), 0.0)
    m = Model(s, cls, tilt, DX, shape)
    T, P, A = g.solve(m, src_nodes)
    return T[:, rec_nodes]


T_iso = picks(0.0, 0.0, 0.0)
off = np.abs(SRC[:, None] - REC[None, :])
mask = off > 0
out = []
for eps, dfrac, tilt in itertools.product([0.05, 0.10, 0.20, 0.30], [-0.5, 0.0, 0.5, 1.0], [0, 30, 60, 90]):
    delta = dfrac * eps
    try:
        T = picks(eps, delta, tilt)
    except ValueError as e:
        print("skip", e); continue
    d = (T - T_iso)[mask] * 1e3
    out.append(dict(eps=eps, delta=delta, tilt=tilt, mean_ms=float(d.mean()),
                    rms_ms=float(np.sqrt((d ** 2).mean())), max_ms=float(np.abs(d).max()),
                    frac_over_1ms=float((np.abs(d) > 1.0).mean())))
    print(out[-1])
json.dump(dict(T_iso=T_iso.tolist(), runs=out), open("results_forward.json", "w"))
# keep two panels for figures
np.savez("forward_panels.npz", REC=REC, SRC=SRC, T_iso=T_iso,
         T_vti=picks(0.2, 0.1, 0), T_tilt=picks(0.2, 0.1, 60))
