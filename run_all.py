import numpy as np, json, sys, os, time
from invert import *

LAM, SZ, NIT, NREAL = 30.0, 1.0, 9, 10
SCEN = {
    "A_VTI_e0.2": (0.2, 0.1, 0),
    "B_TTI60_e0.2": (0.2, 0.1, 60),
    "C_VTI_e0.1": (0.1, 0.05, 0),
    "D_isotropic": (0.0, 0.0, 0),
}
part = int(sys.argv[1]); npart = int(sys.argv[2])
RUNDIR = "results/runs"; os.makedirs(RUNDIR, exist_ok=True)

gt = Graph(LX, LZ, 0.5, R=8)
g = Graph(LX, LZ, 0.5, R=6)
sn_t = [gt.node_at(x, 0) for x in SRC]; rn_t = np.array([gt.node_at(x, 0) for x in REC])
sn = [g.node_at(x, 0) for x in SRC]; rn = np.array([g.node_at(x, 0) for x in REC])


def variants(eps, delta, tilt):
    tr = np.deg2rad(tilt)
    def iso(X, Z): return Shape([(0, 0)]), np.zeros(X.shape, int), np.zeros(X.shape)
    def lay2(X, Z): return (Z >= z1(X)) & (Z < z2(X))
    def oracle(X, Z):
        l = lay2(X, Z); return Shape([(0, 0), (eps, delta)]), l.astype(int), np.where(l, tr, 0.0)
    def uniform(X, Z):
        return Shape([(eps, delta)]), np.zeros(X.shape, int), np.full(X.shape, tr)
    def half(X, Z):
        l = lay2(X, Z); return Shape([(0, 0), (eps / 2, delta / 2)]), l.astype(int), np.where(l, tr, 0.0)
    def false_aniso(X, Z):
        l = lay2(X, Z); return Shape([(0, 0), (0.2, 0.1)]), l.astype(int), np.zeros(X.shape)
    if eps == 0:
        return {"isotropic": iso, "assumed_e0.2": false_aniso}
    return {"isotropic": iso, "finsler_true": oracle, "finsler_uniform": uniform, "finsler_half": half}


jobs = []
for sc, (e, d, t) in SCEN.items():
    for r in range(NREAL):
        for v in variants(e, d, t):
            jobs.append((sc, r, v))
jobs = jobs[part::npart]
truth_cache = {}
for sc, r, vname in jobs:
    fn = f"{RUNDIR}/{sc}__{vname}__r{r}.json"
    if os.path.exists(fn):
        continue
    e, d, t = SCEN[sc]
    if sc not in truth_cache:
        tm, *_ = true_model(e, d, t)
        T, P, A = gt.solve(tm, sn_t)
        truth_cache[sc] = T[:, rn_t]
    rng = np.random.default_rng(1000 + r)          # paired noise across variants
    t_obs = truth_cache[sc] + rng.normal(0, SIGMA, truth_cache[sc].shape)
    t0 = time.time()
    s, X, Z, hist = invert_E(t_obs, variants(e, d, t)[vname], g, sn, rn, LAM, sz=SZ, niter=NIT)
    met, zd = metrics(s, X, Z)
    out = dict(scenario=sc, variant=vname, real=r, chi=hist, sec=time.time() - t0, **met)
    if r == 0:
        out["v"] = (1 / s).tolist(); out["zd"] = zd.tolist()
    json.dump(out, open(fn, "w"))
    print(sc, vname, r, round(out["sec"]), met, flush=True)
