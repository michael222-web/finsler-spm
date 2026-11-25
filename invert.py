"""Tomographic inversion experiment: isotropic vs Finsler forward operators."""
import numpy as np, json, sys, time
from scipy.sparse import vstack, diags, csr_matrix, identity, kron
from scipy.sparse.linalg import lsqr
from finsler_spm import *

LX, LZ = 120.0, 30.0
V1, V2, V3, VLOW = 800.0, 2200.0, 4500.0, 1500.0
SRC = np.arange(0, 120.1, 5.0)
REC = np.arange(0, 120.1, 2.0)
SIGMA = 0.5e-3


def z1(x): return 4.0 + 0.0 * x
def z2(x): return 14.0 + 2.0 * np.sin(2 * np.pi * x / 60.0) + 6.0 * np.exp(-((x - 75.0) / 8.0) ** 2)


def true_model(eps, delta, tilt_deg, dx=0.5):
    ncx, ncz = int(LX / dx), int(LZ / dx)
    xc = (np.arange(ncx) + 0.5) * dx
    zc = (np.arange(ncz) + 0.5) * dx
    X, Z = np.meshgrid(xc, zc)
    lay = np.where(Z < z1(X), 0, np.where(Z < z2(X), 1, 2))
    s = np.choose(lay, [1 / V1, 1 / V2, 1 / V3])
    low = (lay == 1) & (np.abs(X - 35) < 4)          # fracture zone
    s = np.where(low, 1 / VLOW, s)
    shape = Shape([(0.0, 0.0), (eps, delta)])
    cls = (lay == 1).astype(int)
    tilt = np.where(lay == 1, np.deg2rad(tilt_deg), 0.0)
    return Model(s, cls, tilt, dx, shape), lay, X, Z


def roughness(ncz, ncx):
    def d1(n):
        return diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    Dh = kron(identity(ncz), d1(ncx))
    Dv = kron(d1(ncz), identity(ncx))
    return Dh.tocsr(), Dv.tocsr()


def invert(t_obs, aniso, g, src_nodes, rec_nodes, lam, dx=2.0, sz=1.0, niter=8, lam0=300.0):
    """aniso: function(ncz,ncx,X,Z) -> (shape, cls, tilt) for the inversion grid."""
    ncx, ncz = int(LX / dx), int(LZ / dx)
    xc = (np.arange(ncx) + 0.5) * dx
    zc = (np.arange(ncz) + 0.5) * dx
    X, Z = np.meshgrid(xc, zc)
    shape, cls, tilt = aniso(X, Z)
    v0 = V1 + (V3 - V1) * np.clip(Z / 20.0, 0, 1)     # 1-D starting model
    s = 1 / v0
    Dh, Dv = roughness(ncz, ncx)
    Wd = 1 / SIGMA
    hist = []
    for it in range(niter):
        m = Model(s, cls, tilt, dx, shape)
        T, P, A = g.solve(m, src_nodes)
        rows, t_vec, pred = [], [], []
        for a, sn in enumerate(src_nodes):
            for b, rn in enumerate(rec_nodes):
                if sn == rn:
                    continue
                e = g.path_edges(P[a], sn, rn)
                rows.append(g.kernel_row(e, m))
                t_vec.append(t_obs[a, b])
                pred.append(T[a, rn])
        G = csr_matrix(np.array(rows))
        t_vec, pred = np.array(t_vec), np.array(pred)
        chi = float(np.sqrt(np.mean(((pred - t_vec) / SIGMA) ** 2)))
        hist.append(chi)
        # scale regularisation by typical slowness magnitude
        sc = 1.0 / 2000.0
        lam_k = max(lam, lam0 * 0.5 ** it)
        Aaug = vstack([G * Wd, Dh * np.sqrt(lam_k) / sc * (1 / dx), Dv * np.sqrt(lam_k * sz) / sc * (1 / dx)])
        baug = np.r_[t_vec * Wd, np.zeros(Dh.shape[0] + Dv.shape[0])]
        sol = lsqr(Aaug, baug, x0=s.ravel(), atol=1e-8, btol=1e-8, iter_lim=3000)[0]
        s_new = np.clip(sol, 1 / 8000.0, 1 / 300.0).reshape(ncz, ncx)
        s = s_new
    m = Model(s, cls, tilt, dx, shape)
    T, P, A = g.solve(m, src_nodes)
    pred = T[:, rec_nodes]
    mk = np.ones_like(pred, bool)
    for a, sn in enumerate(src_nodes):
        mk[a, rec_nodes == sn] = False
    chi = float(np.sqrt(np.mean(((pred - t_obs)[mk] / SIGMA) ** 2)))
    hist.append(chi)
    return s, X, Z, hist


def metrics(s, X, Z, dx=2.0):
    v = 1 / s
    # truth sampled on inversion grid centres (no low zone in metric masks)
    lay = np.where(Z < z1(X), 0, np.where(Z < z2(X), 1, 2))
    vt = np.choose(lay, [V1, V2, V3]).astype(float)
    vt = np.where((lay == 1) & (np.abs(X - 35) < 4), VLOW, vt)
    cover = Z < 22  # region with ray coverage
    rel = np.abs(v - vt) / vt
    # refractor depth: first depth where v exceeds midpoint between V2 and V3
    vm = 0.5 * (V2 + V3)
    xc = X[0]
    zc = Z[:, 0]
    zd = []
    for i in range(v.shape[1]):
        col = v[:, i]
        k = np.argmax(col > vm)
        if col[k] <= vm:
            zd.append(np.nan); continue
        if k == 0:
            zd.append(zc[0]); continue
        f = (vm - col[k - 1]) / (col[k] - col[k - 1])
        zd.append(zc[k - 1] + f * dx)
    zd = np.array(zd)
    inner = (xc > 15) & (xc < 105)
    dz = zd[inner] - z2(xc[inner])
    l2 = (lay == 1) & cover & ~((np.abs(X - 35) < 6)) & (X > 15) & (X < 105)
    return dict(model_rel_err=float(np.median(rel[cover & (X > 15) & (X < 105)])),
                refr_bias_m=float(np.nanmean(dz)), refr_rmse_m=float(np.sqrt(np.nanmean(dz ** 2))),
                layer2_v=float(np.median(v[l2])),
                low_zone_v=float(np.median(v[(lay == 1) & (np.abs(X - 35) < 3)]))), zd


def invert_E(t_obs, aniso, g, src_nodes, rec_nodes, lam, dx=2.0, sz=1.0, niter=8, lam0=300.0, timing=None):
    """Same algorithm as invert(), but the edge weights and kernel rows come
    from the precomputed shape matrix E (w = E s, G = P E)."""
    ncx, ncz = int(LX / dx), int(LZ / dx)
    xc = (np.arange(ncx) + 0.5) * dx
    zc = (np.arange(ncz) + 0.5) * dx
    X, Z = np.meshgrid(xc, zc)
    shape, cls, tilt = aniso(X, Z)
    s = (1 / (V1 + (V3 - V1) * np.clip(Z / 20.0, 0, 1))).ravel()
    m = Model(s.reshape(ncz, ncx), cls, tilt, dx, shape)
    t0 = time.time()
    E = g.shape_matrix(m)
    if timing is not None: timing["E"] = time.time() - t0
    Dh, Dv = roughness(ncz, ncx)
    Wd = 1 / SIGMA
    pairs = [(a, sn, b, rn) for a, sn in enumerate(src_nodes) for b, rn in enumerate(rec_nodes) if sn != rn]
    t_vec = np.array([t_obs[a, b] for a, _, b, _ in pairs])
    hist = []
    t_it = time.time()
    for it in range(niter + 1):
        T, P = g.solve_E(E, s, src_nodes)
        pred = np.array([T[a, rn] for a, _, _, rn in pairs])
        hist.append(float(np.sqrt(np.mean(((pred - t_vec) / SIGMA) ** 2))))
        if it == niter:
            break
        r_idx, e_idx = [], []
        for k, (a, sn, b, rn) in enumerate(pairs):
            e = g.path_edges(P[a], sn, rn)
            r_idx.append(np.full(e.size, k)); e_idx.append(e)
        Pm = csr_matrix((np.ones(sum(x.size for x in e_idx)), (np.concatenate(r_idx), np.concatenate(e_idx))),
                        shape=(len(pairs), g.src.size))
        G = Pm @ E
        sc = 1.0 / 2000.0
        lam_k = max(lam, lam0 * 0.5 ** it)
        Aaug = vstack([G * Wd, Dh * np.sqrt(lam_k) / sc * (1 / dx), Dv * np.sqrt(lam_k * sz) / sc * (1 / dx)])
        baug = np.r_[t_vec * Wd, np.zeros(Dh.shape[0] + Dv.shape[0])]
        sol = lsqr(Aaug, baug, x0=s, atol=1e-8, btol=1e-8, iter_lim=3000)[0]
        s = np.clip(sol, 1 / 8000.0, 1 / 300.0)
    if timing is not None: timing["iterations"] = time.time() - t_it
    return s.reshape(ncz, ncx), X, Z, hist
