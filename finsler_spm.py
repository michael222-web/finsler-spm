"""
Shortest-path (graph) traveltime and ray computation in a 2-D Finsler space
for qP waves in weakly anisotropic, tilted transversely isotropic media.

Finsler norm (Fermat metric):
    F(x, y) = s(x) * |y| / Vhat(angle(y) - tilt(x); eps(x), delta(x))
where s = 1/v0 is the slowness along the symmetry axis and Vhat is the
group (ray) velocity normalised by v0. The unit ball of F/s at x is the
normalised wave surface. Traveltime between two points is the Finsler
length of the connecting geodesic; on a graph it is approximated by the
shortest path over a forward-star stencil.

Because F is a product s(x) * Fhat(x, y), the traveltime along a FIXED
path is linear in s. The sensitivity of t to the slowness of cell k is the
"effective length"  sum over path pieces in cell k of |dl| / Vhat.

Angles are measured from the vertical (z, positive downwards) towards +x.
"""
import numpy as np
from math import gcd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


# ---------------------------------------------------------------- velocity
def phase_velocity(theta, eps, delta):
    """Thomsen (1986) weak-anisotropy qP phase velocity, normalised by v0.
    theta: phase angle from the symmetry axis."""
    s2 = np.sin(theta) ** 2
    c2 = np.cos(theta) ** 2
    return 1.0 + delta * s2 * c2 + eps * s2 * s2


def group_table(eps, delta, n=7201):
    """Return (psi, V) with psi in [0, 2pi) sorted, V the normalised group
    velocity at group angle psi (from the symmetry axis). Raises if the
    wave surface has cusps (non-monotonic phase->group map)."""
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    s, c = np.sin(th), np.cos(th)
    v = phase_velocity(th, eps, delta)
    dv = delta * (2 * s * c ** 3 - 2 * s ** 3 * c) + 4 * eps * s ** 3 * c
    psi = th + np.arctan2(dv, v)
    V = np.hypot(v, dv)
    dpsi = np.diff(np.unwrap(np.r_[psi, psi[0] + 2 * np.pi]))
    if np.any(dpsi <= 0):
        raise ValueError("cusp in wave surface (eps=%g, delta=%g)" % (eps, delta))
    psi = np.mod(psi, 2 * np.pi)
    o = np.argsort(psi)
    return psi[o], V[o]


class Shape:
    """Lookup of Vhat for a small set of (eps, delta) classes."""

    def __init__(self, classes, n_lut=3600):
        self.classes = list(classes)
        self.n = n_lut
        grid = np.linspace(0, 2 * np.pi, n_lut, endpoint=False)
        self.lut = np.empty((len(self.classes), n_lut))
        for k, (e, d) in enumerate(self.classes):
            p, V = group_table(e, d)
            self.lut[k] = np.interp(grid, p, V, period=2 * np.pi)

    def vhat(self, cls, rel_angle):
        a = np.mod(rel_angle, 2 * np.pi) * (self.n / (2 * np.pi))
        i0 = np.floor(a).astype(int) % self.n
        i1 = (i0 + 1) % self.n
        w = a - np.floor(a)
        return (1 - w) * self.lut[cls, i0] + w * self.lut[cls, i1]


def analytic_group_velocity(eps, delta, psi):
    p, V = group_table(eps, delta)
    return np.interp(np.mod(psi, 2 * np.pi), p, V, period=2 * np.pi)


# ------------------------------------------------------------------ model
class Model:
    """Cell-based model on a regular grid of cells (size dx).
    Fields (ncz, ncx): slowness s, class index cls (into Shape.classes),
    tilt (radians, symmetry axis from vertical)."""

    def __init__(self, s, cls, tilt, dx, shape):
        self.s = np.asarray(s, float)
        self.cls = np.asarray(cls, int)
        self.tilt = np.asarray(tilt, float)
        self.dx = float(dx)
        self.shape = shape
        self.ncz, self.ncx = self.s.shape

    def cell_of(self, x, z):
        i = np.clip((x / self.dx).astype(int), 0, self.ncx - 1)
        j = np.clip((z / self.dx).astype(int), 0, self.ncz - 1)
        return j, i


# ------------------------------------------------------------------ graph
def stencil(R):
    out = []
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            if (di, dj) != (0, 0) and gcd(abs(di), abs(dj)) == 1:
                out.append((di, dj))
    return np.array(out)


class Graph:
    """Nodes on a regular grid with spacing h (must divide the cell size
    into an integer number of node intervals is NOT required)."""

    def __init__(self, Lx, Lz, h, R=5, nsub_per_h=2):
        self.h = h
        self.nx = int(round(Lx / h)) + 1
        self.nz = int(round(Lz / h)) + 1
        self.N = self.nx * self.nz
        st = stencil(R)
        ii, jj = np.meshgrid(np.arange(self.nx), np.arange(self.nz))
        ii, jj = ii.ravel(), jj.ravel()
        src, dst, di_all, dj_all = [], [], [], []
        for di, dj in st:
            i2, j2 = ii + di, jj + dj
            ok = (i2 >= 0) & (i2 < self.nx) & (j2 >= 0) & (j2 < self.nz)
            src.append(jj[ok] * self.nx + ii[ok])
            dst.append(j2[ok] * self.nx + i2[ok])
            di_all.append(np.full(ok.sum(), di))
            dj_all.append(np.full(ok.sum(), dj))
        self.stencil = st
        self.koff = {(int(a), int(b)): k for k, (a, b) in enumerate(st)}
        kk = [np.full(len(s_), k) for k, s_ in enumerate(src)]
        self.src = np.concatenate(src)
        kk = np.concatenate(kk)
        self.edge_id = -np.ones((len(st), self.nx * self.nz), dtype=np.int64)
        self.edge_id[kk, self.src] = np.arange(self.src.size)
        self.dst = np.concatenate(dst)
        self.di = np.concatenate(di_all)
        self.dj = np.concatenate(dj_all)
        self.L = h * np.hypot(self.di, self.dj)
        # direction angle from vertical (+z down) towards +x
        self.ang = np.arctan2(self.di, self.dj)
        # sub-segments per edge
        self.nsub = np.maximum(1, np.ceil(np.hypot(self.di, self.dj) * nsub_per_h)).astype(int)

    def node_xz(self, n):
        return (n % self.nx) * self.h, (n // self.nx) * self.h

    def node_at(self, x, z):
        return int(round(z / self.h)) * self.nx + int(round(x / self.h))

    def _edge_samples(self, edges):
        """Sample points (midpoints of equal sub-segments) for given edges.
        Returns edge index per sample, x, z, sub-length."""
        ns = self.nsub[edges]
        rep = np.repeat(np.arange(len(edges)), ns)
        start = np.repeat(np.cumsum(ns) - ns, ns)
        k = np.arange(rep.size) - start
        frac = (k + 0.5) / ns[rep]
        e = edges[rep]
        x0, z0 = self.node_xz(self.src[e])
        x = x0 + frac * self.di[e] * self.h
        z = z0 + frac * self.dj[e] * self.h
        dl = self.L[e] / ns[rep]
        return rep, e, x, z, dl

    def weights(self, model, chunk=400000):
        """Finsler length of every edge for the given model."""
        w = np.empty(self.src.size)
        for a in range(0, self.src.size, chunk):
            edges = np.arange(a, min(a + chunk, self.src.size))
            rep, e, x, z, dl = self._edge_samples(edges)
            j, i = model.cell_of(x, z)
            vh = model.shape.vhat(model.cls[j, i], self.ang[e] - model.tilt[j, i])
            w[edges] = np.bincount(rep, weights=model.s[j, i] * dl / vh,
                                   minlength=len(edges))
        return w

    def shape_matrix(self, model, chunk=400000):
        """Sparse matrix E (n_edges x n_cells) with E[e, k] = sum of dl / Vhat
        over the sub-segments of edge e inside cell k. Because the Finsler
        norm factorises as s * Phi, E depends only on (eps, delta, tilt) and
        the edge weights for ANY slowness field are w = E @ s. The kernel row
        of a ray is the sum of the rows of E along its edges."""
        from scipy.sparse import coo_matrix
        ncell = model.ncz * model.ncx
        rows, cols, vals = [], [], []
        for a in range(0, self.src.size, chunk):
            edges = np.arange(a, min(a + chunk, self.src.size))
            rep, e, x, z, dl = self._edge_samples(edges)
            j, i = model.cell_of(x, z)
            vh = model.shape.vhat(model.cls[j, i], self.ang[e] - model.tilt[j, i])
            rows.append(e); cols.append(j * model.ncx + i); vals.append(dl / vh)
        E = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(self.src.size, ncell)).tocsr()
        E.sum_duplicates()
        return E

    def solve_E(self, E, s_flat, sources):
        w = E @ s_flat
        A = csr_matrix((w, (self.src, self.dst)), shape=(self.N, self.N))
        return dijkstra(A, directed=True, indices=sources, return_predecessors=True)

    def solve(self, model, sources):
        w = self.weights(model)
        A = csr_matrix((w, (self.src, self.dst)), shape=(self.N, self.N))
        T, P = dijkstra(A, directed=True, indices=sources,
                        return_predecessors=True)
        return T, P, A

    # ---- rays and sensitivities
    def path_edges(self, P_row, src_node, rec_node):
        nodes = [rec_node]
        n = rec_node
        while n != src_node:
            n = P_row[n]
            if n < 0:
                raise RuntimeError("unreachable node")
            nodes.append(n)
        nodes = np.array(nodes[::-1])
        a, b = nodes[:-1], nodes[1:]
        di = (b % self.nx) - (a % self.nx)
        dj = (b // self.nx) - (a // self.nx)
        k = np.array([self.koff[(int(x), int(y))] for x, y in zip(di, dj)])
        return self.edge_id[k, a]

    def kernel_row(self, edges, model):
        """Effective lengths per model cell (flattened) along a path."""
        rep, e, x, z, dl = self._edge_samples(edges)
        j, i = model.cell_of(x, z)
        vh = model.shape.vhat(model.cls[j, i], self.ang[e] - model.tilt[j, i])
        cells = j * model.ncx + i
        return np.bincount(cells, weights=dl / vh, minlength=model.ncz * model.ncx)
