# finsler-spm

Finsler shortest-path ray tracing for qP waves in 2-D weakly anisotropic, tilted transversely isotropic (TI) media, with a reusable sparse shape matrix for refraction traveltime tomography.

This repository holds the code and all results of the paper *Finsler shortest-path ray tracing with a reusable shape matrix for near-surface refraction tomography in anisotropic rock* (M. Arvanitis, submitted to Computers & Geosciences).

## What the code does

The qP traveltime in a TI medium is the length of a path measured with a Finsler norm

    F(x, y) = s(x) * |y| / Vhat(angle(y) - tilt(x); eps(x), delta(x))

where `s = 1/v0` is the slowness along the symmetry axis and `Vhat` is the group velocity (from Thomsen's weak-anisotropy phase velocity) normalised by `v0`. Traveltimes and rays are computed with Dijkstra's algorithm on a forward-star graph. Because `F` is slowness times a shape factor, the edge weights for any slowness model are

    w = E @ s

where the sparse matrix `E` (edges x model cells) is built once for a given anisotropy model. The tomographic sensitivity matrix of an iteration is `G = P @ E`, with `P` the path-edge incidence matrix.

## Requirements

Python 3.9 or later, with NumPy, SciPy and Matplotlib (pytest for the test suite):

    pip install -r requirements.txt

No compilation is needed. Everything runs on one CPU core.

## Quick test (about 5 seconds)

    python quick_test.py

It checks the solver against the analytic traveltime in a homogeneous tilted TI medium, checks that `E @ s` reproduces the directly computed edge weights, and runs a two-iteration inversion on the paper's test model. Expected output:

    1) traveltime error vs analytic: mean 0.063 %, max 0.355 %
    2) shape matrix vs direct weights: max relative difference 6.7e-16
    3) two-iteration Finsler inversion: chi 5.6 -> 1.2
    ALL QUICK TESTS PASSED

## Full test suite

    pytest -q

Seven tests: four homogeneous TI media against analytic traveltimes, a two-layer head-wave model, shape matrix against direct weights for a random model, and rejection of anisotropy parameters whose wave surface has cusps.

## Minimal example

```python
import numpy as np
from finsler_spm import Shape, Model, Graph

shape = Shape([(0.0, 0.0), (0.2, 0.1)])        # class 0 isotropic, class 1 TI with (eps, delta)
s = np.full((15, 60), 1 / 2200.0)              # axial slowness on 2 m cells (15 rows x 60 columns)
cls = np.ones((15, 60), int)                   # class index of each cell
tilt = np.full((15, 60), np.deg2rad(30))       # symmetry axis angle from vertical (radians)
m = Model(s, cls, tilt, 2.0, shape)            # 2.0 = cell size in metres

g = Graph(120, 30, 0.5, R=6)                   # 120 m x 30 m, node spacing 0.5 m, stencil radius 6
E = g.shape_matrix(m)                          # built once per anisotropy model
src = g.node_at(0, 0)
T, P = g.solve_E(E, s.ravel(), [src])          # traveltimes to all nodes, predecessors
rec = g.node_at(100, 0)
print("traveltime 0 -> 100 m:", T[0, rec], "s")
edges = g.path_edges(P[0], src, rec)           # ray as a list of edge indices
row = np.asarray(E[edges].sum(axis=0)).ravel() # sensitivity of this ray to each cell
```

## Main functions (finsler_spm.py)

| Name | Purpose |
|---|---|
| `phase_velocity(theta, eps, delta)` | Thomsen weak-anisotropy qP phase velocity, normalised |
| `group_table(eps, delta)` | group angle and group velocity; raises `ValueError` if the wave surface has cusps |
| `Shape(classes)` | lookup tables of `Vhat` for a list of `(eps, delta)` classes |
| `Model(s, cls, tilt, dx, shape)` | cell model: axial slowness, class index and tilt per cell |
| `Graph(Lx, Lz, h, R)` | forward-star graph over the section |
| `Graph.weights(model)` | Finsler length of every edge, evaluated directly |
| `Graph.shape_matrix(model)` | sparse shape matrix `E` |
| `Graph.solve(model, sources)` / `Graph.solve_E(E, s, sources)` | Dijkstra traveltimes and predecessors |
| `Graph.path_edges(P_row, src, rec)` | ray as edge indices |
| `Graph.kernel_row(edges, model)` | sensitivity of one ray to every cell |

`invert.py` contains the test model of the paper, the regularised Gauss-Newton inversion (`invert_E`, using the shape matrix; `invert`, direct weights) and the evaluation metrics.

## Reproducing the paper

| Script | Output |
|---|---|
| `python verify.py` | `results_verify.json`: accuracy against analytic solutions |
| `python forward_bias.py` | `results_forward.json`, `forward_panels.npz`: Finsler vs isotropic first arrivals |
| `python run_all.py 0 1` | `results/runs/*.json`: 4 scenarios, all variants, 10 paired noise realisations (about 12 minutes; use `0 2` and `1 2` in two terminals to halve it) |
| `python timing.py` | `results_timing.json`: cost of direct weights, shape matrix and Dijkstra |
| `python make_figures.py` | `figures/Fig1`–`Fig6` and `results/results_inversion_summary.json` |

The `results/` folder already contains every result used in the paper.

## Licence

MIT (see `LICENSE`).

## Contact

Michael Arvanitis, sales@geomorphimaging.com, ORCID 0009-0003-6085-7276
