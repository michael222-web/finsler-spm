# finsler-spm

Code for the paper *Finsler shortest-path ray tracing with a reusable shape matrix for near-surface refraction tomography in anisotropic rock* (M. Arvanitis, submitted to Computers & Geosciences).

qP traveltimes and rays in 2-D weakly anisotropic, tilted transversely isotropic media, computed as Finsler geodesics on a forward-star graph. The Finsler norm is written as axial slowness times a shape factor, so the edge weights for any slowness model are `w = E @ s`, with a sparse shape matrix `E` built once per anisotropy model, and the tomographic sensitivity matrix is `G = P @ E` (`P`: path-edge incidence).

## Files

| File | Purpose |
|---|---|
| `finsler_spm.py` | Finsler norm (Thomsen weak anisotropy), `Shape`, `Model`, `Graph`, shape matrix, rays, kernels |
| `invert.py` | test model, regularised Gauss-Newton inversion (LSQR), metrics; `invert_E` uses the shape matrix |
| `verify.py` | accuracy against analytic homogeneous-TI and two-layer head-wave traveltimes |
| `forward_bias.py` | first-arrival differences, Finsler vs isotropic |
| `run_all.py` | 4 scenarios, all variants, 10 paired noise realisations |
| `timing.py` | cost of direct weights, shape matrix, Dijkstra |
| `make_figures.py` | figures and `results/results_inversion_summary.json` |
| `tests/` | pytest suite |
| `results/` | all results used in the paper (`results/runs`: one JSON per inversion) |

## Use

```
pip install -r requirements.txt
pytest -q
python verify.py
python forward_bias.py
python run_all.py 0 1        # part 0 of 1 (use "0 2" and "1 2" for two processes)
python timing.py
python make_figures.py
```

Minimal example:

```python
import numpy as np
from finsler_spm import Shape, Model, Graph
shape = Shape([(0.0, 0.0), (0.2, 0.1)])            # classes: isotropic, TI (eps, delta)
s = np.full((15, 60), 1 / 2200.0)                  # slowness along the symmetry axis, 2 m cells
m = Model(s, np.ones((15, 60), int), np.full((15, 60), np.deg2rad(30)), 2.0, shape)
g = Graph(120, 30, 0.5, R=6)
E = g.shape_matrix(m)                              # built once
T, P = g.solve_E(E, s.ravel(), [g.node_at(0, 0)])  # traveltimes and predecessors
```

Requires Python >= 3.9, NumPy, SciPy, Matplotlib. Licence: MIT.
Contact: Michael Arvanitis, michael.arvanitis222@gmail.com
