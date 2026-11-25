"""Cost of edge weighting (direct vs shape matrix E) and Dijkstra per source."""
import sys, os, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finsler_spm import *
from invert import true_model, SRC
tm, *_ = true_model(0.2, 0.1, 60, dx=2.0)
out = []
for h, R in [(1.0, 3), (1.0, 6), (0.5, 6), (0.5, 10), (0.25, 6)]:
    g = Graph(120, 30, h, R=R)
    t0 = time.time(); w = g.weights(tm); tw = time.time() - t0
    t0 = time.time(); E = g.shape_matrix(tm); tE = time.time() - t0
    t0 = time.time(); w2 = E @ tm.s.ravel(); tm_ = time.time() - t0
    t0 = time.time(); g.solve_E(E, tm.s.ravel(), [g.node_at(x, 0) for x in SRC]); td = (time.time() - t0) / len(SRC)
    out.append(dict(h=h, R=R, nodes=g.N, edges=int(g.src.size), nnzE=int(E.nnz), direct_weights_s=tw,
                    build_E_s=tE, spmv_s=tm_, dijkstra_per_source_s=td))
    print(out[-1], flush=True)
json.dump(out, open("results_timing.json", "w"), indent=1)
