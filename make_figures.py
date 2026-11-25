import numpy as np, json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from finsler_spm import *
from invert import true_model, z1, z2, LX, LZ, SRC, REC, V1, V2, V3

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.linewidth": 0.6})
INK, GRID = "#222222", "#d9d9d9"
COL = {"isotropic": "#c0392b", "finsler_true": "#1f5f8b", "finsler_uniform": "#4f9fbf",
       "finsler_half": "#8e7cc3", "assumed_e0.2": "#d68910"}
LAB = {"isotropic": "Isotropic", "finsler_true": "Finsler, correct", "finsler_uniform": "Finsler, whole section",
       "finsler_half": "Finsler, half ε and δ", "assumed_e0.2": "Finsler, ε=0.2 assumed"}

# ---------- Fig 1: indicatrices
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
psi = np.linspace(0, 2 * np.pi, 721)
for ax, (e, d, t, title) in zip(axs, [(0, 0, 0, "Isotropic"), (0.2, 0.1, 0, "VTI, ε=0.2, δ=0.1"),
                                     (0.2, 0.1, 60, "Tilted axis 60°")]):
    V = analytic_group_velocity(e, d, psi - np.deg2rad(t))
    ax.plot(V * np.sin(psi), V * np.cos(psi), color=INK, lw=1.2, label="Indicatrix (unit ball of F/s)")
    ax.plot(np.sin(psi), np.cos(psi), color="#999999", lw=0.8, ls="--", label="Isotropic, v = v₀")
    a = np.deg2rad(t)
    ax.plot([-1.4 * np.sin(a), 1.4 * np.sin(a)], [-1.4 * np.cos(a), 1.4 * np.cos(a)], color="#1f5f8b", lw=0.7, ls=":")
    ax.set_aspect("equal"); ax.set_xlim(-1.45, 1.45); ax.set_ylim(1.45, -1.45)
    ax.set_title(title); ax.set_xlabel("x component (v/v₀)")
    ax.grid(color=GRID, lw=0.4)
axs[0].set_ylabel("z component (v/v₀), down")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/Fig1_indicatrix.png", dpi=300); plt.close(fig)

# ---------- Fig 2: verification error map (h=0.5, R=6) + convergence
L = 60.0; v0 = 2000.0; e, d, t = 0.2, 0.1, np.deg2rad(60)
shape = Shape([(e, d)])
m = Model(np.full((30, 60), 1 / v0), np.zeros((30, 60)), np.full((30, 60), t), 1.0, shape)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
g = Graph(L, L / 2, 0.5, R=6)
T, P, A = g.solve(m, [g.node_at(L / 2, 0)])
xs = (np.arange(g.N) % g.nx) * 0.5 - L / 2; zs = (np.arange(g.N) // g.nx) * 0.5
Ta = np.hypot(xs, zs) / (v0 * analytic_group_velocity(e, d, np.arctan2(xs, zs) - t))
rel = np.where(np.hypot(xs, zs) > 2, (T[0] - Ta) / np.maximum(Ta, 1e-9) * 100, np.nan).reshape(g.nz, g.nx)
im = axs[0].imshow(rel, extent=[-30, 30, 30, 0], cmap="viridis", vmin=0, vmax=0.4)
axs[0].set_xlabel("x (m)"); axs[0].set_ylabel("z (m)"); axs[0].set_title("Relative error (%), h = 0.5 m, R = 6")
plt.colorbar(im, ax=axs[0], shrink=0.8)
conv = []
for R in [2, 3, 4, 5, 6, 8, 10]:
    g2 = Graph(L, L / 2, 1.0, R=R)
    T2, _, _ = g2.solve(m, [g2.node_at(L / 2, 0)])
    x2 = (np.arange(g2.N) % g2.nx) * 1.0 - L / 2; z2_ = (np.arange(g2.N) // g2.nx) * 1.0
    Ta2 = np.hypot(x2, z2_) / (v0 * analytic_group_velocity(e, d, np.arctan2(x2, z2_) - t))
    ok = np.hypot(x2, z2_) > 5
    r = (T2[0][ok] - Ta2[ok]) / Ta2[ok]
    conv.append((R, len(g2.stencil), r.mean() * 100, np.abs(r).max() * 100))
conv = np.array(conv)
axs[1].semilogy(conv[:, 0], conv[:, 2], "o-", color=INK, ms=3, label="mean")
axs[1].semilogy(conv[:, 0], conv[:, 3], "s--", color="#888888", ms=3, label="max")
axs[1].set_xlabel("Stencil radius R (nodes)"); axs[1].set_ylabel("Relative error (%)")
axs[1].legend(frameon=False); axs[1].grid(color=GRID, lw=0.4, which="both")
axs[1].set_title("Convergence (tilted TI)")
fig.tight_layout(); fig.savefig("figures/Fig2_verification.png", dpi=300); plt.close(fig)
json.dump(conv.tolist(), open("results_convergence.json", "w"))

# ---------- Fig 3: true model and rays, isotropic vs Finsler
tm, lay, X, Z = true_model(0.2, 0.1, 60)
tm_iso = Model(tm.s, np.zeros_like(tm.cls), np.zeros_like(tm.tilt), tm.dx, Shape([(0, 0)]))
g = Graph(LX, LZ, 0.5, R=6)
fig, ax = plt.subplots(figsize=(7.2, 2.6))
im = ax.imshow(1 / tm.s, extent=[0, LX, LZ, 0], cmap="cividis", aspect="auto", vmin=500, vmax=4800)
plt.colorbar(im, ax=ax, label="v₀ (m/s)", shrink=0.9)
for mod, c, lab in [(tm_iso, "#ffffff", "isotropic rays"), (tm, "#c0392b", "Finsler rays (tilted TI, 60°)")]:
    sn = g.node_at(10, 0)
    T, P, A = g.solve(mod, [sn])
    for k, xr in enumerate(np.arange(20, 121, 10.0)):
        rn = g.node_at(xr, 0); n = rn; xy = []
        while n != sn:
            xy.append(g.node_xz(n)); n = P[0][n]
        xy.append(g.node_xz(sn)); xy = np.array(xy)
        ax.plot(xy[:, 0], xy[:, 1], color=c, lw=0.8, label=lab if k == 0 else None)
ax.set_xlabel("Distance (m)"); ax.set_ylabel("Depth (m)")
ax.legend(loc="lower left", fontsize=7, frameon=True)
fig.tight_layout(); fig.savefig("figures/Fig3_model_rays.png", dpi=300); plt.close(fig)

# ---------- collect inversion runs
runs = [json.load(open(f)) for f in glob.glob("results/runs/*.json")]
scen = sorted(set(r["scenario"] for r in runs))
summary = {}
for sc in scen:
    summary[sc] = {}
    for v in sorted(set(r["variant"] for r in runs if r["scenario"] == sc)):
        rr = [r for r in runs if r["scenario"] == sc and r["variant"] == v]
        summary[sc][v] = {k: dict(median=float(np.median([r[k] for r in rr])),
                                  p10=float(np.percentile([r[k] for r in rr], 10)),
                                  p90=float(np.percentile([r[k] for r in rr], 90)))
                          for k in ["model_rel_err", "refr_bias_m", "refr_rmse_m", "layer2_v", "low_zone_v"]}
        summary[sc][v]["chi_final"] = dict(median=float(np.median([r["chi"][-1] for r in rr])))
        summary[sc][v]["n"] = len(rr)
        # paired comparison vs isotropic
        if v != "isotropic":
            iso = {r["real"]: r for r in runs if r["scenario"] == sc and r["variant"] == "isotropic"}
            dd = [r["model_rel_err"] - iso[r["real"]]["model_rel_err"] for r in rr if r["real"] in iso]
            summary[sc][v]["paired_err_diff"] = dict(median=float(np.median(dd)),
                                                     n_better=int(np.sum(np.array(dd) < 0)), n=len(dd))
json.dump(summary, open("results_inversion_summary.json", "w"), indent=1)

# ---------- Fig 4: inverted models, realisation 0, scenarios A and B
def get(sc, v):
    for r in runs:
        if r["scenario"] == sc and r["variant"] == v and r["real"] == 0:
            return np.array(r["v"]), np.array(r["zd"])
rows = [("A_VTI_e0.2", "isotropic"), ("A_VTI_e0.2", "finsler_true"),
        ("B_TTI60_e0.2", "isotropic"), ("B_TTI60_e0.2", "finsler_true")]
fig, axs = plt.subplots(5, 1, figsize=(6.4, 8.2), sharex=True)
tmA, *_ = true_model(0.2, 0.1, 0)
xc = (np.arange(60) + 0.5) * 2
im = axs[0].imshow(1 / tmA.s, extent=[0, LX, LZ, 0], cmap="cividis", aspect="auto", vmin=500, vmax=4800)
axs[0].set_title("True model (v₀); layer 2 anisotropic in scenarios A and B", loc="left", fontsize=8.5)
for ax, (sc, v) in zip(axs[1:], rows):
    vv, zd = get(sc, v)
    ax.imshow(vv, extent=[0, LX, LZ, 0], cmap="cividis", aspect="auto", vmin=500, vmax=4800)
    ax.plot(xc, zd, color="white", lw=1.0, ls="--")
    ax.plot(xc, z2(xc), color="#c0392b", lw=0.9)
    ax.set_title(f"{sc.split('_')[0]}: {LAB[v]} inversion", loc="left", fontsize=8.5)
for ax in axs:
    ax.set_ylabel("Depth (m)"); ax.set_ylim(25, 0)
axs[-1].set_xlabel("Distance (m)")
fig.colorbar(im, ax=axs, shrink=0.5, label="Velocity (m/s)")
fig.savefig("figures/Fig5_inversions.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------- Fig 5: metric summary across realisations
order = ["isotropic", "finsler_true", "finsler_uniform", "finsler_half", "assumed_e0.2"]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0))
metrics_ = [("layer2_v", "Layer-2 velocity (m/s)", 2200), ("low_zone_v", "Low-velocity zone (m/s)", 1500),
            ("model_rel_err", "Median relative model error", None)]
for ax, (k, lab, truth) in zip(axs, metrics_):
    for i, sc in enumerate(scen):
        vs = [v for v in order if v in summary[sc]]
        for j, v in enumerate(vs):
            vals = [r[k] for r in runs if r["scenario"] == sc and r["variant"] == v]
            y = i + (j - (len(vs) - 1) / 2) * 0.17
            ax.plot(vals, np.full(len(vals), y), "|", color=COL[v], ms=5, alpha=0.6)
            ax.plot(np.median(vals), y, "o", color=COL[v], ms=4, label=LAB[v] if (i == 0 or v == "assumed_e0.2") else None)
    if truth:
        ax.axvline(truth, color="#555555", lw=0.7, ls=":")
    ax.set_yticks(range(len(scen))); ax.set_yticklabels([s.split("_")[0] for s in scen] if ax is axs[0] else [])
    ax.set_xlabel(lab); ax.grid(color=GRID, lw=0.4, axis="x"); ax.set_ylim(len(scen) - 0.5, -0.5)
h, l = axs[0].get_legend_handles_labels()
uniq = dict(zip(l, h))
fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=5, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/Fig6_summary.png", dpi=300); plt.close(fig)

# ---------- Fig 6: forward differences
f = np.load("forward_panels.npz")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, key, title in [(axs[0], "T_vti", "VTI, ε=0.2, δ=0.1"), (axs[1], "T_tilt", "Tilted axis 60°")]:
    for k in [0, 6, 12]:
        ax.plot(f["REC"], (f[key][k] - f["T_iso"][k]) * 1e3, lw=1, label=f"shot at {f['SRC'][k]:.0f} m")
    ax.axhline(0, color="#999999", lw=0.5); ax.set_title(title); ax.set_xlabel("Receiver position (m)")
    ax.grid(color=GRID, lw=0.4)
axs[0].set_ylabel("t(Finsler) − t(isotropic, v₀) (ms)"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("figures/Fig4_forward.png", dpi=300); plt.close(fig)
print(json.dumps(summary, indent=1))
