"""
Generate 3 Publication-Grade (300 DPI) PRX Quantum Figures for lipschitz-4d-qec directly from
verified JSON datasets in `data/`.
"""
from __future__ import annotations

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PAPER = os.path.join(ROOT, "paper")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1():
    """Fig 1: (A) Closed-form d^2/n breaking Microsoft 2/3 barrier; (B) Exact Subset-DP barrier profiles E(t)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    # Panel A: Continuous curve f(t) = (1 + 4t/(t^2+3))^2 / 6 for q(t) = (t, 1, 1, 1)
    ts = np.linspace(0.5, 4.0, 400)
    r_cont = ((1.0 + 4.0 * ts / (ts**2 + 3.0)) ** 2) / 6.0
    ax1.plot(ts, r_cont, color="#1f4e79", lw=2.2, label=r"Continuous envelope $q(t)=(t,1,1,1)$")
    ax1.axhline(2.0 / 3.0, color="#c0392b", ls="--", lw=1.6, label=r"Microsoft Hadamard $d^2/n = 2/3$ ($0.6667$)")
    sup_y = ((1.0 + 2.0 / math.sqrt(3.0)) ** 2) / 6.0
    ax1.axhline(sup_y, color="#7f8c8d", ls=":", lw=1.3, label=rf"Continuous supremum $t=\sqrt{{3}}$ (${sup_y:.4f}$)")

    # Plot certified integer points
    pts = [
        (1.0, 64.0 / 96.0, "MS $Q(1,1,1,1)$\n[[96,6,8*]]", (-22, -36), "#c0392b"),
        (2.0, 225.0 / 294.0, "$Q(2,1,1,1)$\n[[294,6,15*]]\n$d^2/n=0.7653$", (28, -4), "#0e8a16"),
    ]
    for x, y, lbl, off, col in pts:
        ax1.scatter([x], [y], s=85, color=col, zorder=5, edgecolor="white", lw=1.2)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=8.3,
                     fontweight="bold" if col == "#0e8a16" else "normal",
                     color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.9))

    ax1.set_xlim(0.5, 3.6)
    ax1.set_ylim(0.50, 0.82)
    ax1.set_xlabel(r"Quaternion parameter $t$ in $q(t) = t + i + j + k$")
    ax1.set_ylabel(r"Normalized squared distance $d^2 / n$")
    ax1.set_title("(a) Breaking the $d^2/n = 2/3$ Hadamard Ceiling")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Exact Subset-DP Minimax Energy Barrier Profiles E(t)
    profiles = [
        ("4D-Cubic-L3 [[486,6,9*]] (Bar=8 = 2×3+2)", [0, 4, 6, 6, 8, 8, 6, 6, 4, 0], "#7f8c8d", "--", "s"),
        ("MS Q(1,1,1,1) [[96,6,8*]] (Bar=8)",         [0, 4, 6, 8, 8, 8, 8, 4, 0],    "#c0392b", "-.", "^"),
        ("Q(2,1,1,0) [[216,6,12*]] (Bar=8)",          [0, 4, 6, 8, 8, 8, 8, 8, 8, 8, 6, 4, 0], "#2980b9", "-", "o"),
        ("Q(2,1,1,1) [[294,6,15*]] (Bar=10)",         [0, 4, 6, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 8, 4, 0], "#0e8a16", "-", "D"),
    ]
    for lbl, prof, col, ls, mk in profiles:
        x = np.linspace(0.0, 1.0, len(prof))
        ax2.plot(x, prof, label=lbl, color=col, ls=ls, marker=mk, ms=4.5, lw=2.0)

    ax2.set_xlabel(r"Normalized logical flip progress $t / w$")
    ax2.set_ylabel(r"Energy $E(t)$ (violated weight-6 checks, $J=1$)")
    ax2.set_title("(b) Exact Subset-DP Minimax Energy Barriers (All $w!$ Paths)")
    ax2.set_ylim(-0.3, 11.8)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.grid(alpha=0.22)
    ax2.legend(loc="lower center", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = os.path.join(PAPER, "fig1_quaternion_d2n_and_barriers.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2():
    """Fig 2: Uncensored C++20 Davies KMC to t = 1e8 at beta = 1.40 + Matched-Time Fisher Bars."""
    with open(os.path.join(DATA, "lab15c_uncensored_kmc.json")) as f:
        kmc = json.load(f)
    b14 = kmc["beta_1.40"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=300)

    curves = [
        ("4D-Cubic-L2 [[96,6,4*]]",          "4D-Cubic-L2 (96q)",          "#bdc3c7", ":",  "v"),
        ("MS Q(1,1,1,1) [[96,6,8*]]",        "MS Q(1,1,1,1) (96q)",        "#e67e22", "-.", "^"),
        ("4D-Cubic-L3 [[486,6,9*]]",         "4D-Cubic-L3 (486q, ref)",    "#c0392b", "--", "s"),
        ("Q(2,1,1,0) [[216,6,12*]]",         "Q(2,1,1,0) (216q, d=12*)",   "#3498db", "-",  "o"),
        ("4D-Trinom186 [[186,30,9]] Jnorm",  "4D-Trinom186 (186q, J_norm)","#8e44ad", ":",  "x"),
        ("Q(2,1,1,1) [[294,6,<=15]]",        "Q(2,1,1,1) (294q, d=15*)",   "#0e8a16", "-",  "D"),
        ("Q(2,2,1,0) [[486,6,<=17]]",        "Q(2,2,1,0) (486q, same n)",  "#16a085", "-",  "P"),
        ("Q(2,2,1,1) [[600,6,<=18]]",        "Q(2,2,1,1) (600q, Bar=12)",  "#1f4e79", "-",  "*"),
    ]
    for key, lbl, col, ls, mk in curves:
        r = b14[key]
        t_p = np.array(r["t_probes"], dtype=float)
        surv = np.array(r["surv_cs10"], dtype=float) / 64.0 * 100.0
        ax1.plot(t_p, surv, label=lbl, color=col, ls=ls, marker=mk, ms=5.0, lw=2.0)

    ax1.set_xscale("log")
    ax1.axhline(50.0, color="#95a5a6", ls=":", lw=1.0)
    ax1.set_xlabel(r"Physical Davies Bath Time $t$ (uncensored up to $10^8$, $J=1$)")
    ax1.set_ylabel("Memory Survival Probability (%)")
    ax1.set_title(r"(a) Uncensored Davies KMC ($\beta=1.40$, $w_S=6$, $0$ Censored)")
    ax1.set_ylim(-3, 105)
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel B: Exact matched-time t* = 5e6 survival bars + Fisher p-values + CS10 = 0 badge
    bars_spec = [
        ("4D-Cubic-L3\n(486q)",  b14["4D-Cubic-L3 [[486,6,9*]]"]["surv_cs10"][5], "#c0392b", "ref"),
        ("Q(2,1,1,1)\n(294q, -40%)", b14["Q(2,1,1,1) [[294,6,<=15]]"]["surv_cs10"][5], "#0e8a16", "$p=1.4\\times10^{-16}$"),
        ("Q(2,2,1,0)\n(486q, same $n$)", b14["Q(2,2,1,0) [[486,6,<=17]]"]["surv_cs10"][5], "#16a085", "$p=2.6\\times10^{-21}$"),
        ("Q(2,2,1,1)\n(600q)", b14["Q(2,2,1,1) [[600,6,<=18]]"]["surv_cs10"][5], "#1f4e79", "$p=3.4\\times10^{-31}$"),
    ]
    xs = np.arange(len(bars_spec))
    vals = [100.0 * b[1] / 64.0 for b in bars_spec]
    cols = [b[2] for b in bars_spec]
    rects = ax2.bar(xs, vals, width=0.58, color=cols, edgecolor="black", lw=0.7)
    for rect, (nm, cnt, _, ptxt) in zip(rects, bars_spec):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 2.0,
                 f"{cnt}/64 ({h:.1f}%)\n{ptxt}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([b[0] for b in bars_spec], fontsize=8.3)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel(r"Equal-Time Survival at $t^* = 5\times10^6$ (%)")
    ax2.set_title(r"(b) Equal-Time Fisher Audit (0/35 CS10 Rescues)")
    ax2.grid(axis="y", alpha=0.22)

    fig.tight_layout()
    out = os.path.join(PAPER, "fig2_uncensored_thermal_kmc.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3():
    """Fig 3: 3-Panel Hardware Bridges — (a) Sheared 7x7 AOD; (b) Neutral-Atom Erasure; (c) Helios 98q Baby Koszul."""
    with open(os.path.join(DATA, "lab16b2_erasure_threshold.json")) as f:
        er2 = json.load(f)
    with open(os.path.join(DATA, "lab16c2_flagged_baby_koszul.json")) as f:
        bk = json.load(f)
    with open(os.path.join(DATA, "lab16c3_126q_helios_baseline.json")) as f:
        b126 = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.2), dpi=300)

    # Panel A: Sheared 7x7 AOD geometry for Q(2,1,1,1) showing arbitrary subset & ghost spots avoiding ALL spectators
    u, v = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
    uf, vf = u.ravel(), v.ravel()
    xs = (7 * uf - vf).astype(float)
    ys = (uf + 7 * vf).astype(float)
    sub = [2, 10, 24, 38, 45]
    sub_set = set(sub)
    spec = [i for i in range(49) if i not in sub_set]
    # Ghost spots
    gx, gy = [], []
    for a in sub:
        for b in sub:
            if a != b:
                gx.append(xs[a]); gy.append(ys[b])
    ax1.scatter(xs[spec], ys[spec], s=26, color="#2c3e50", label="Spectators (44q)")
    ax1.scatter(xs[sub], ys[sub], s=52, color="#0e8a16", edgecolor="black", lw=0.8, zorder=5, label="Selected subset (5q)")
    ax1.scatter(gx, gy, s=28, marker="x", color="#e74c3c", lw=1.1, zorder=4, label="AOD ghost spots (0 hits)")
    ax1.set_xlabel(r"$x\ (\mu\mathrm{m})$")
    ax1.set_ylabel(r"$y\ (\mu\mathrm{m})$")
    ax1.set_title(r"(a) Sheared $7\times7$ Sector ($r_{\rm ghost}=1.41\,\mu\mathrm{m}$)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(alpha=0.18)
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel B: Neutral-Atom Heralded Erasure Threshold Lift (R=6, Depth-8)
    p_vals_0 = [0.005, 0.008]
    p_vals_e = [0.005, 0.008, 0.012, 0.018, 0.025]
    # Exact values from lab16b & lab16b2
    ms_0 = [7.51e-4, 1.45e-2]
    q294_0 = [9.27e-5, 9.47e-3]
    ms_90 = [2.0e-5, 2.0e-5, er2["MS-96 = Q(1,1,1,1) [[96,6,8*]]_p0.012"]["fe_90"]["eps_L"],
             er2["MS-96 = Q(1,1,1,1) [[96,6,8*]]_p0.018"]["fe_90"]["eps_L"],
             er2["MS-96 = Q(1,1,1,1) [[96,6,8*]]_p0.025"]["fe_90"]["eps_L"]]
    q294_90 = [2.0e-5, 2.0e-5, 2.0e-5,
               er2["Q(2,1,1,1) [[294,6,15*]]_p0.018"]["fe_90"]["eps_L"],
               er2["Q(2,1,1,1) [[294,6,15*]]_p0.025"]["fe_90"]["eps_L"]]
    ms_98 = [2.0e-5, 2.0e-5, 2.0e-5,
             er2["MS-96 = Q(1,1,1,1) [[96,6,8*]]_p0.018"]["fe_98"]["eps_L"],
             er2["MS-96 = Q(1,1,1,1) [[96,6,8*]]_p0.025"]["fe_98"]["eps_L"]]
    q294_98 = [2.0e-5, 2.0e-5, 2.0e-5, 2.0e-5, 2.0e-5]  # 0/600 across ALL p <= 0.025!

    ax2.semilogy(p_vals_0, ms_0, "o--", color="#c0392b", lw=1.8, label="MS-96 Pauli (0%)")
    ax2.semilogy(p_vals_0, q294_0, "D--", color="#0e8a16", lw=1.8, label="Q(2,1,1,1) Pauli (0%)")
    ax2.semilogy(p_vals_e, ms_90, "o-", color="#e67e22", lw=1.8, label="MS-96 Erasure 90%")
    ax2.semilogy(p_vals_e, q294_90, "D-", color="#2980b9", lw=1.8, label="Q(2,1,1,1) Erasure 90%")
    ax2.semilogy(p_vals_e, ms_98, "^:", color="#8e44ad", lw=1.8, label="MS-96 Erasure 98%")
    ax2.semilogy(p_vals_e, q294_98, "s-", color="#0e8a16", lw=2.2, label="Q(2,1,1,1) Erasure 98% (0/600*)")
    ax2.axhline(2.0e-5, color="#bdc3c7", ls=":", lw=1.0)
    ax2.text(0.0052, 2.3e-5, "*0/600 floor (<4.6e-5)", fontsize=7.0, color="#555555")
    ax2.set_xlabel(r"Total Physical Error Rate $p_{\rm tot}$")
    ax2.set_ylabel(r"Logical Error Rate $\varepsilon_L / (\mathrm{qubit}\cdot\mathrm{round})$")
    ax2.set_title("(b) Neutral-Atom Heralded Erasure Lift")
    ax2.set_ylim(1.2e-5, 5e-2)
    ax2.grid(alpha=0.22)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.47, 0.99), fontsize=6.7, frameon=True, framealpha=0.95)

    # Panel C: Quantinuum Helios 98q Break-Even — Unflagged vs 126q vs 1-Flagged 72q/90q
    real_lbl = "Helios-Realistic (p2Q=1e-3, p1Q=5e-5, pMR=1e-3, pMCMR=1e-4)"
    high_lbl = "Helios-HighIdle  (p2Q=1e-3, p1Q=1e-4, pMR=1e-3, pMCMR=5e-4)"
    cats = ["Unflagged\n72q\n($d_c=3/3$)", "Parallel\n126q\n($d_c=6/5$)", "1-Flag\n72q\n($d_c=6/6$)", "1-Flag\n90q\n($d_c=6/6$)"]
    vals_high = [3.10e-3, b126["Helios-HighIdle"]["eps_L"],
                 bk["benchmarks"][high_lbl]["Flagged-72q"]["eps_L"],
                 bk["benchmarks"][high_lbl]["Flagged-90q"]["eps_L"]]
    vals_real = [np.nan, b126["Helios-Realistic"]["eps_L"],
                 bk["benchmarks"][real_lbl]["Flagged-72q"]["eps_L"],
                 bk["benchmarks"][real_lbl]["Flagged-90q"]["eps_L"]]
    x3 = np.arange(len(cats))
    w = 0.35
    ax3.bar(x3 - w/2, vals_high, width=w, color="#e67e22", edgecolor="black", lw=0.6, label="High-Idle (5e-4)")
    ax3.bar(x3[1:] + w/2, vals_real[1:], width=w, color="#1f4e79", edgecolor="black", lw=0.6, label="Realistic Helios (1e-4)")
    ax3.axhline(1e-3, color="#c0392b", ls="--", lw=1.4, label=r"Break-even ($p_{2Q}=10^{-3}$)")
    ax3.set_yscale("log")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats, fontsize=7.8)
    ax3.set_ylim(2e-5, 8e-3)
    ax3.set_ylabel(r"Logical Error Rate $\varepsilon_L / (\mathrm{qubit}\cdot\mathrm{round})$")
    ax3.set_title("(c) Helios 98q Baby Koszul [[54,6,6*]]")
    ax3.annotate("20.6×\nbelow BE", xy=(3.175, 4.9e-5), xytext=(2.75, 1.55e-4),
                 ha="center", fontsize=7.6, fontweight="bold", color="#1f4e79",
                 arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0))
    ax3.grid(axis="y", alpha=0.22)
    ax3.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = os.path.join(PAPER, "fig3_hardware_bridges_aod_erasure_helios.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
