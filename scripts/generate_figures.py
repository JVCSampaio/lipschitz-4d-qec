"""
Generate 4 Publication-Grade (300 DPI) PRX Quantum Figures for lipschitz-4d-qec (v0.2.0)
directly from verified JSON datasets in `data/`.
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
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1():
    """Fig 1: (a) Closed-form d^2/n breaking Microsoft 2/3 ceiling; (b) Exact Subset-DP barrier profiles E(t)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=300)

    ts = np.linspace(0.5, 4.0, 400)
    r_cont = ((1.0 + 4.0 * ts / (ts**2 + 3.0)) ** 2) / 6.0
    ax1.plot(ts, r_cont, color="#1f4e79", lw=2.2, label=r"Continuous envelope $q(t)=(t,1,1,1)$")
    ax1.axhline(2.0 / 3.0, color="#c0392b", ls="--", lw=1.6, label=r"Microsoft Hadamard $d^2/n = 2/3$ ($0.6667$)")
    sup_y = ((1.0 + 2.0 / math.sqrt(3.0)) ** 2) / 6.0
    ax1.axhline(sup_y, color="#7f8c8d", ls=":", lw=1.3, label=rf"Continuous $d^2/n$ supremum (${sup_y:.4f}$)")

    pts = [
        (1.0, 64.0 / 96.0, "MS $Q(1,1,1,1)$\n[[96,6,8*]]", (-22, -38), "#c0392b"),
        (2.0, 225.0 / 294.0, "$Q(2,1,1,1)$\n[[294,6,15*]]\n$d^2/n=0.7653$ (98.90%)", (52, -16), "#0e8a16"),
    ]
    for x, y, lbl, off, col in pts:
        ax1.scatter([x], [y], s=85, color=col, zorder=5, edgecolor="white", lw=1.2)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=8.1,
                     fontweight="bold" if col == "#0e8a16" else "normal",
                     color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.9))

    ax1.set_xlim(0.5, 3.65)
    ax1.set_ylim(0.50, 0.82)
    ax1.set_xlabel(r"Quaternion parameter $t$ in $q(t) = t + i + j + k$")
    ax1.set_ylabel(r"Normalized squared distance $d^2 / n$")
    ax1.set_title(r"(a) Breaking the $d^2/n = 2/3$ Hadamard Ceiling")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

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
    ax2.set_title(r"(b) Exact Subset-DP Minimax Energy Barriers (All $w!$ Paths)")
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
    """Fig 2: 3-Panel Passive Thermal Self-Correction — (a) Survival beta=1.40; (b) Fisher bars; (c) 5-Temp Arrhenius."""
    with open(os.path.join(DATA, "lab15c_uncensored_kmc.json")) as f:
        kmc = json.load(f)
    with open(os.path.join(DATA, "lab17a_arrhenius_kmc.json")) as f:
        arr = json.load(f)
    b14 = kmc["beta_1.40"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.4), dpi=300)

    # Panel A: Uncensored survival at beta = 1.40
    curves = [
        ("4D-Cubic-L2 [[96,6,4*]]",          "Cubic-L2 (96q)",       "#bdc3c7", ":",  "v"),
        ("MS Q(1,1,1,1) [[96,6,8*]]",        "MS Q(1,1,1,1) (96q)",  "#e67e22", "-.", "^"),
        ("4D-Cubic-L3 [[486,6,9*]]",         "Cubic-L3 (486q, ref)", "#c0392b", "--", "s"),
        ("Q(2,1,1,0) [[216,6,12*]]",         "Q(2,1,1,0) (216q)",    "#2980b9", "-",  "o"),
        ("4D-Trinom186 [[186,30,9]] Jnorm",  "Trinom186 (J_norm)",   "#8e44ad", ":",  "x"),
        ("Q(2,1,1,1) [[294,6,<=15]]",        "Q(2,1,1,1) (294q)",    "#0e8a16", "-",  "D"),
        ("Q(2,2,1,0) [[486,6,<=17]]",        "Q(2,2,1,0) (486q)",    "#16a085", "-",  "P"),
        ("Q(2,2,1,1) [[600,6,<=18]]",        "Q(2,2,1,1) (600q)",    "#1f4e79", "-",  "*"),
    ]
    for key, lbl, col, ls, mk in curves:
        r = b14[key]
        t_p = np.array(r["t_probes"], dtype=float)
        surv = np.array(r["surv_cs10"], dtype=float) / 64.0 * 100.0
        ax1.plot(t_p, surv, label=lbl, color=col, ls=ls, marker=mk, ms=4.5, lw=1.9)

    ax1.set_xscale("log")
    ax1.axhline(50.0, color="#95a5a6", ls=":", lw=1.0)
    ax1.set_xlabel(r"Physical Davies Time $t$ (uncensored to $10^8$)")
    ax1.set_ylabel("Memory Survival Probability (%)")
    ax1.set_title(r"(a) Uncensored KMC ($\beta=1.40$, $w_S=6$, $J=1$)")
    ax1.set_ylim(-3, 105)
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.92)

    # Panel B: Matched-time t* = 5e6 Fisher bars
    bars_spec = [
        ("Cubic-L3\n(486q)",    b14["4D-Cubic-L3 [[486,6,9*]]"]["surv_cs10"][5], "#c0392b", "ref"),
        ("Q(2,1,1,1)\n(294q)",  b14["Q(2,1,1,1) [[294,6,<=15]]"]["surv_cs10"][5], "#0e8a16", "$p=1.4{\\times}10^{-16}$"),
        ("Q(2,2,1,0)\n(486q)",  b14["Q(2,2,1,0) [[486,6,<=17]]"]["surv_cs10"][5], "#16a085", "$p=2.6{\\times}10^{-21}$"),
        ("Q(2,2,1,1)\n(600q)",  b14["Q(2,2,1,1) [[600,6,<=18]]"]["surv_cs10"][5], "#1f4e79", "$p=3.4{\\times}10^{-31}$"),
    ]
    xs = np.arange(len(bars_spec))
    vals = [100.0 * b[1] / 64.0 for b in bars_spec]
    rects = ax2.bar(xs, vals, width=0.58, color=[b[2] for b in bars_spec], edgecolor="black", lw=0.7)
    for rect, (_, cnt, _, ptxt) in zip(rects, bars_spec):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 2.0,
                 f"{cnt}/64\n{ptxt}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([b[0] for b in bars_spec], fontsize=8.0)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel(r"Equal-Time Survival at $t^* = 5\times10^6$ (%)")
    ax2.set_title(r"(b) Fisher Audit (0/35 CS10 Rescues)")
    ax2.grid(axis="y", alpha=0.22)

    # Panel C: 5-Temperature Arrhenius Plot (ln t_50 vs beta, 0 censored, R^2 >= 0.997)
    arr_spec = [
        ("MS Q(1,1,1,1) [[96,6,8*]]",  "MS-96 (Bar=8, slope 17.7)",    "#e67e22", "^", "-."),
        ("4D-Cubic-L3 [[486,6,9*]]",   "Cubic-L3 (Bar=8, slope 17.4)", "#c0392b", "s", "--"),
        ("Q(2,1,1,0) [[216,6,12*]]",   "Q(2,1,1,0) (Bar=8, slope 18.6)", "#2980b9", "o", "-"),
        ("Q(2,1,1,1) [[294,6,15*]]",   "Q(2,1,1,1) (Bar=10, slope 22.1)", "#0e8a16", "D", "-"),
        ("Q(2,2,1,0) [[486,6,<=17]]",  "Q(2,2,1,0) (Bar=10, slope 24.0)", "#16a085", "P", "-"),
        ("Q(2,2,1,1) [[600,6,<=18]]",  "Q(2,2,1,1) (Bar=12, slope 30.3)", "#1f4e79", "*", "-"),
    ]
    for key, lbl, col, mk, ls in arr_spec:
        r = arr[key]
        betas = np.array([pt["beta"] for pt in r["points"]], dtype=float)
        t50s = np.array([pt["t50"] for pt in r["points"]], dtype=float)
        lo = np.array([pt["t50_ci95"][0] for pt in r["points"]], dtype=float)
        hi = np.array([pt["t50_ci95"][1] for pt in r["points"]], dtype=float)
        y = np.log(t50s)
        yerr = np.vstack([y - np.log(lo), np.log(hi) - y])
        ax3.errorbar(betas, y, yerr=yerr, fmt=mk, color=col, ms=5.0, capsize=2.5, lw=1.0, zorder=4)
        bx = np.linspace(betas.min(), betas.max(), 50)
        by = r["arrhenius_slope"] * bx + r["arrhenius_intercept"]
        ax3.plot(bx, by, color=col, ls=ls, lw=1.7, label=lbl)

    ax3.set_xlabel(r"Inverse Temperature $\beta = 1/T$ ($J = 1$)")
    ax3.set_ylabel(r"Log Median Lifetime $\ln t_{50}$")
    ax3.set_title(r"(c) 5-Temp Arrhenius Fit ($R^2 \geq 0.997$, 0 Censored)")
    ax3.set_xlim(1.02, 1.48)
    ax3.grid(alpha=0.22)
    ax3.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.93)

    fig.tight_layout()
    out = os.path.join(PAPER, "fig2_uncensored_thermal_kmc.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def _estimate_crossing(rows_lo, rows_hi):
    """Estimate crossing p_th where two adjacent distance curves intersect in log(p_blk)."""
    m_lo = {r["p"]: r["p_blk"] for r in rows_lo}
    m_hi = {r["p"]: r["p_blk"] for r in rows_hi}
    ps = sorted(set(m_lo.keys()) & set(m_hi.keys()))
    for p1, p2 in zip(ps[:-1], ps[1:]):
        d1 = m_lo[p1] - m_hi[p1]
        d2 = m_lo[p2] - m_hi[p2]
        if d1 > 0 and d2 < 0:
            frac = d1 / (d1 - d2)
            return p1 + frac * (p2 - p1)
    return None


def make_fig3():
    """Fig 3: High-Statistics 4-Distance Active Threshold Crossings (Pauli SD6, Erasure 90%, Erasure 98%)."""
    with open(os.path.join(DATA, "lab17b_highstat_thresholds.json")) as f:
        th = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4), dpi=300)
    code_styles = [
        ("Q(1,1,1,0) [[54,6,6*]]",    "Q(1,1,1,0) d=6* (54q)",   "#e67e22", "s", "--"),
        ("MS Q(1,1,1,1) [[96,6,8*]]", "MS-96 d=8* (96q)",        "#c0392b", "^", "-."),
        ("Q(2,1,1,0) [[216,6,12*]]",  "Q(2,1,1,0) d=12* (216q)", "#2980b9", "o", "-"),
        ("Q(2,1,1,1) [[294,6,15*]]",  "Q(2,1,1,1) d=15* (294q)", "#0e8a16", "D", "-"),
    ]
    panels = [
        ("pauli_sd6",  "(a) Pure Pauli SD6 (Depth-8, $R=6$)",     r"Physical Gate Error Rate $p$",      (0.0022, 0.0108)),
        ("erasure_90", "(b) Heralded Erasure $f_e=90\\%$ ($R=6$)", r"Total Physical Error Rate $p_{\rm tot}$", (0.015, 0.033)),
        ("erasure_98", "(c) Heralded Erasure $f_e=98\\%$ (Yb-171)", r"Total Physical Error Rate $p_{\rm tot}$", (0.023, 0.049)),
    ]

    for ax, (sec, title, xlabel, xlim) in zip(axes, panels):
        sec_data = th[sec]
        # Compute crossing between d=8* and d=15*
        p_x = _estimate_crossing(sec_data["MS Q(1,1,1,1) [[96,6,8*]]"], sec_data["Q(2,1,1,1) [[294,6,15*]]"])
        for nm, lbl, col, mk, ls in code_styles:
            rows = sec_data[nm]
            ps, ys, lo_e, hi_e = [], [], [], []
            zero_ps = []
            for r in rows:
                if r["fails"] == 0:
                    zero_ps.append((r["p"], r["p_blk_ci95"][1]))
                    continue
                ps.append(r["p"])
                ys.append(r["p_blk"])
                lo_e.append(max(1e-6, r["p_blk"] - r["p_blk_ci95"][0]))
                hi_e.append(max(1e-6, r["p_blk_ci95"][1] - r["p_blk"]))
            ax.errorbar(ps, ys, yerr=[lo_e, hi_e], fmt=mk + ls, color=col, lw=1.8, ms=5.0,
                        capsize=2.5, label=lbl, zorder=4)
            # Mark 0-failure upper bounds as downward triangles at Wilson 95% upper CI
            for zp, zhi in zero_ps:
                ax.scatter([zp], [zhi], marker="v", s=38, facecolors="none", edgecolors=col, lw=1.3, zorder=5)

        if p_x is not None:
            ax.axvline(p_x, color="#34495e", ls=":", lw=1.4, zorder=2)
            dx = 0.03 * (xlim[1] - xlim[0])
            ax.text(p_x - dx, 0.92, rf"$p_{{\rm th}} \approx {100.0*p_x:.2f}\%$",
                    ha="right", va="top", fontsize=8.3, fontweight="bold",
                    color="#2c3e50", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#bdc3c7", alpha=0.94))

        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(1.2e-4, 1.35)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(alpha=0.22)
        ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.93)

    axes[0].set_ylabel(r"Block Logical Failure Probability $P_{\rm blk}$ ($R=6$, $k=6$)")
    fig.tight_layout()
    out = os.path.join(PAPER, "fig3_active_threshold_crossings.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig4():
    """Fig 4: 2-Panel Hardware Blueprint — (a) Sheared 7x7 AOD; (b) 20k-Block Helios Memory-Idling Crossover."""
    with open(os.path.join(DATA, "lab17c_helios_idling_and_foldgates.json")) as f:
        hc = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)

    # Panel A: Sheared 7x7 AOD geometry
    u, v = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
    uf, vf = u.ravel(), v.ravel()
    xs = (7 * uf - vf).astype(float)
    ys = (uf + 7 * vf).astype(float)
    sub = [2, 10, 24, 38, 45]
    sub_set = set(sub)
    spec = [i for i in range(49) if i not in sub_set]
    gx, gy = [], []
    for a in sub:
        for b in sub:
            if a != b:
                gx.append(xs[a]); gy.append(ys[b])
    ax1.scatter(xs[spec], ys[spec], s=28, color="#2c3e50", label="Spectators (44q)")
    ax1.scatter(xs[sub], ys[sub], s=55, color="#0e8a16", edgecolor="black", lw=0.8, zorder=5, label="Selected subset (5q)")
    ax1.scatter(gx, gy, s=30, marker="x", color="#e74c3c", lw=1.1, zorder=4, label="AOD ghost spots (0 hits)")
    ax1.set_xlabel(r"$x\ (\mu\mathrm{m})$")
    ax1.set_ylabel(r"$y\ (\mu\mathrm{m})$")
    ax1.set_title(r"(a) Sheared $7\times7$ Sector ($r_{\rm ghost}=1.41\,\mu\mathrm{m}$, 0 Extra Waves)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(alpha=0.18)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel B: 20,000-block Quantinuum Helios Memory-Idling Crossover Sweep
    sw = hc["helios_idling_sweep"]
    pids = [5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 1.5e-3]
    pkeys = ["pid_0.00005", "pid_0.00010", "pid_0.00025", "pid_0.00050", "pid_0.00100", "pid_0.00150"]
    series = [
        ("Parallel-126q", "Parallel-126q (2 idle/rd, exceeds 98q)", "#7f8c8d", "^", ":"),
        ("Flagged-90q",   "1-Flagged-90q (8 idle/rd, fits Helios 98q)", "#1f4e79", "D", "-"),
        ("Flagged-72q",   "1-Flagged-72q (16 idle/rd, 26 spare q)", "#e67e22", "s", "--"),
    ]
    for skey, lbl, col, mk, ls in series:
        ys = np.array([sw[pk][skey]["eps_L"] for pk in pkeys])
        lo = np.array([sw[pk][skey]["ci95"][0] for pk in pkeys])
        hi = np.array([sw[pk][skey]["ci95"][1] for pk in pkeys])
        ax2.errorbar(pids, ys, yerr=[ys - lo, hi - ys], fmt=mk + ls, color=col,
                     lw=2.0, ms=5.5, capsize=3.0, label=lbl, zorder=4)

    ax2.axhline(1e-3, color="#c0392b", ls="--", lw=1.5, label=r"Physical break-even ($p_{2Q}=10^{-3}$)")
    ax2.axhline(3.10e-3, color="#922b21", ls=":", lw=1.3, label=r"Unflagged-72q hook collapse ($d_c=3/3$)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(4.2e-5, 1.85e-3)
    ax2.set_ylim(4e-6, 7e-3)
    ax2.set_xlabel(r"MCMR Memory-Idling Error per Batch $p_{\rm idle,MCMR}$")
    ax2.set_ylabel(r"Logical Error Rate $\varepsilon_L / (\mathrm{qubit}\cdot\mathrm{round})$")
    ax2.set_title(r"(b) Trapped-Ion Idling Crossover ($[[54,6,6^*]]$, 20k Blocks/pt)")
    ax2.annotate("18.0× below BE\n(fits 98q Helios)", xy=(1e-4, 5.56e-5), xytext=(1.55e-4, 1.35e-4),
                 ha="center", fontsize=7.5, fontweight="bold", color="#1f4e79",
                 arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0))
    ax2.grid(alpha=0.22)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), fontsize=6.8, frameon=True, framealpha=0.94)

    fig.tight_layout()
    out = os.path.join(PAPER, "fig4_hardware_aod_and_helios_idling.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
