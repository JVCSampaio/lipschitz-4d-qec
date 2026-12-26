# `lipschitz-4d-qec` (v0.1.0)

**4D Lipschitz Quaternion Toric Codes: Exact Breaking of the $d^2/n = 2/3$ Ratio, Uncensored Weight-6 Thermal Self-Correction, and Hardware-Ready Neutral-Atom & Trapped-Ion Compilers**

[![CI](https://github.com/JVCSampaio/lipschitz-4d-qec/actions/workflows/ci.yml/badge.svg)](https://github.com/JVCSampaio/lipschitz-4d-qec/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## Core Verified Results (All Independently Reproducible)

Every code in the 4D Lipschitz quaternion family $\mathbb{T}^4_q = \mathbb{Z}^4 / M(q)\mathbb{Z}^4$ ($q = a + bi + cj + dk \in \mathbb{H}(\mathbb{Z})$) preserves the **exact local geometry** of the standard 4D cubic toric code — stabilizer weight $w_S = 6$, qubit degree $\text{deg} = 4$, bilateral metacheck weight $w_M = 8$, zero Tanner-graph 4-cycles ($c_4 = 0$), and exact Hodge self-duality $H_Z \cong H_X \implies d_X = d_Z$ — while achieving true homothetic asymptotic self-correction $\Delta E^\ddagger(s \cdot q) \propto s = \Theta(n^{1/4}) \to \infty$ with **zero perturbative-gadget weight penalty**.

### 1. Exact MILP Distance Theorems & Breaking the Microsoft $d^2/n = 2/3$ Ceiling
Building directly on 4D rotated HNF toric lattice codes introduced for active QEC by Aasen, Hastings, Kliuchnikov *et al.* (`arXiv:2506.15130`, whose benchmark `[[96, 6, 8*]]` corresponds to $q = 1+i+j+k$ with $d^2/n = 2/3$), we prove via symmetry-broken exact HiGHS integer programming (`36/36` subproblems) and exact Hodge self-duality:

| Code (`w_S=6, deg=4, w_M=8, c4=0`) | HNF | SNF (Exact Group) | Certified Parameters | $d^2/n$ | Exact Subset-DP Barrier | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `4D-Cubic-L3` | `[3,3,3,3]` | $\mathbb{Z}_3^4$ | `[[486, 6, 9*]]` | `0.1667` | **`8`** (`2·3 + 2`) | Exact MILP + DP |
| `4D-Quat(1,1,1,0)` | `[1,1,3,3]` | $\mathbb{Z}_3^2$ | `[[54, 6, 6*]]` | `0.6667` | **`6`** | Exact MILP + DP *(bivector area `7 > d=6*`)* |
| `MS = Q(1,1,1,1)` | `[1,2,2,4]` | $\mathbb{Z}_2^2 \times \mathbb{Z}_4$ | `[[96, 6, 8*]]` | `0.6667` | **`8`** | Exact MILP + DP |
| **`4D-Quat(2,1,1,0)`** | `[1,1,6,6]` | $\mathbb{Z}_6^2$ | **`[[216, 6, 12*]]`** | `0.6667` | **`8`** | **Exact MILP (`36/36` infeasible $\le 11$)** |
| **`4D-Quat(2,1,1,1)`** | `[1,1,7,7]` | **$\mathbb{Z}_7^2$** | **`[[294, 6, 15*]]`** | **`0.7653`** | **`10`** | **Exact MILP (`30/30 + 6/6` infeasible $\le 14$)** |
| `4D-Quat(2,2,1,0)` | `[1,1,9,9]` | $\mathbb{Z}_9^2$ | `[[486, 6, ≤17]]` | `≤0.5947` | `10` *(search)* | Same $n=486$ as `4D-Cubic-L3` |
| `4D-Quat(2,2,1,1)` | `[1,2,5,10]` | $\mathbb{Z}_{10}^2$ | `[[600, 6, ≤18]]` | `≤0.5400` | `12` *(search)* | Explicit SNF $\mathbb{Z}_{10}\times\mathbb{Z}_{10}$ |

- **Why exact $\mathbb{F}_2$ MILP is mandatory:** `4D-Quat(1,1,1,0)` has minimum fundamental bivector $\ell_1$-area `7`, yet exact $\mathbb{F}_2$ distance $d = 6^*$. Our exact MILP proof rules out any hidden $\mathbb{F}_2$ cycle of weight $\le 14$ in `4D-Quat(2,1,1,1)`, proving $d_X = d_Z = 15^*$, $d^2/n = 225/294 = 0.765306 > 2/3$ ($+14.8\%$, $k d^2/n = 4.592$ vs.\ $4.000$ for Microsoft 4D Hadamard, capturing $98.90\%$ of the continuous $d^2/n$ envelope supremum $(1 + 2/\sqrt{3})^2 / 6$ ($99.45\%$ in $d/\sqrt{n}$)).

### 2. Uncensored Native C++20 Davies Thermal Bath KMC up to $t = 10^8$ (`β = 1.40, J = 1.0`)
Executed with `cpp/davies_kmc_fast.cpp` (6-thread $O(1)$-bucketed Gillespie KMC, **0 step-censored trajectories across all 9 codes × 64 runs up to $t = 10^8$**) and audited with **`BP+OSD-CS10`** (**0/35 readout rescues** — proving pure thermal decay with zero decoder artifacts):

| Code (`J = 1.0` unless noted) | $n$ | $k$ | Surv. $t^*=10^6$ | Surv. $t^*=5\times 10^6$ | Surv. $t^*=10^7$ | Surv. $t^*=10^8$ | Median $t_{50}$ | Equal-Time Fisher vs. `Cubic-L3` ($t^*=5\times 10^6$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4D-Cubic-L3 [[486,6,9*]]` | 486 | 6 | `15/64` | **`2/64` (3.1%)** | `2/64` | `0/64` | `[5e5, 1e6]` | *(reference)* |
| `MS Q(1,1,1,1) [[96,6,8*]]` | 96 | 6 | `8/64` | `3/64` | `0/64` | `0/64` | `[1e5, 5e5]` | — |
| `Q(2,1,1,0) [[216,6,12*]]` | 216 | 6 | `26/64` | `5/64` | `2/64` | `1/64` | `[5e5, 1e6]` | `p = 4.50e-3` *(at $t^*=10^5$)* |
| **`Q(2,1,1,1) [[294,6,15*]]`** | **294** | 6 | `57/64` | **`45/64` (70.3%)** | **`34/64` (53.1%)** | `0/64` | **`[1e7, 5e7]` (~20×)** | **`p = 1.38e-16`** *(39.5% fewer qubits!)* |
| **`Q(2,2,1,0) [[486,6,≤17]]`** | **486** | 6 | `60/64` | **`52/64` (81.2%)** | **`45/64` (70.3%)** | `1/64` | **`[1e7, 5e7]` (~40×)** | **`p = 2.64e-21`** *(exact same $n=486$!)* |
| **`Q(2,2,1,1) [[600,6,≤18]]`** | **600** | 6 | `63/64` | **`62/64` (96.9%)** | **`60/64` (93.8%)** | **`40/64` (62.5%)** | **`> 1e8` (>200×)** | **`p = 3.40e-31`** |
| `4D-Koszul144 [[144,12,8*]]` | 144 | 12 | `1/64` | `0/64` | `0/64` | `0/64` | `[1e5, 5e5]` | *($J_{\text{norm}}=0.800$, gap-matched)* |
| `4D-Trinom186 [[186,30,9]]` | 186 | 30 | `45/64` | `7/64` | `2/64` | `0/64` | `[1e6, 5e6]` | *($J_{\text{norm}}=0.667$, gap-matched)* |

### 3. Hardware-Ready Active QEC Bridges (Neutral Atoms & Trapped Ions)
- **Active `Depth-8` Zero-Idle Stim 1.16:** `Q(2,1,1,1)` preserves full circuit-level distance **`d_circ = 15/15`** (zero hook degradation; `0/4,000` failures at `SD6` and `SI1000-1x p = 0.002` under `Full BP+OSD-CS4`, and `0–2/4,000` under `W=3, 40it` 0% OSD).
- **Exact Sheared-Sector $7\times 7$ Neutral-Atom AOD Compiler (`lipschitz_qec/aod_compiler.py`):** Exact chromatic optimality ($\chi = \omega = [2, 2, 4, 4]$ waves) proves **0 extra AOD waves and 0 extra $\mu\text{s}$** vs. square grids (`409.8 / 1028.6 µs`), while eliminating arbitrary-subset ghost-spot collisions from **`15.38 → 0.00`** ($r_{\text{ghost}} = 1.414\,\mu\text{m}$, $d_{\text{atom}} = 7.071\,\mu\text{m}$, $W = 48\,\mu\text{m}$). Full `Depth-8` round duration is `3.606 ms` ($p_{T_2} = 1.20\times 10^{-3}$ at $T_2 = 1.5\text{ s}$).
- **Heralded Neutral-Atom Erasure Conversion:** Raises effective threshold from `~0.75%` (Pauli) to **`>2.5%`** (`98%` Yb-171 erasure): `Q(2,1,1,1)` achieves **`0/600`** failures even at $p_{\text{tot}} = 0.025$ (`97.5%` 2Q fidelity), and 30-logical `K186` achieves **`0/300`** at $p_{\text{tot}} = 0.008$ (`99.2%` 2Q).
- **1-Flagged MCMR "Baby Koszul" (`[[54, 6, 6*]]` in `72q` & `90q`, OpenQASM 3.0 ready for Quantinuum Helios `98q`):** Fixes sequential-MCMR hook degradation (`d_circ = 3/3 → 6/6` bilateral), beating even unflagged `Full-Parallel-126q` (`d_circ = 6/5`, `1.7×` break-even) by **`12.0×`** (`14/8,000`, $\varepsilon_L = 4.87\times 10^{-5}$, **`20.6×` below break-even**) while using `36–54` fewer physical qubits. Ready-to-run OpenQASM 3.0 circuits are included in `qasm/`.

---

## Quick Verification (< 15 seconds)

```bash
pip install -e ".[dev]"
pytest -v tests/test_lipschitz_suite.py
python scripts/verify_all_theorems.py
python scripts/generate_figures.py
```

Compile the native C++20 Davies KMC engine:
```bash
clang++ -O3 -march=native -std=c++20 cpp/davies_kmc_fast.cpp -o davies_kmc_fast
```

## License & Citation
Apache-2.0 (see `LICENSE` and `CITATION.cff`).
