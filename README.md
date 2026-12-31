# `lipschitz-4d-qec` (v0.2.0)

**4D Lipschitz Quaternion Toric Codes: Exceeding the $d^2/n = 2/3$ Hadamard Benchmark, 5-Temperature Arrhenius Thermal Stability, High-Statistics Active Thresholds, and Hardware-Aware Compilers**

[![CI](https://github.com/JVCSampaio/lipschitz-4d-qec/actions/workflows/ci.yml/badge.svg)](https://github.com/JVCSampaio/lipschitz-4d-qec/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25738189.svg)](https://doi.org/10.5281/zenodo.25738189)

---

## Core Verified Results (All Independently Reproducible)

Every code in the 4D Lipschitz quaternion family $\mathbb{T}^4_q = \mathbb{Z}^4 / M(q)\mathbb{Z}^4$ ($q = a + bi + cj + dk \in \mathbb{H}(\mathbb{Z})$) preserves the **exact local geometry** of the standard 4D cubic toric code — stabilizer weight $w_S = 6$, qubit degree $\text{deg} = 4$, bilateral metacheck weight $w_M = 8$, zero Tanner-graph 4-cycles ($c_4 = 0$), exact Hodge self-duality $H_Z \cong H_X \implies d_X = d_Z$, and exact **Depth-1 transversal `Fold-H` and full-rank `6/6` `Fold-CZ` logical gates** (`0` fixed points) — while achieving homothetic energy-barrier scaling $\Delta E^\ddagger(s \cdot q) \propto s = \Theta(n^{1/4}) \to \infty$ at **identical 6-body local check weight ($w_S = 6$)** over the standard 4D cubic toric Hamiltonian.

### 1. Live MILP Distance Certificates & Exceeding the Microsoft $d^2/n = 2/3$ Benchmark
Building directly on 4D rotated HNF toric lattice codes introduced for active QEC by Aasen, Hastings, Kliuchnikov *et al.* (`arXiv:2506.15130`, whose benchmark `[[96, 6, 8*]]` corresponds to $q = 1+i+j+k$ with $d^2/n = 2/3$), our standalone live solver (`scripts/reprove_milp_exact.py`, reading **zero** stored JSON files) certifies from scratch via symmetry-broken HiGHS MILP (`36/36` subproblems per code, `37s` total across all four certified codes on 6 cores) and exact Hodge self-duality:

| Code (`w_S=6, deg=4, w_M=8, c4=0`) | HNF | SNF (Exact Group) | Certified Parameters | $d^2/n$ | Exact Subset-DP Barrier | Depth-1 Fold-CZ Pairs (`rank=6/6`) | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `4D-Cubic-L3` | `[3,3,3,3]` | $\mathbb{Z}_3^4$ | `[[486, 6, 9*]]` | `0.1667` | **`8`** (`2·3 + 2`) | — | Exact MILP + DP |
| `4D-Quat(1,1,1,0)` | `[1,1,3,3]` | $\mathbb{Z}_3^2$ | `[[54, 6, 6*]]` | `0.6667` | **`6`** | `27` (`diag_S=0`) | Exact MILP + DP *(bivector area `7 > d=6*`)* |
| `MS = Q(1,1,1,1)` | `[1,2,2,4]` | $\mathbb{Z}_2^2 \times \mathbb{Z}_4$ | `[[96, 6, 8*]]` | `0.6667` | **`8`** | `48` (`diag_S=0`) | Exact MILP + DP |
| **`4D-Quat(2,1,1,0)`** | `[1,1,6,6]` | $\mathbb{Z}_6^2$ | **`[[216, 6, 12*]]`** | `0.6667` | **`8`** | `108` (`diag_S=0`) | **Exact MILP (`36/36` infeasible $\le 11$)** |
| **`4D-Quat(2,1,1,1)`** | `[1,1,7,7]` | **$\mathbb{Z}_7^2$** | **`[[294, 6, 15*]]`** | **`0.7653`** | **`10`** | **`147`** (`diag_S=0`) | **Exact MILP (`30/30 + 6/6` infeasible $\le 14$)** |
| `4D-Quat(2,2,1,0)` | `[1,1,9,9]` | $\mathbb{Z}_9^2$ | `[[486, 6, ≤17]]` | `≤0.5947` | `10` *(search)* | `243` (`diag_S=0`) | Same $n=486$ as `4D-Cubic-L3` |
| `4D-Quat(2,2,1,1)` | `[1,2,5,10]` | $\mathbb{Z}_{10}^2$ | `[[600, 6, ≤18]]` | `≤0.5400` | `12` *(search)* | `300` (`diag_S=0`) | Explicit SNF $\mathbb{Z}_{10}\times\mathbb{Z}_{10}$ |

- **Why exact $\mathbb{F}_2$ MILP is mandatory (Scope of the $+14.7959\%$ comparison):** `4D-Quat(1,1,1,0)` has minimum fundamental bivector $\ell_1$-area `7`, yet exact $\mathbb{F}_2$ distance $d = 6^*$. Our computational HiGHS MILP certificate (`scripts/reprove_milp_exact.py`, explicitly verifying both upper-bound dual witnesses of weights `6, 8, 12, 15` and `36/36` infeasible lower-bound subproblems across all 6 orientations and 6 independent dual functionals under exact Hodge self-duality) establishes $d_X = d_Z = 15^*$ for `4D-Quat(2,1,1,1)` (`[[294, 6, 15*]]`). Its ratio $d^2/n = 225/294 = 0.765306$ exceeds $d^2/n = 2/3$ of `Q(1,1,1,1)` (`[[96, 6, 8*]]`) by **$+14.7959\%$** ($k d^2/n = 4.592$ vs.\ $4.000$, capturing `98.90%` of the continuous $d^2/n$ envelope supremum $(1 + 2/\sqrt{3})^2 / 6 = 0.7738$). This $+14.7959\%$ comparison is scoped strictly to the static code-parameter ratio $d^2/n$ relative to `Q(1,1,1,1)` (`Q96`) and does not by itself imply global hardware superiority, lower spacetime volume, or better active decoding efficiency under noise; passive thermal stability and active thresholds reported below are separate numerical studies requiring independent audit.

### 2. Uncensored C++20 Davies Thermal Bath KMC & 5-Temperature Arrhenius Scaling
Executed with `cpp/davies_kmc_fast.cpp` (6-thread $O(1)$-bucketed Gillespie KMC, **0 step-censored trajectories across every temperature and every code**) and audited with **`BP+OSD-CS10`** (**0/35 readout rescues; no decoder artifacts detected**):

#### A. 5-Temperature Arrhenius Activation-Barrier Fits ($\beta \in \{1.05, 1.15, 1.25, 1.35, 1.45\}$, $64$ traj/pt, $J = 1$, $0$ censored)
Linear fits of $\ln t_{50}(\beta) = \Delta E_{\text{eff}}\,\beta + c$ prove the lifetime jump is a genuine macroscopic activation-barrier increase — not an entropic prefactor:

| Code (`w_S=6, deg=4, J=1`) | $n$ | Exact $2J \cdot \text{Bar}$ | Arrhenius Slope $\Delta E_{\text{eff}}$ | Ratio $\Delta E_{\text{eff}} / (2J\cdot\text{Bar})$ | $R^2$ | Censored |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `4D-Cubic-L3 [[486,6,9*]]` | 486 | `16` | `17.38 ± 0.45` | `1.086` | `0.9979` | `0` |
| `MS Q(1,1,1,1) [[96,6,8*]]` | 96 | `16` | `17.71 ± 0.42` | `1.107` | `0.9983` | `0` |
| `Q(2,1,1,0) [[216,6,12*]]` | 216 | `16` | `18.55 ± 0.26` | `1.160` | `0.9994` | `0` |
| **`Q(2,1,1,1) [[294,6,15*]]`** | **294** | **`20`** | **`22.12 ± 0.49`** | `1.106` | **`0.9985`** | **`0`** |
| **`Q(2,2,1,0) [[486,6,≤17]]`** | **486** | **`20`** | **`23.97 ± 0.76`** | `1.198` | **`0.9970`** | **`0`** |
| **`Q(2,2,1,1) [[600,6,≤18]]`** | **600** | **`24`** | **`30.29 ± 0.64`** *(4 temps $\le 1.35$)* | `1.262` | **`0.9991`** | **`0`** |

#### B. Equal-Time Survival Audit at $\beta = 1.40$ up to $t = 10^8$ (`0` censored, `0/35` CS10 rescues)
- `4D-Cubic-L3` (`486q`): **`2/64` (`3.1%`)** at $t^* = 5\times 10^6$, `0/64` at $t = 10^8$.
- **`Q(2,1,1,1)` (`294q`, 39.5% fewer qubits!)**: **`45/64` (`70.3%`)** at $t^* = 5\times 10^6$ (Fisher **`p = 1.38e-16`**, `~20×` median lifetime).
- **`Q(2,2,1,0)` (`486q`, exact same $n$!)**: **`52/64` (`81.2%`)** at $t^* = 5\times 10^6$ (Fisher **`p = 2.64e-21`**, `~40×` median lifetime).
- **`Q(2,2,1,1)` (`600q`, `Bar=12`)**: **`62/64` (`96.9%`)** at $t^* = 5\times 10^6$ (Fisher **`p = 3.40e-31`**) and **`40/64` (`62.5%`)** alive at $t = 10^8$ (`>200×`).

### 3. High-Statistics Active QEC Thresholds & Hardware-Aware Bridges
- **4-Distance Active Threshold Crossings (`d = 6*, 8*, 12*, 15*`, `Depth-8` zero-idle, $R = 6$, `BpLsdDecoder`, `data/lab17b_highstat_thresholds.json`):**
  - **Pure Pauli SD6:** Clean 4-way crossing at **`p_th^Pauli ≈ 0.90%`** (up to `18,000` shots/pt; `Q(2,1,1,1)` reaches `0/6,000` at $p = 0.0035$ and `4/3,600` [`0.11%`] at $p = 0.0045$ vs. `6.07%` for $d=6^*$ and `1.67%` for `MS-96`; zero hook degradation `d_circ = 15/15`).
  - **Heralded Neutral-Atom Erasure `90%`:** Clean 4-way crossing at **`p_th^{90%} ≈ 2.65%`** (`3.0×` threshold lift; `p = 0.016`: `3.54% > 0.96% > 0.13% > 0.08%`).
  - **Heralded Neutral-Atom Erasure `98%` (Yb-171):** Clean 4-way crossing at **`p_th^{98%} ≈ 3.26%`** (`3.7×` threshold lift; `p = 0.024`: `5.37% > 1.00% > 0.17% > 0.13%` $\to$ `p = 0.036`: `64.8% < 74.5% < 84.2% < 90.2%`).
- **Exact Sheared-Sector $7\times 7$ Neutral-Atom AOD Compiler (`lipschitz_qec/aod_compiler.py`):** Exact chromatic optimality ($\chi = \omega = [2, 2, 4, 4]$ waves) proves **0 extra AOD waves and 0 extra $\mu\text{s}$** vs. square grids (`409.8 / 1028.6 µs`), while eliminating arbitrary-subset ghost-spot collisions from **`15.38 → 0.00`** ($r_{\text{ghost}} = 1.414\,\mu\text{m}$, $d_{\text{atom}} = 7.071\,\mu\text{m}$, $W = 48\,\mu\text{m}$).
- **20,000-Block Quantinuum Helios (`98q`) Memory-Idling Crossover (`Baby Koszul [[54, 6, 6*]]`, `data/lab17c_helios_idling_and_foldgates.json`):**
  - Unflagged sequential MCMR (`72q`) collapses via weight-3 hooks (`d_circ = 3/3`, $\varepsilon_L = 3.10\times 10^{-3}$, `0.3×` worse than break-even).
  - Adding 1 flag per syndrome ancilla restores bilateral **`d_circ = 6/6`**, with explicit physical idling trade-off across $p_{\text{idle,MCMR}} \in [5\times 10^{-5}, 1.5\times 10^{-3}]$ ($p_{2Q} = 10^{-3}, p_{1Q} = 5\times 10^{-5}, p_{\text{MR}} = 10^{-3}, R = 6$):
    - `Parallel-126q` (`2` idle ops/rd, exceeds Helios `98q` by `28q`): **`80.0×` below break-even** at $p_{\text{idle}} = 10^{-4}$ (`9/20,000`, $\varepsilon_L = 1.25\times 10^{-5}$).
    - **`1-Flagged-90q` (`8` idle ops/rd, fits Helios `98q` with `8` spare qubits)**: **`18.0×` below break-even** at $p_{\text{idle}} = 10^{-4}$ (`40/20,000`, $\varepsilon_L = 5.56\times 10^{-5}$; `25.7×` at $5\times 10^{-5}$), staying **`3.5×` below break-even even at $p_{\text{idle}} = 1.5\times 10^{-3}$**!
    - `1-Flagged-72q` (`16` idle ops/rd, `26` spare qubits): `16.0×` below break-even at $10^{-4}$ (`45/20,000`), crossing break-even at $p_{\text{idle}} \approx 1.4\times 10^{-3}$.
  - Syntax-verified OpenQASM 3.0 circuits are included in `qasm/`.
- **Competitive Architectural Positioning:** Compared against `6` rotated Surface Code $d=15$ patches (`1,350` data / `2,694` total qubits), `Q(2,1,1,1) [[294,6,15*]]` (`686` total qubits) achieves a **`4.59×` data-qubit (`3.93×` total-qubit) reduction** with single-shot capability and Depth-1 Fold-H/CZ. Compared against `2` blocks of IBM Gross `[[144,12,12]]` (`288` data / `576` total qubits), Gross provides `4×` higher logical density ($k=24$ vs $k=6$) in comparable physical footprint, whereas `Q(2,1,1,1)` trades logical rate for higher certified distance (`15*` vs `12`), bilateral single-shot metachecks (`w_M=8`), Depth-1 transversal Fold-H/CZ, and passive thermal stability.

---

## Quick Verification & Live From-Scratch MILP Re-Certification

**Transparent separation of verification layers:**
1. **Live algebraic, circuit & QASM verification (<15s):** `pytest` and `scripts/verify_all_theorems.py` recompute from scratch all quaternion identities, SNF, $c_4=0$, Hodge self-duality, Depth-1 `Fold-H`/`Fold-CZ`, Subset-DP barrier on `4D-Cubic-L3`, `p=0` Stim determinism, sheared-AOD chromatic waves, OpenQASM 3.0 bounds, and live MILP proofs of `Q(1,1,1,0)` and `Q(1,1,1,1)`.
2. **Live from-scratch HiGHS MILP distance re-certification (~37s on 6 cores, ZERO JSONs read):** `scripts/reprove_milp_exact.py --codes all` independently re-solves all `144/144` symmetry-broken MILP subproblems (`36/36` each for `[[54,6,6*]]`, `[[96,6,8*]]`, `[[216,6,12*]]`, and `[[294,6,15*]]`) directly from `M(q)`.
3. **Stored Monte Carlo / KMC dataset audit (`data/*.json`):** Uncensored C++20 Davies KMC trajectories, 5-temperature Arrhenius fits, 4-distance active Stim threshold crossings, and 20,000-block Helios idling sweeps are archived as raw JSON datasets audited by `scripts/verify_all_theorems.py` and plotted by `scripts/generate_figures.py`.

```bash
pip install -e ".[dev]"
python -m pytest -v tests/test_lipschitz_suite.py
python scripts/verify_all_theorems.py
python scripts/reprove_milp_exact.py --codes all
python scripts/generate_figures.py
```

Compile the native C++20 Davies KMC engine:
```bash
clang++ -O3 -march=native -std=c++20 cpp/davies_kmc_fast.cpp -o davies_kmc_fast
```

## License & Citation
Apache-2.0 (see `LICENSE` and `CITATION.cff`).
