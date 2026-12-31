"""
Independent Live HiGHS MILP Distance Re-Certification for 4D Lipschitz Quaternion Toric Codes.

Unlike `scripts/verify_all_theorems.py` (which runs fast algebraic/circuit checks and audits
stored JSON logs in <15s), this script RE-SOLVES every symmetry-broken HiGHS MILP subproblem
completely from scratch directly from `build_4d_toric_quotient(...)`, reading ZERO stored JSONs.

Usage:
    # Fast live MILP proof of Q(1,1,1,0)=[[54,6,6*]] and Q(1,1,1,1)=[[96,6,8*]] (~2s):
    python scripts/reprove_milp_exact.py --codes 54 96

    # Full live MILP proof of Q(2,1,1,0)=[[216,6,12*]] (36/36 subproblems):
    python scripts/reprove_milp_exact.py --codes 216

    # Full live MILP proof of Q(2,1,1,1)=[[294,6,15*]] (36/36 subproblems, ~1-2 min on 6 cores):
    python scripts/reprove_milp_exact.py --codes 294

    # Full live proof of all four certified codes (54, 96, 216, 294):
    python scripts/reprove_milp_exact.py --codes all
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from lipschitz_qec.algebra import (
    build_4d_toric_quotient,
    gf2_rref,
    quaternion_mat,
    verify_hodge_self_duality,
)

# Pre-extracted rank-6 dual logical bases (ker(H_X)/im(H_Z^T)) for ALL FOUR certified codes:
#   - Q54  [[ 54, 6,  6*]]: explicit weight-6 witnesses + full rank-6 dual basis
#   - Q96  [[ 96, 6,  8*]]: explicit weight-8 witnesses + full rank-6 dual basis
#   - Q216 [[216, 6, 12*]]: explicit weight-12 witnesses + full rank-6 dual basis
#   - Q294 [[294, 6, 15*]]: explicit weight-15 witnesses + full rank-6 dual basis
#
# Mathematical proof structure certified live below for every code:
#   1. Exact Hodge self-duality: P_row H_Z P_J = H_X => d_X = d_Z identically.
#   2. Upper bound (d <= d_target): verified directly on SPARSE_DUAL_SUPPORTS[n]
#      via zero X-syndrome (H_X L_sp^T = 0 mod 2), non-triviality & full rank 6
#      (rank([H_Z; L_sp]) == rank(H_Z) + 6), identical cohomology
#      (rank([H_Z; L_Z; L_sp]) == rank(H_Z) + 6), and min_j |supp_j| == d_target.
#   3. Dual functional independence: because L_sp spans the full 6D dual cohomology
#      ker(H_X)/im(H_Z^T), every non-trivial X-logical x in ker(H_Z)\im(H_X^T)
#      must satisfy l_dual^(j) . x = 1 (mod 2) for at least one j in {0..5}.
#   4. Six-orientation translation coverage: every nonzero x has a lexicographically
#      first active 2-cell sector s in {0..5}; transitive G_q translation symmetry
#      maps an active qubit in sector s to q0 = s*N while keeping sectors < s zero.
#      Thus ruling out wt <= d_target - 1 across all 6 x 6 = 36 subproblems (s, j)
#      computationally certifies d_X = d_Z >= d_target (via SciPy/HiGHS MILP).
SPARSE_DUAL_SUPPORTS: dict[int, list[list[int]]] = {
    54: [
        [0, 11, 26, 27, 29, 44, 53],
        [12, 13, 14, 30, 31, 32],
        [21, 24, 26, 39, 42, 43, 48, 52, 53],
        [29, 30, 34, 47, 48, 52],
        [38, 39, 43, 46, 50, 51],
        [45, 46, 47, 48, 49, 50, 51, 52, 53],
    ],
    96: [
        [8, 11, 22, 23, 51, 54, 55, 60, 70, 73, 84, 89],
        [24, 31, 40, 47, 56, 63, 72, 79],
        [32, 36, 40, 44, 64, 68, 73, 79, 82, 87, 90, 93],
        [0, 2, 4, 6, 33, 35, 37, 39, 64, 66, 68, 70],
        [48, 49, 50, 51, 60, 61, 62, 63],
        [81, 83, 84, 86, 89, 91, 92, 94],
    ],
    216: [
        [22, 41, 72, 107, 117, 136, 147, 154, 160, 166, 173, 215],
        [12, 13, 18, 19, 24, 62, 86, 92, 120, 121, 156, 194],
        [13, 45, 85, 95, 127, 140, 158, 180, 190, 199, 209, 212],
        [37, 47, 51, 55, 65, 69, 182, 186, 196, 200, 204, 214],
        [2, 12, 44, 47, 74, 78, 81, 84, 110, 119, 147, 153, 182, 191],
        [30, 35, 36, 61, 97, 103, 113, 118, 120, 131, 149, 156, 180, 193],
    ],
    294: [
        [8, 9, 16, 33, 40, 57, 58, 82, 132, 193, 204, 229, 236, 253, 278],
        [3, 63, 76, 81, 82, 87, 112, 125, 130, 179, 180, 185, 223, 228, 283],
        [13, 20, 32, 92, 100, 111, 118, 130, 142, 160, 190, 203, 258, 277, 288],
        [8, 9, 48, 91, 108, 140, 153, 162, 163, 178, 179, 227, 245, 262, 278],
        [28, 53, 61, 103, 111, 118, 174, 175, 190, 198, 217, 225, 232, 240, 272],
        [29, 40, 51, 85, 96, 127, 172, 203, 226, 237, 248, 259, 270, 282, 293],
    ],
}

CODE_SPECS: dict[int, tuple[tuple[int, int, int, int], int]] = {
    54: ((1, 1, 1, 0), 6),
    96: ((1, 1, 1, 1), 8),
    216: ((2, 1, 1, 0), 12),
    294: ((2, 1, 1, 1), 15),
}


def gf2_rank(M: np.ndarray) -> int:
    return int(gf2_rref(M)[0].shape[0])


def build_verified_dual_basis(code: dict) -> tuple[np.ndarray, dict]:
    """Return a verified 6-row dual cohomology basis L_Z_use spanning ker(H_X)/im(H_Z^T) and witness metadata."""
    n = code["n"]
    HX, HZ, LZ = code["H_X"], code["H_Z"], code["L_Z"]
    if n not in SPARSE_DUAL_SUPPORTS:
        raise KeyError(f"Missing explicit SPARSE_DUAL_SUPPORTS witness basis for n={n}")
    supports = SPARSE_DUAL_SUPPORTS[n]
    assert len(supports) == 6, f"Expected 6 dual basis supports for n={n}, got {len(supports)}"
    L_sp = np.zeros((6, n), dtype=np.uint8)
    for j, supp in enumerate(supports):
        assert len(set(supp)) == len(supp), f"Duplicate qubit index in dual support {j} of n={n}"
        assert all(0 <= q < n for q in supp), f"Out-of-range qubit index in dual support {j} of n={n}"
        L_sp[j, supp] = 1
    base_rank = gf2_rank(HZ)
    # Verify every individual witness has zero X-syndrome and is non-trivial modulo im(H_Z^T)
    assert np.all(((HX.astype(np.int32) @ L_sp.T.astype(np.int32)) & 1) == 0), "Dual basis not in ker(H_X)!"
    for j in range(6):
        assert gf2_rank(np.vstack([HZ, L_sp[j : j + 1]])) == base_rank + 1, f"Dual witness {j} is trivial!"
    assert gf2_rank(np.vstack([HZ, L_sp])) == base_rank + 6, "Sparse dual basis does not have full rank 6!"
    assert gf2_rank(np.vstack([HZ, LZ, L_sp])) == base_rank + 6, "Sparse dual basis does not span identical cohomology!"
    weights = [len(s) for s in supports]
    min_idx = int(np.argmin(weights))
    meta = {
        "weights": weights,
        "min_weight": int(weights[min_idx]),
        "min_weight_witness": list(supports[min_idx]),
        "syndrome_zero_all": True,
        "nontrivial_all": True,
        "dual_rank_over_stabilizers": 6,
        "identical_cohomology": True,
    }
    return L_sp, meta


def _solve_milp_subproblem(job: dict) -> dict:
    """
    Solve exact HiGHS MILP feasibility for:
      H_Z x = 0 (mod 2), l_dual . x = 1 (mod 2), 1 <= sum(x) <= max_wt,
      with symmetry-breaking x[0..s*N-1] = 0, x[s*N] = 1 and valid neighbor parity cuts.
    """
    t0 = time.perf_counter()
    HZ = job["HZ"]
    l_dual = job["l_dual"]
    max_wt = job["max_wt"]
    sec_s = job["sec_s"]
    N = job["N"]
    time_limit = job["time_limit"]
    m, n = HZ.shape

    q0 = sec_s * N
    fixed_zeros = list(range(q0))
    fixed_ones = [q0]

    # Valid parity cuts: for each check touching q0 with x[q0]=1, at least one other qubit in the check must be 1
    cut_rows = []
    for r in np.flatnonzero(HZ[:, q0]):
        nbrs = [int(v) for v in np.flatnonzero(HZ[r]) if int(v) != q0 and int(v) >= q0]
        cut_rows.append(nbrs)

    n_cuts = len(cut_rows)
    n_vars = n + m + 1
    c = np.zeros(n_vars, dtype=np.float64)
    c[:n] = 1.0

    rows, cols, vals = [], [], []
    for r in range(m):
        for col in np.flatnonzero(HZ[r]):
            rows.append(r)
            cols.append(int(col))
            vals.append(1.0)
        rows.append(r)
        cols.append(n + r)
        vals.append(-2.0)

    for col in np.flatnonzero(l_dual):
        rows.append(m)
        cols.append(int(col))
        vals.append(1.0)
    rows.append(m)
    cols.append(n + m)
    vals.append(-2.0)

    for col in range(n):
        rows.append(m + 1)
        cols.append(col)
        vals.append(1.0)

    for ci, nbrs in enumerate(cut_rows):
        for v in nbrs:
            rows.append(m + 2 + ci)
            cols.append(v)
            vals.append(1.0)

    n_cons = m + 2 + n_cuts
    A = csc_matrix((vals, (rows, cols)), shape=(n_cons, n_vars))
    lb_c = np.zeros(n_cons, dtype=np.float64)
    ub_c = np.zeros(n_cons, dtype=np.float64)
    lb_c[m] = 1.0
    ub_c[m] = 1.0
    lb_c[m + 1] = 1.0
    ub_c[m + 1] = float(max_wt)
    for ci in range(n_cuts):
        lb_c[m + 2 + ci] = 1.0
        ub_c[m + 2 + ci] = np.inf

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    ub[:n] = 1.0
    for zq in fixed_zeros:
        ub[zq] = 0.0
    for oq in fixed_ones:
        lb[oq] = 1.0
        ub[oq] = 1.0
    for r in range(m):
        ub[n + r] = float(min(int(HZ[r].sum()) // 2, max_wt // 2))
    ub[n + m] = float(min(int(l_dual.sum()) // 2, max_wt // 2))

    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=np.int32),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lb_c, ub_c),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0, "disp": False},
    )
    dt = time.perf_counter() - t0
    if res.status == 2:
        status, wit = "PROVEN_INFEASIBLE", None
    elif res.status == 0 or res.x is not None:
        status, wit = "FOUND_WITNESS", int(round(float(np.sum(res.x[:n]))))
    else:
        status, wit = f"TIMEOUT({res.status})", None
    return {
        "sec_s": int(sec_s),
        "dual_j": int(job["dual_j"]),
        "scipy_status": int(res.status),
        "message": str(res.message),
        "status": status,
        "wit": wit,
        "dt": round(dt, 4),
    }


def certify_code_live(n_code: int, workers: int = 6, time_limit: float = 120.0, verbose: bool = True) -> dict:
    """Independently certify exact distance d_X = d_Z = d* via live HiGHS MILP from scratch."""
    q, d_target = CODE_SPECS[n_code]
    t0 = time.perf_counter()
    M = quaternion_mat(*q)
    code = build_4d_toric_quotient(M, f"Q{q}")
    assert code["n"] == n_code and code["k"] == 6
    assert verify_hodge_self_duality(code), f"Hodge self-duality failed on Q{q}!"

    L_dual, wit_meta = build_verified_dual_basis(code)
    HZ, N = code["H_Z"], code["N"]

    # Step A: Verify explicit upper bound d <= d_target via witness check on ALL FOUR codes (54, 96, 216, 294)
    assert wit_meta["min_weight"] == d_target, (
        f"Expected weight-{d_target} verified witness for Q{q}, got {wit_meta['min_weight']}"
    )
    # Since H_X L_dual^T = 0 and L_dual is nontrivial in ker(H_X)/im(H_Z^T), d_Z <= d_target;
    # by exact Hodge self-duality (P_row H_Z P_J = H_X => d_X = d_Z), d_X = d_Z <= d_target.

    # Step B: Prove exact lower bound d >= d_target by ruling out ALL weight <= d_target - 1
    # across all 36 symmetry-broken subproblems (s in 0..5, j in 0..5).
    jobs = [
        {
            "HZ": HZ,
            "l_dual": L_dual[j],
            "max_wt": d_target - 1,
            "sec_s": s,
            "dual_j": j,
            "N": N,
            "time_limit": time_limit,
        }
        for s in range(6)
        for j in range(6)
    ]

    results = []
    if workers > 1 and n_code >= 216:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for fut in as_completed([ex.submit(_solve_milp_subproblem, job) for job in jobs]):
                r = fut.result()
                results.append(r)
                if verbose and r["status"] != "PROVEN_INFEASIBLE":
                    print(f"    [WARN] Q{q} s={r['sec_s']} j={r['dual_j']}: {r['status']} ({r['dt']}s)")
    else:
        for job in jobs:
            results.append(_solve_milp_subproblem(job))

    results.sort(key=lambda r: (r["sec_s"], r["dual_j"]))
    n_infeas = sum(1 for r in results if r["status"] == "PROVEN_INFEASIBLE")
    elapsed = time.perf_counter() - t0
    assert n_infeas == 36, f"Q{q} failed full live certification: {n_infeas}/36 PROVEN_INFEASIBLE!"

    if verbose:
        max_dt = max(r["dt"] for r in results)
        print(
            f"  [LIVE MILP OK] 4D-Quat{q} = [[{n_code:3d}, 6, {d_target}*]] | "
            f"wit={wit_meta['min_weight']} (rank=6/6) | "
            f"36/36 PROVEN_INFEASIBLE for wt <= {d_target - 1} | "
            f"d^2/n = {d_target**2 / n_code:.6f} | wall={elapsed:.2f}s (max sub={max_dt:.2f}s)"
        )
    return {
        "q": list(q),
        "n": int(n_code),
        "k": 6,
        "d_certified": int(d_target),
        "d2_over_n": float(d_target**2 / n_code),
        "hodge_self_dual": True,
        "upper_bound_witness_audit": wit_meta,
        "lower_bound_max_wt_excluded": int(d_target - 1),
        "subproblems_total": 36,
        "subproblems_infeasible": int(n_infeas),
        "wall_s": round(elapsed, 3),
        "max_subproblem_s": round(max(r["dt"] for r in results), 4),
        "subproblems": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Live HiGHS MILP distance re-certification for 4D Lipschitz codes.")
    parser.add_argument(
        "--codes",
        nargs="+",
        default=["54", "96"],
        help="Code blocklengths to re-prove live: any subset of 54 96 216 294, or 'all'.",
    )
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--time-limit", type=float, default=180.0)
    parser.add_argument(
        "--save-log",
        type=str,
        default=None,
        help="Optional path to write full JSON solver metadata and per-subproblem MILP certificate log.",
    )
    args = parser.parse_args()

    if "all" in args.codes:
        targets = [54, 96, 216, 294]
    else:
        targets = [int(c) for c in args.codes]

    print("=" * 102)
    print(f"LIPSCHITZ-4D-QEC — LIVE FROM-SCRATCH HiGHS MILP RE-CERTIFICATION (codes={targets}, workers={args.workers})")
    print(f"SciPy {scipy.__version__} (HiGHS, mip_rel_gap=0.0, time_limit={args.time_limit}s) | Reads ZERO stored JSON files.")
    print("=" * 102)
    t_all = time.perf_counter()
    cert_results = {}
    for n_code in targets:
        cert_results[str(n_code)] = certify_code_live(
            n_code, workers=args.workers, time_limit=args.time_limit, verbose=True
        )
    total_s = round(time.perf_counter() - t_all, 3)
    print(f"\nALL LIVE MILP CERTIFICATES PASSED in {total_s:.2f}s!")

    if args.save_log:
        log_payload = {
            "solver": {
                "backend": "scipy.optimize.milp (HiGHS)",
                "scipy_version": scipy.__version__,
                "numpy_version": np.__version__,
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "options": {
                    "mip_rel_gap": 0.0,
                    "time_limit_s": args.time_limit,
                    "highs_default_feasibility_tol": 1e-7,
                    "highs_default_integrality_tol": 1e-6,
                },
                "proof_coverage": {
                    "hodge_self_duality": "P_row H_Z P_J = H_X => d_X = d_Z",
                    "orientation_coverage": "6 sectors s in {0..5} via transitive G_q translation symmetry (x[<sN]=0, x[sN]=1)",
                    "dual_functional_independence": "6 linearly independent dual cohomology vectors spanning ker(H_X)/im(H_Z^T)",
                },
            },
            "total_wall_s": total_s,
            "certificates": cert_results,
        }
        out_p = Path(args.save_log)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
        print(f"Saved full MILP certificate log to {out_p}")


if __name__ == "__main__":
    main()
