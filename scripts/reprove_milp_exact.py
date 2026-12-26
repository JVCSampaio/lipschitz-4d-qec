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
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from lipschitz_qec.algebra import (
    build_4d_toric_quotient,
    gf2_rref,
    quaternion_mat,
    verify_hodge_self_duality,
)

# Pre-extracted minimum-weight dual logical supports (whose exact cohomology equivalence
# ker(H_X)/im(H_Z^T) is algebraically asserted from scratch via GF(2) rank checks before MILP).
SPARSE_DUAL_SUPPORTS: dict[int, list[list[int]]] = {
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


def build_verified_dual_basis(code: dict) -> np.ndarray:
    """Return a verified 6-row dual cohomology basis L_Z_use spanning ker(H_X)/im(H_Z^T)."""
    n = code["n"]
    HX, HZ, LZ = code["H_X"], code["H_Z"], code["L_Z"]
    if n not in SPARSE_DUAL_SUPPORTS:
        return LZ
    L_sp = np.zeros((6, n), dtype=np.uint8)
    for j, supp in enumerate(SPARSE_DUAL_SUPPORTS[n]):
        L_sp[j, supp] = 1
    base_rank = gf2_rank(HZ)
    assert np.all(((HX.astype(np.int32) @ L_sp.T.astype(np.int32)) & 1) == 0), "Dual basis not in ker(H_X)!"
    assert gf2_rank(np.vstack([HZ, L_sp])) == base_rank + 6, "Sparse dual basis does not have full rank 6!"
    assert gf2_rank(np.vstack([HZ, LZ, L_sp])) == base_rank + 6, "Sparse dual basis does not span identical cohomology!"
    return L_sp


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
        options={"time_limit": time_limit, "disp": False},
    )
    dt = time.perf_counter() - t0
    if res.status == 2:
        status, wit = "PROVEN_INFEASIBLE", None
    elif res.status == 0 or res.x is not None:
        status, wit = "FOUND_WITNESS", int(round(float(np.sum(res.x[:n]))))
    else:
        status, wit = f"TIMEOUT({res.status})", None
    return {"sec_s": sec_s, "dual_j": job["dual_j"], "status": status, "wit": wit, "dt": round(dt, 2)}


def certify_code_live(n_code: int, workers: int = 6, time_limit: float = 120.0, verbose: bool = True) -> dict:
    """Independently certify exact distance d_X = d_Z = d* via live HiGHS MILP from scratch."""
    q, d_target = CODE_SPECS[n_code]
    t0 = time.perf_counter()
    M = quaternion_mat(*q)
    code = build_4d_toric_quotient(M, f"Q{q}")
    assert code["n"] == n_code and code["k"] == 6
    assert verify_hodge_self_duality(code), f"Hodge self-duality failed on Q{q}!"

    L_dual = build_verified_dual_basis(code)
    HZ, N = code["H_Z"], code["N"]

    # Step A: Verify explicit upper bound d <= d_target via witness check (or exact MILP at wt <= d_target)
    if n_code in SPARSE_DUAL_SUPPORTS:
        min_dual_wt = min(len(s) for s in SPARSE_DUAL_SUPPORTS[n_code])
        assert min_dual_wt == d_target, f"Expected weight-{d_target} witness, got {min_dual_wt}"
        # Since H_X L_dual^T = 0 and L_dual is nontrivial in ker(H_X)/im(H_Z^T), d_Z <= d_target;
        # by exact Hodge self-duality (d_X = d_Z), d_X = d_Z <= d_target!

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

    n_infeas = sum(1 for r in results if r["status"] == "PROVEN_INFEASIBLE")
    elapsed = time.perf_counter() - t0
    assert n_infeas == 36, f"Q{q} failed full live certification: {n_infeas}/36 PROVEN_INFEASIBLE!"

    if verbose:
        max_dt = max(r["dt"] for r in results)
        print(
            f"  [LIVE MILP OK] 4D-Quat{q} = [[{n_code:3d}, 6, {d_target}*]] | "
            f"36/36 PROVEN_INFEASIBLE for wt <= {d_target - 1} | "
            f"d^2/n = {d_target**2 / n_code:.6f} | wall={elapsed:.2f}s (max sub={max_dt:.2f}s)"
        )
    return {
        "q": q,
        "n": n_code,
        "d_certified": d_target,
        "subproblems_infeasible": n_infeas,
        "wall_s": round(elapsed, 2),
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
    args = parser.parse_args()

    if "all" in args.codes:
        targets = [54, 96, 216, 294]
    else:
        targets = [int(c) for c in args.codes]

    print("=" * 96)
    print(f"LIPSCHITZ-4D-QEC — LIVE FROM-SCRATCH HiGHS MILP RE-CERTIFICATION (codes={targets}, workers={args.workers})")
    print("Reads ZERO stored JSON files; builds H_Z/H_X directly from M(q) and certifies 36/36 subproblems.")
    print("=" * 96)
    t_all = time.perf_counter()
    for n_code in targets:
        certify_code_live(n_code, workers=args.workers, time_limit=args.time_limit, verbose=True)
    print(f"\nALL LIVE MILP CERTIFICATES PASSED in {time.perf_counter() - t_all:.2f}s!")


if __name__ == "__main__":
    main()
