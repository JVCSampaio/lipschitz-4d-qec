"""
Pytest CI verification suite for lipschitz-4d-qec.
"""
import math
import os
import json
import numpy as np
import pytest

from lipschitz_qec.algebra import (
    quaternion_mat,
    quaternion_l1_bivector_area,
    build_4d_toric_quotient,
    verify_hodge_self_duality,
    verify_depth1_fold_gates,
)
from lipschitz_qec.barriers import exact_subset_dp_barrier
from lipschitz_qec.circuits import build_depth8_memory_circuit, build_flagged_mcmr_baby_koszul
from lipschitz_qec.aod_compiler import (
    build_orthogonal_sheared_lattice,
    verify_zero_ghost_spots,
    count_subset_ghost_collisions,
    solve_exact_aod_waves,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize(
    "q,n_exp,snf_exp",
    [
        ((1, 1, 1, 0), 54,  [1, 1, 3, 3]),
        ((1, 1, 1, 1), 96,  [1, 2, 2, 4]),
        ((2, 1, 1, 0), 216, [1, 1, 6, 6]),
        ((2, 1, 1, 1), 294, [1, 1, 7, 7]),
        ((2, 2, 1, 0), 486, [1, 1, 9, 9]),
        ((2, 2, 1, 1), 600, [1, 1, 10, 10]),
    ],
)
def test_quaternion_family_invariants(q, n_exp, snf_exp):
    M = quaternion_mat(*q)
    N_q = sum(x * x for x in q)
    assert np.array_equal(M.T @ M, N_q * np.eye(4, dtype=np.int64))
    c = build_4d_toric_quotient(M, f"Q{q}")
    assert c["n"] == n_exp
    assert c["k"] == 6
    assert c["snf_diag"] == snf_exp
    assert c["c4_Z"] == 0 and c["c4_X"] == 0
    assert np.all(c["H_Z"].sum(axis=1) == 6)
    assert np.all(c["H_Z"].sum(axis=0) == 4)
    assert verify_hodge_self_duality(c)


def test_l1_bivector_area_formula():
    # Fundamental bivector c_0 ^ c_2 l1-area (note Q(1,1,1,0) has bivector area 7 > d_F2 = 6*,
    # motivating exact F_2 MILP certification for Q(2,1,1,1)!)
    assert quaternion_l1_bivector_area(1, 1, 1, 0) == 7
    assert quaternion_l1_bivector_area(1, 1, 1, 1) == 8
    assert quaternion_l1_bivector_area(2, 1, 1, 0) == 12
    assert quaternion_l1_bivector_area(2, 1, 1, 1) == 15
    assert quaternion_l1_bivector_area(2, 2, 1, 0) == 17
    assert quaternion_l1_bivector_area(2, 2, 1, 1) == 18
    assert 15 * 15 / 294.0 > 2.0 / 3.0


def test_exact_subset_dp_cubic_l3_corner_penalty():
    cub3 = build_4d_toric_quotient(3 * np.eye(4, dtype=np.int64), "4D-Cubic-L3")
    vec = np.zeros(cub3["n"], dtype=np.uint8)
    s0, s1 = cub3["step_maps"][0], cub3["step_maps"][1]
    u = 0
    for _ in range(3):
        v = u
        for _ in range(3):
            vec[v] = 1
            v = int(s1[v])
        u = int(s0[u])
    bar, prof = exact_subset_dp_barrier(cub3["H_Z"], vec)
    assert bar == 8
    assert prof[0] == 0 and prof[-1] == 0 and max(prof) == 8


def test_depth8_zero_idle_determinism():
    for q in [(1, 1, 1, 0), (1, 1, 1, 1), (2, 1, 1, 1)]:
        c = build_4d_toric_quotient(quaternion_mat(*q))
        for basis in ("Z", "X"):
            circ, _ = build_depth8_memory_circuit(c, basis, rounds=3, p=0.0)
            d, o = circ.compile_detector_sampler(seed=1).sample(8, separate_observables=True)
            assert not np.any(d) and not np.any(o)


def test_flagged_baby_koszul_72q_and_90q_determinism_and_qasm():
    c54 = build_4d_toric_quotient(quaternion_mat(1, 1, 1, 0))
    for n_pairs in (9, 18):
        for basis in ("Z", "X"):
            circ, qasm = build_flagged_mcmr_baby_koszul(
                c54, n_pairs=n_pairs, basis=basis, rounds=2,
                p_2q=0.0, p_1q=0.0, p_mr=0.0, p_idle_mcmr=0.0, emit_qasm=(basis == "Z"),
            )
            d, o = circ.compile_detector_sampler(seed=1).sample(8, separate_observables=True)
            assert not np.any(d) and not np.any(o)
            if basis == "Z":
                assert qasm is not None and qasm.startswith("OPENQASM 3.0;")


def test_sheared_aod_zero_ghost_spots_and_exact_waves():
    coords, u7, v7 = build_orthogonal_sheared_lattice(7, delta_um=1.0)
    _, _, rg, dat = verify_zero_ghost_spots(coords)
    assert math.isclose(rg, math.sqrt(2.0), rel_tol=1e-9)
    assert math.isclose(dat, math.sqrt(50.0), rel_tol=1e-9)
    hits, _ = count_subset_ghost_collisions(coords, [0, 5, 13, 27, 41], r_crit_um=1.0)
    assert hits == 0
    for du, dv, exp_k in [(1, 0, 2), (0, 1, 2), (3, 2, 4), (2, 4, 4)]:
        dst = ((u7 + du) % 7) * 7 + ((v7 + dv) % 7)
        waves, om, ex = solve_exact_aod_waves(coords, coords[dst])
        assert len(waves) == exp_k and om == exp_k and ex


def test_milp_certificate_integrity():
    with open(os.path.join(ROOT, "data", "lab15a_milp_barrier.json")) as f:
        d15a = json.load(f)
    with open(os.path.join(ROOT, "data", "lab15a3_294_exact_proof.json")) as f:
        d15a3 = json.load(f)
    assert sum(1 for r in d15a["res_294"] if r["sec_s"] >= 1 and r["status"] == "PROVEN_INFEASIBLE") == 30
    assert d15a3["proved_duals"] == [0, 1, 2, 3, 4, 5]
    assert len(d15a3["witnesses"]) == 0


def test_sparse_dual_witnesses_all_four_codes():
    """Verify explicit upper-bound witnesses (weights 6, 8, 12, 15), zero syndrome, non-triviality, and rank-6 cohomology."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from reprove_milp_exact import CODE_SPECS, build_verified_dual_basis

    for n_code, (q, d_target) in CODE_SPECS.items():
        code = build_4d_toric_quotient(quaternion_mat(*q), f"Q{q}")
        assert verify_hodge_self_duality(code)
        L_sp, meta = build_verified_dual_basis(code)
        assert L_sp.shape == (6, n_code)
        assert meta["min_weight"] == d_target
        assert meta["syndrome_zero_all"] and meta["nontrivial_all"]
        assert meta["dual_rank_over_stabilizers"] == 6 and meta["identical_cohomology"]


def test_depth1_transversal_fold_gates():
    for q in [(1, 1, 1, 0), (1, 1, 1, 1), (2, 1, 1, 0), (2, 1, 1, 1)]:
        c = build_4d_toric_quotient(quaternion_mat(*q))
        fg = verify_depth1_fold_gates(c)
        assert fg["fold_H_exact"] and fg["fold_CZ_exact"]
        assert fg["logical_CZ_rank"] == 6 and fg["diag_S_count"] == 0


def test_arrhenius_and_helios_idling_data():
    with open(os.path.join(ROOT, "data", "lab17a_arrhenius_kmc.json")) as f:
        arr = json.load(f)
    for nm, r in arr.items():
        assert r["r_squared"] > 0.995
        assert all(pt["censored"] == 0 for pt in r["points"])
    assert arr["Q(2,1,1,1) [[294,6,15*]]"]["arrhenius_slope"] > arr["4D-Cubic-L3 [[486,6,9*]]"]["arrhenius_slope"] + 3.0
    with open(os.path.join(ROOT, "data", "lab17c_helios_idling_and_foldgates.json")) as f:
        hc = json.load(f)
    assert hc["helios_idling_sweep"]["pid_0.00010"]["Flagged-90q"]["gain_vs_p2q"] > 15.0
    assert hc["helios_idling_sweep"]["pid_0.00010"]["Parallel-126q"]["gain_vs_p2q"] > 70.0


def test_active_threshold_crossings_data():
    with open(os.path.join(ROOT, "data", "lab17b_highstat_thresholds.json")) as f:
        th = json.load(f)
    for sec, p_lo, p_hi in [("pauli_sd6", 0.0045, 0.0095), ("erasure_90", 0.016, 0.028), ("erasure_98", 0.024, 0.048)]:
        lo_vals = [next(r["p_blk"] for r in th[sec][nm] if abs(r["p"] - p_lo) < 1e-6)
                   for nm in ["Q(1,1,1,0) [[54,6,6*]]", "MS Q(1,1,1,1) [[96,6,8*]]", "Q(2,1,1,0) [[216,6,12*]]", "Q(2,1,1,1) [[294,6,15*]]"]]
        hi_vals = [next(r["p_blk"] for r in th[sec][nm] if abs(r["p"] - p_hi) < 1e-6)
                   for nm in ["Q(1,1,1,0) [[54,6,6*]]", "MS Q(1,1,1,1) [[96,6,8*]]", "Q(2,1,1,0) [[216,6,12*]]", "Q(2,1,1,1) [[294,6,15*]]"]]
        assert lo_vals[0] > lo_vals[1] > lo_vals[2] >= lo_vals[3]
        assert hi_vals[3] > hi_vals[0]
