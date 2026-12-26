"""
Exact Bitmask Subset-DP Minimax Energy Barrier Solver over ALL w! Permutations.

Given any minimum-weight logical operator support S of size w <= 16 in a CSS code (H_Z),
computes the 100% EXACT minimax energy barrier:
    Delta E_exact = min_{pi in Sym(S)} max_{0 <= t <= w} |H_Z * e_{pi(1..t)} (mod 2)|
and reconstructs an explicit optimal transition energy profile E(0..w).
"""
from __future__ import annotations

import numpy as np


def exact_subset_dp_barrier(H_Z: np.ndarray, logical_vec: np.ndarray) -> tuple[int, list[int]]:
    """
    Exact O(w * 2^w) dynamic programming over all subsets of supp(logical_vec).
    Returns (exact_minimax_barrier_in_violated_checks, optimal_profile_E_0_to_w).
    """
    supp = [int(q) for q in np.flatnonzero(logical_vec)]
    w = len(supp)
    assert 0 < w <= 17, f"Exact subset DP supports 1 <= w <= 17 (got w={w})"

    col_supp = [np.flatnonzero(H_Z[:, q]) for q in supp]
    touched = sorted({int(c) for cs in col_supp for c in cs})
    c_to_bit = {c: i for i, c in enumerate(touched)}
    q_masks = [sum(1 << c_to_bit[int(c)] for c in cs) for cs in col_supp]

    N_st = 1 << w
    if len(touched) <= 63:
        syn_mask = np.zeros(N_st, dtype=np.uint64)
        for mask in range(1, N_st):
            lsb = mask & -mask
            b = lsb.bit_length() - 1
            syn_mask[mask] = syn_mask[mask ^ lsb] ^ np.uint64(q_masks[b])
        energies = np.array([int(x).bit_count() for x in syn_mask], dtype=np.int16)
    else:
        sm = [0] * N_st
        energies = np.zeros(N_st, dtype=np.int16)
        for mask in range(1, N_st):
            lsb = mask & -mask
            b = lsb.bit_length() - 1
            v_m = sm[mask ^ lsb] ^ q_masks[b]
            sm[mask] = v_m
            energies[mask] = v_m.bit_count()

    dp = np.full(N_st, 9999, dtype=np.int16)
    parent = np.full(N_st, -1, dtype=np.int32)
    dp[0] = 0
    for mask in range(1, N_st):
        e_m = energies[mask]
        best_prev = 9999
        best_b = -1
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            prev = mask ^ lsb
            val = dp[prev]
            if val < best_prev:
                best_prev = val
                best_b = lsb.bit_length() - 1
            tmp ^= lsb
        dp[mask] = max(best_prev, e_m)
        parent[mask] = best_b

    exact_peak = int(dp[N_st - 1])
    path_bits = []
    cur = N_st - 1
    while cur > 0:
        b = int(parent[cur])
        path_bits.append(b)
        cur ^= (1 << b)
    path_bits.reverse()

    profile = [0]
    cur = 0
    for b in path_bits:
        cur |= (1 << b)
        profile.append(int(energies[cur]))
    return exact_peak, profile
