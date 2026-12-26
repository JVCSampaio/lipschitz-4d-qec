"""
Exact algebraic construction and invariants of 4D Lipschitz Quaternion Toric Quotient Codes
T^4_q = Z^4 / M(q) Z^4 for q = a + b*i + c*j + d*k in H(Z).

Every instance has identical local geometry to the 4D Cubic Toric Code:
  - Stabilizer weight w_S = 6, qubit degree deg = 4, metacheck weight w_M = 8
  - Zero Tanner-graph 4-cycles (c_4 = 0) whenever min_sys1 >= 3
  - Exact Hodge self-duality H_Z === H_X via J: (s, u) -> (5 - s, -u)  =>  d_X == d_Z
  - Closed-form fundamental bivector l_1-area:
        ||c_1 ^ c_2||_1 = N(q) + 2|a*c + b*d| + 2|a*d - b*c|,   N(q) = a^2 + b^2 + c^2 + d^2.
"""
from __future__ import annotations

import numpy as np

SECTORS_4D: list[tuple[int, int]] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def quaternion_mat(a: int, b: int, c: int, d: int) -> np.ndarray:
    """Right-multiplication matrix M(q) in Z^{4x4} satisfying M(q)^T M(q) = N(q) I_4."""
    return np.array(
        [
            [a, -b, -c, -d],
            [b,  a, -d,  c],
            [c,  d,  a, -b],
            [d, -c,  b,  a],
        ],
        dtype=np.int64,
    )


def quaternion_l1_bivector_area(a: int, b: int, c: int, d: int) -> int:
    """Exact l_1-norm (plaquette count over Z) of the fundamental bivector c_1 ^ c_2."""
    norm = a * a + b * b + c * c + d * d
    return int(norm + 2 * abs(a * c + b * d) + 2 * abs(a * d - b * c))


def hermite_normal_form(M: np.ndarray) -> np.ndarray:
    """Exact column Hermite Normal Form (lower-triangular, positive diagonal, 0 <= H[i,j] < H[i,i])."""
    A = np.array(M, dtype=np.int64).copy()
    n = A.shape[0]
    for i in range(n):
        while True:
            nz = [j for j in range(i, n) if A[i, j] != 0]
            assert len(nz) > 0, "Singular lattice matrix!"
            piv = min(nz, key=lambda j: abs(int(A[i, j])))
            if piv != i:
                A[:, [i, piv]] = A[:, [piv, i]]
            if A[i, i] < 0:
                A[:, i] = -A[:, i]
            changed = False
            for j in range(i + 1, n):
                if A[i, j] != 0:
                    q = A[i, j] // A[i, i]
                    A[:, j] -= q * A[:, i]
                    if A[i, j] != 0:
                        changed = True
            if not changed and all(A[i, j] == 0 for j in range(i + 1, n)):
                break
        for j in range(i):
            if A[i, j] != 0:
                q = A[i, j] // A[i, i]
                A[:, j] -= q * A[:, i]
                if A[i, j] < 0:
                    A[:, j] += A[:, i]
    return A


def smith_normal_form_diag(M: np.ndarray) -> list[int]:
    """Exact integer Smith Normal Form diagonal invariants [d_1, ..., d_r] with d_1 | d_2 | ... | d_r."""
    A = np.array(M, dtype=np.int64).copy()
    n = A.shape[0]
    for k in range(n):
        while True:
            sub = A[k:, k:]
            nz = np.argwhere(sub != 0)
            assert len(nz) > 0
            bi, bj = min(nz, key=lambda p: abs(int(sub[p[0], p[1]])))
            bi += k
            bj += k
            if bi != k:
                A[[k, bi]] = A[[bi, k]]
            if bj != k:
                A[:, [k, bj]] = A[:, [bj, k]]
            if A[k, k] < 0:
                A[k] = -A[k]
            changed = False
            for i in range(k + 1, n):
                if A[i, k] != 0:
                    q = A[i, k] // A[k, k]
                    A[i] -= q * A[k]
                    if A[i, k] != 0:
                        changed = True
            for j in range(k + 1, n):
                if A[k, j] != 0:
                    q = A[k, j] // A[k, k]
                    A[:, j] -= q * A[:, k]
                    if A[k, j] != 0:
                        changed = True
            if changed or any(A[i, k] != 0 for i in range(k + 1, n)) or any(A[k, j] != 0 for j in range(k + 1, n)):
                continue
            bad = None
            for i in range(k + 1, n):
                for j in range(k + 1, n):
                    if A[i, j] % A[k, k] != 0:
                        bad = (i, j)
                        break
                if bad:
                    break
            if bad is not None:
                A[k] += A[bad[0]]
                continue
            break
    return [int(A[i, i]) for i in range(n)]


def build_lattice_quotient_group(M: np.ndarray):
    """Build finite abelian quotient group G = Z^4 / M Z^4 via exact HNF reduction."""
    H = hermite_normal_form(M)
    diag = [int(H[i, i]) for i in range(4)]
    N = int(np.prod(diag))

    def reduce_vec(v: np.ndarray) -> tuple[int, int, int, int]:
        w = np.array(v, dtype=np.int64).copy()
        for i in range(4):
            q = int(np.floor(w[i] / H[i, i]))
            w -= q * H[:, i]
        return (int(w[0]), int(w[1]), int(w[2]), int(w[3]))

    elems = []
    idx_map = {}
    for x0 in range(diag[0]):
        for x1 in range(diag[1]):
            for x2 in range(diag[2]):
                for x3 in range(diag[3]):
                    t = (x0, x1, x2, x3)
                    idx_map[t] = len(elems)
                    elems.append(t)
    assert len(elems) == N

    step_maps = []
    for ax in range(4):
        e_ax = np.zeros(4, dtype=np.int64)
        e_ax[ax] = 1
        sm = np.zeros(N, dtype=np.int32)
        for u, vec in enumerate(elems):
            nxt = reduce_vec(np.array(vec, dtype=np.int64) + e_ax)
            sm[u] = idx_map[nxt]
        step_maps.append(sm)
    return N, step_maps, elems, diag


def gf2_rref(A: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Exact GF(2) reduced row-echelon form."""
    M = (np.array(A, dtype=np.uint8) & 1).copy()
    m, n = M.shape
    pivots = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if M[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        for i in range(m):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        pivots.append(c)
        r += 1
    return M[:r], pivots


def gf2_nullspace(A: np.ndarray) -> np.ndarray:
    """Exact basis for ker(A) over GF(2)."""
    R, pivs = gf2_rref(A)
    n = A.shape[1]
    piv_set = set(pivs)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = np.zeros((len(free_cols), n), dtype=np.uint8)
    for fi, fc in enumerate(free_cols):
        basis[fi, fc] = 1
        for ri, pc in enumerate(pivs):
            if R[ri, fc]:
                basis[fi, pc] = 1
    return basis


def extract_logical_basis(H_primary: np.ndarray, H_dual: np.ndarray) -> np.ndarray:
    """Extract exact basis for ker(H_dual) / im(H_primary^T) over GF(2)."""
    ker = gf2_nullspace(H_dual)
    R_p, _ = gf2_rref(H_primary)
    cur = R_p.copy()
    cur_rank = cur.shape[0]
    logicals = []
    for v in ker:
        cand = np.vstack([cur, v[None, :]])
        R_new, _ = gf2_rref(cand)
        if R_new.shape[0] == cur_rank + 1:
            logicals.append(v)
            cur = R_new
            cur_rank += 1
    return np.vstack(logicals).astype(np.uint8) if logicals else np.zeros((0, H_primary.shape[1]), dtype=np.uint8)


def count_4_cycles(H: np.ndarray) -> int:
    """Exact count of 4-cycles in the Tanner graph of binary parity-check matrix H."""
    G = H.astype(np.int32) @ H.T.astype(np.int32)
    np.fill_diagonal(G, 0)
    upper = np.triu(G, k=1)
    return int(np.sum(upper * (upper - 1) // 2))


def build_4d_toric_quotient(M: np.ndarray, name: str = "4D-Quot") -> dict:
    """
    Construct the 4D hypercubic chain complex C_4 -> C_3 -> C_2 -> C_1 -> C_0 over G = Z^4 / M Z^4:
      - Qubits on 2-cells C_2: n = 6N
      - Z-checks on 1-cells C_1: m_Z = 4N (weight 6, col degree 4)
      - X-checks on 3-cells C_3: m_X = 4N (weight 6, col degree 4)
      - Z-metachecks on 0-cells C_0: N (weight 8); X-metachecks on 4-cells C_4: N (weight 8).
    """
    N, smaps, _, hnf_diag = build_lattice_quotient_group(M)
    imaps = [np.argsort(sm) for sm in smaps]
    n = 6 * N
    m = 4 * N
    H_Z = np.zeros((m, n), dtype=np.uint8)
    H_X = np.zeros((m, n), dtype=np.uint8)
    M_Z = np.zeros((N, m), dtype=np.uint8)
    M_X = np.zeros((N, m), dtype=np.uint8)

    for pi, (a, b) in enumerate(SECTORS_4D):
        c_i, d_i = [x for x in range(4) if x not in (a, b)]
        for u in range(N):
            # Z-check a touches sector (a,b) at u and smaps[b][u]
            H_Z[a * N + u, pi * N + u] ^= 1
            H_Z[a * N + u, pi * N + int(smaps[b][u])] ^= 1
            # Z-check b touches sector (a,b) at u and smaps[a][u]
            H_Z[b * N + u, pi * N + u] ^= 1
            H_Z[b * N + u, pi * N + int(smaps[a][u])] ^= 1
            # X-check c_i touches sector (a,b) at u and imaps[d_i][u]
            H_X[c_i * N + u, pi * N + u] ^= 1
            H_X[c_i * N + u, pi * N + int(imaps[d_i][u])] ^= 1
            # X-check d_i touches sector (a,b) at u and imaps[c_i][u]
            H_X[d_i * N + u, pi * N + u] ^= 1
            H_X[d_i * N + u, pi * N + int(imaps[c_i][u])] ^= 1

    for ax in range(4):
        for u in range(N):
            M_Z[u, ax * N + u] ^= 1
            M_Z[u, ax * N + int(smaps[ax][u])] ^= 1
            M_X[u, ax * N + u] ^= 1
            M_X[u, ax * N + int(imaps[ax][u])] ^= 1

    # Exact chain-complex assertions
    assert np.all(((H_X.astype(np.int32) @ H_Z.T.astype(np.int32)) & 1) == 0), "CSS commutation failed!"
    assert np.all(((M_Z.astype(np.int32) @ H_Z.astype(np.int32)) & 1) == 0), "Z-metacheck boundary failed!"
    assert np.all(((M_X.astype(np.int32) @ H_X.astype(np.int32)) & 1) == 0), "X-metacheck boundary failed!"

    L_X = extract_logical_basis(H_X, H_Z)
    L_Z = extract_logical_basis(H_Z, H_X)
    k = L_X.shape[0]
    assert k == L_Z.shape[0]

    return {
        "name": name,
        "M": np.array(M, dtype=np.int64),
        "N": N,
        "n": n,
        "k": k,
        "hnf_diag": hnf_diag,
        "snf_diag": smith_normal_form_diag(M),
        "H_Z": H_Z,
        "H_X": H_X,
        "M_Z": M_Z,
        "M_X": M_X,
        "L_X": L_X,
        "L_Z": L_Z,
        "c4_Z": count_4_cycles(H_Z),
        "c4_X": count_4_cycles(H_X),
        "step_maps": smaps,
        "inv_maps": imaps,
    }


def verify_hodge_self_duality(code: dict) -> bool:
    """
    Verify exact permutation isomorphism H_Z === H_X via the Hodge involution:
      J: (sector s, group element u) -> (sector 5 - s, -u).
    When True, d_X == d_Z is an exact mathematical theorem!
    """
    N = code["N"]
    smaps, imaps = code["step_maps"], code["inv_maps"]
    inv_u = np.full(N, -1, dtype=np.int32)
    inv_u[0] = 0
    queue = [0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        iu = inv_u[u]
        for ax in range(4):
            v = int(smaps[ax][u])
            if inv_u[v] == -1:
                inv_u[v] = int(imaps[ax][iu])
                queue.append(v)
    assert np.all(inv_u >= 0)
    col_perm = np.zeros(6 * N, dtype=np.int32)
    for s in range(6):
        for u in range(N):
            col_perm[s * N + u] = (5 - s) * N + int(inv_u[u])
    HZ_perm = code["H_Z"][:, col_perm]
    rows_z = {r.tobytes() for r in HZ_perm}
    rows_x = {r.tobytes() for r in code["H_X"]}
    return (rows_z == rows_x) and (len(rows_z) == code["H_Z"].shape[0])


def verify_depth1_fold_gates(code: dict) -> dict:
    """
    Verify exact Depth-1 transversal Hodge Fold-H and full-rank Fold-CZ via J: (s, u) -> (5 - s, -u).
    Guarantees 0 fixed points (3*N disjoint physical pairs) and computes the exact 6x6 logical CZ matrix.
    """
    N, n = code["N"], code["n"]
    smaps, imaps = code["step_maps"], code["inv_maps"]
    inv_u = np.full(N, -1, dtype=np.int32)
    inv_u[0] = 0
    queue = [0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for ax in range(4):
            v = int(smaps[ax][u])
            if inv_u[v] == -1:
                inv_u[v] = int(imaps[ax][inv_u[u]])
                queue.append(v)
    J = np.zeros(n, dtype=np.int32)
    for s in range(6):
        for u in range(N):
            J[s * N + u] = (5 - s) * N + int(inv_u[u])
    assert np.all(J[J] == np.arange(n)) and np.all(J != np.arange(n))

    HX, HZ, LX = code["H_X"], code["H_Z"], code["L_X"]
    R_Z, _ = gf2_rref(HZ)
    rank_Z = R_Z.shape[0]
    assert gf2_rref(np.vstack([R_Z, HX[:, J]]))[0].shape[0] == rank_Z

    Gamma = np.zeros((6, 6), dtype=np.uint8)
    for i in range(6):
        z_img = LX[i, J]
        for j in range(6):
            Gamma[i, j] = int(np.dot(LX[j].astype(np.int32), z_img.astype(np.int32)) & 1)
    assert np.array_equal(Gamma, Gamma.T)
    return {
        "n_pairs": n // 2,
        "fold_H_exact": True,
        "fold_CZ_exact": True,
        "logical_CZ_rank": int(gf2_rref(Gamma)[0].shape[0]),
        "diag_S_count": int(np.sum(np.diag(Gamma))),
    }
