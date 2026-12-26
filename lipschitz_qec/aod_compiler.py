"""
Exact Ghost-Spot-Free Sheared 2D Lattices & Exact Combinatorial Non-Crossing AOD Compiler
for Neutral-Atom Processors (4D-Quat(2,1,1,1) Z_7 x Z_7 and general L x L sectors).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix


def build_orthogonal_sheared_lattice(L: int, delta_um: float = 1.0):
    """
    Exact orthogonal sheared lattice (rotation angle arctan(1/L)):
        x(u, v) = (L*u - v) * delta
        y(u, v) = (u + L*v) * delta
    Guarantees min |x_a - x_c| = delta, min |y_b - y_c| = delta => r_ghost = sqrt(2)*delta,
    with isotropic square spacing d_atom = sqrt(L^2 + 1) * delta.
    """
    u, v = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    uf, vf = u.ravel(), v.ravel()
    x = (L * uf - vf).astype(np.float64) * delta_um
    y = (uf + L * vf).astype(np.float64) * delta_um
    return np.column_stack([x, y]), uf, vf


def build_regular_square_lattice(L: int, d_atom_um: float):
    u, v = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    uf, vf = u.ravel(), v.ravel()
    return np.column_stack([uf * d_atom_um, vf * d_atom_um]), uf, vf


def verify_zero_ghost_spots(coords: np.ndarray) -> tuple[float, float, float, float]:
    """Return (min_dx, min_dy, r_ghost_um, d_atom_um) across all pairs of atoms."""
    xs = np.sort(coords[:, 0])
    ys = np.sort(coords[:, 1])
    min_dx = float(np.min(np.diff(xs)))
    min_dy = float(np.min(np.diff(ys)))
    r_ghost = math.hypot(min_dx, min_dy)
    diff = coords[:, None, :] - coords[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    d_atom = float(np.min(dmat))
    return min_dx, min_dy, r_ghost, d_atom


def count_subset_ghost_collisions(coords: np.ndarray, subset: list[int], r_crit_um: float = 1.0) -> tuple[int, float]:
    """Exact count of spectator atoms within r_crit_um of any AOD ghost spot (x_a, y_b), a,b in subset."""
    sub_set = set(subset)
    xs = np.unique(np.round(coords[subset, 0], 9))
    ys = np.unique(np.round(coords[subset, 1], 9))
    hits = 0
    min_d = float("inf")
    for c in range(len(coords)):
        if c in sub_set:
            continue
        dx = float(np.min(np.abs(xs - coords[c, 0])))
        dy = float(np.min(np.abs(ys - coords[c, 1])))
        d = math.hypot(dx, dy)
        if d < min_d:
            min_d = d
        if d < r_crit_um:
            hits += 1
    return hits, min_d


def build_aod_crossing_graph(src: np.ndarray, dst: np.ndarray, eps: float = 1e-9) -> list[set[int]]:
    """Exact 2D AOD tone-crossing incompatibility graph (allows shared-row/col rigid moves)."""
    n = len(src)
    adj = [set() for _ in range(n)]
    for i in range(n):
        sxi, syi = float(src[i, 0]), float(src[i, 1])
        dxi, dyi = float(dst[i, 0]), float(dst[i, 1])
        for j in range(i + 1, n):
            sxj, syj = float(src[j, 0]), float(src[j, 1])
            dxj, dyj = float(dst[j, 0]), float(dst[j, 1])
            dsx, ddx = sxi - sxj, dxi - dxj
            bad_x = (abs(ddx) > eps) if abs(dsx) <= eps else (True if abs(ddx) <= eps else (dsx * ddx < 0.0))
            dsy, ddy = syi - syj, dyi - dyj
            bad_y = (abs(ddy) > eps) if abs(dsy) <= eps else (True if abs(ddy) <= eps else (dsy * ddy < 0.0))
            if bad_x or bad_y:
                adj[i].add(j)
                adj[j].add(i)
    return adj


def _dsatur_coloring(adj: list[set[int]]) -> list[list[int]]:
    n = len(adj)
    colors = [-1] * n
    sat = [set() for _ in range(n)]
    deg = [len(adj[i]) for i in range(n)]
    for _ in range(n):
        u = max((i for i in range(n) if colors[i] == -1), key=lambda i: (len(sat[i]), deg[i]))
        c = 0
        while c in sat[u]:
            c += 1
        colors[u] = c
        for v in adj[u]:
            if colors[v] == -1:
                sat[v].add(c)
    k = max(colors) + 1 if n > 0 else 0
    waves: list[list[int]] = [[] for _ in range(k)]
    for i, c in enumerate(colors):
        waves[c].append(i)
    return waves


def _exact_max_clique_size(adj: list[set[int]]) -> int:
    best = [0]

    def bk(R, P, X):
        if not P and not X:
            if len(R) > best[0]:
                best[0] = len(R)
            return
        if len(R) + len(P) <= best[0]:
            return
        u = max(P | X, key=lambda v: len(P & adj[v]))
        for v in list(P - adj[u]):
            bk(R | {v}, P & adj[v], X & adj[v])
            P.remove(v)
            X.add(v)

    bk(set(), set(range(len(adj))), set())
    return best[0]


def _exact_chromatic_milp(adj: list[set[int]], k_ub: int, k_lb: int, time_limit: float = 10.0):
    n = len(adj)
    edges = [(i, j) for i in range(n) for j in adj[i] if i < j]
    best_waves = None
    best_k = k_ub
    for k in range(k_ub - 1, k_lb - 1, -1):
        n_vars = n * k
        rows, cols, vals, lb_c, ub_c = [], [], [], [], []
        r = 0
        for i in range(n):
            for c in range(k):
                rows.append(r); cols.append(i * k + c); vals.append(1.0)
            lb_c.append(1.0); ub_c.append(1.0); r += 1
        for (i, j) in edges:
            for c in range(k):
                rows.append(r); cols.append(i * k + c); vals.append(1.0)
                rows.append(r); cols.append(j * k + c); vals.append(1.0)
                lb_c.append(0.0); ub_c.append(1.0); r += 1
        A = csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
        res = milp(
            c=np.zeros(n_vars),
            integrality=np.ones(n_vars, dtype=np.int32),
            bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
            constraints=LinearConstraint(A, np.array(lb_c), np.array(ub_c)),
            options={"time_limit": time_limit, "disp": False},
        )
        if res.status == 0 and res.x is not None:
            best_k = k
            waves = [[] for _ in range(k)]
            for i in range(n):
                waves[int(np.argmax(res.x[i * k:(i + 1) * k]))].append(i)
            best_waves = waves
        elif res.status == 2:
            return best_k, best_waves, True
        else:
            return best_k, best_waves, False
    return best_k, best_waves, True


def solve_exact_aod_waves(src: np.ndarray, dst: np.ndarray) -> tuple[list[list[int]], int, bool]:
    """Compute exact minimum non-crossing AOD wave decomposition with clique/MILP certificate."""
    adj = build_aod_crossing_graph(src, dst)
    waves = _dsatur_coloring(adj)
    omega = _exact_max_clique_size(adj)
    exact = (len(waves) == omega)
    if not exact:
        _, w_opt, exact = _exact_chromatic_milp(adj, len(waves), omega)
        if w_opt is not None:
            waves = w_opt
    for w in waves:
        for a in range(len(w)):
            for b in range(a + 1, len(w)):
                assert w[b] not in adj[w[a]], "AOD crossing violation!"
    return waves, omega, exact


def shuttling_time_us(
    dist_um: float,
    a_max_m_s2: float = 2750.0,
    v_max_m_s: float = 0.55,
    t_ramp_us: float = 15.0,
) -> float:
    """Minimum-time trapezoidal neutral-atom transport time (Bluvstein et al., Nature 2024)."""
    if dist_um <= 1e-9:
        return 0.0
    d_m = dist_um * 1e-6
    d_crit = (v_max_m_s ** 2) / a_max_m_s2
    if d_m <= d_crit:
        t_move = 2.0 * math.sqrt(d_m / a_max_m_s2)
    else:
        t_move = 2.0 * (v_max_m_s / a_max_m_s2) + (d_m - d_crit) / v_max_m_s
    return t_move * 1e6 + 2.0 * t_ramp_us
