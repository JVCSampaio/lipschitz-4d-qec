"""
Exact Stim 1.16 Circuit Builders & OpenQASM 3.0 Exporters for 4D Lipschitz Quaternion Codes:
  1. Universal Zero-Idle Interleaved Anti-Hook Depth-8 Schedule (DEPTH8_T8) for any 4D binomial quotient
  2. 1-Flagged Anti-Hook MCMR "Baby Koszul" ([[54, 6, 6*]] in 72q & 90q, d_circ = 6/6 bilateral,
     fits Quantinuum Helios 98q / IonQ 100q!) with exact OpenQASM 3.0 export.
"""
from __future__ import annotations

import numpy as np
import stim

from .algebra import SECTORS_4D

# Verified universal Depth-8 zero-idle interleaved anti-hook schedule (6 sectors x 8 slots -> ticks 0..7)
DEPTH8_T8 = np.array(
    [
        [3, 5, 0, 7, 1, 6, 2, 4],
        [7, 2, 0, 6, 4, 5, 3, 1],
        [6, 1, 3, 5, 0, 7, 2, 4],
        [6, 2, 5, 1, 4, 3, 7, 0],
        [3, 4, 6, 2, 1, 7, 5, 0],
        [3, 4, 7, 0, 2, 5, 6, 1],
    ],
    dtype=np.int32,
)


def _sector_specs() -> list[list[tuple[str, int, int, int]]]:
    specs_all = []
    for (a, b) in SECTORS_4D:
        c_i, d_i = [x for x in range(4) if x not in (a, b)]
        specs_all.append(
            [
                ("Z", a, b, 0), ("Z", a, b, 1),
                ("Z", b, a, 0), ("Z", b, a, 1),
                ("X", c_i, d_i, 0), ("X", c_i, d_i, 1),
                ("X", d_i, c_i, 0), ("X", d_i, c_i, 1),
            ]
        )
    return specs_all


def noise_params_for_model(model: str, p: float) -> dict[str, float]:
    """Standard SD6 and SI1000-1x (Gidney) circuit-level noise parameterizations."""
    if p <= 0.0:
        return {k: 0.0 for k in ("p_2q", "p_idle", "p_rst", "p_meas", "p_idle_rst", "p_idle_meas")}
    if model == "SD6":
        return {"p_2q": p, "p_idle": p, "p_rst": p, "p_meas": p, "p_idle_rst": 0.0, "p_idle_meas": 0.0}
    if model == "SI1000-1x":
        return {
            "p_2q": p,
            "p_idle": 0.1 * p,
            "p_rst": min(2.0 * p, 0.49),
            "p_meas": min(5.0 * p, 0.49),
            "p_idle_rst": min(2.0 * p, 0.49),
            "p_idle_meas": min(2.0 * p, 0.49),
        }
    raise ValueError(f"Unknown noise model: {model}")


def build_depth8_memory_circuit(
    code: dict,
    basis: str,
    rounds: int,
    p: float,
    noise_model: str = "SD6",
    custom_noise: dict[str, float] | None = None,
) -> tuple[stim.Circuit, list[list[int]]]:
    """
    Build exact universal Depth-8 zero-idle Stim 1.16 memory circuit for ANY 4D binomial toric quotient.
    Asserts 0 idle data qubits during every CX tick!
    """
    assert basis in ("Z", "X")
    N = code["N"]
    smaps, imaps = code["step_maps"], code["inv_maps"]
    specs_all = _sector_specs()
    n_d, n_a = 6 * N, 4 * N
    z_off, x_off = n_d, n_d + n_a
    all_d = list(range(n_d))
    z_ancs = list(range(z_off, z_off + n_a))
    x_ancs = list(range(x_off, x_off + n_a))
    all_a = z_ancs + x_ancs

    layers: list[list[int]] = [[] for _ in range(8)]
    for pi in range(6):
        for sl, (kind, chk, partner, t_idx) in enumerate(specs_all[pi]):
            tk = int(DEPTH8_T8[pi, sl])
            for u in range(N):
                anc = chk * N + u
                if kind == "Z":
                    dq = pi * N + (u if t_idx == 0 else int(smaps[partner][u]))
                    layers[tk].extend([dq, z_off + anc])
                else:
                    dq = pi * N + (u if t_idx == 0 else int(imaps[partner][u]))
                    layers[tk].extend([x_off + anc, dq])

    for ly in layers:
        assert len(ly) == len(set(ly)) == 2 * n_d, "Zero-idle data constraint violated!"

    np_cfg = custom_noise if custom_noise is not None else noise_params_for_model(noise_model, p)
    p_2q, p_idle = np_cfg["p_2q"], np_cfg["p_idle"]
    p_rst, p_meas = np_cfg["p_rst"], np_cfg["p_meas"]
    p_idle_rst, p_idle_meas = np_cfg["p_idle_rst"], np_cfg["p_idle_meas"]

    c = stim.Circuit()
    c.append("R" if basis == "Z" else "RX", all_d)
    if p_rst > 0:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_d, p_rst)
    c.append("TICK")

    rc = dc = 0
    z_recs, x_recs, round_dets = [], [], []
    for r in range(rounds):
        c.append("R", z_ancs)
        c.append("RX", x_ancs)
        if p_rst > 0:
            c.append("X_ERROR", z_ancs, p_rst)
            c.append("Z_ERROR", x_ancs, p_rst)
        if p_idle_rst > 0:
            c.append("DEPOLARIZE1", all_d, p_idle_rst)
        c.append("TICK")

        for cx in layers:
            c.append("CX", cx)
            if p_2q > 0:
                c.append("DEPOLARIZE2", cx, p_2q)
            if p_idle > 0:
                busy = set(cx)
                id_a = [a for a in all_a if a not in busy]
                if id_a:
                    c.append("DEPOLARIZE1", id_a, p_idle)
            c.append("TICK")

        if p_meas > 0:
            c.append("X_ERROR", z_ancs, p_meas)
            c.append("Z_ERROR", x_ancs, p_meas)
        if p_idle_meas > 0:
            c.append("DEPOLARIZE1", all_d, p_idle_meas)
        c.append("M", z_ancs)
        zr = list(range(rc, rc + n_a)); rc += n_a; z_recs.append(zr)
        c.append("MX", x_ancs)
        xr = list(range(rc, rc + n_a)); rc += n_a; x_recs.append(xr)
        c.append("TICK")

        meas = zr if basis == "Z" else xr
        rd = []
        if r == 0:
            for j in range(n_a):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc)], (j, r))
                rd.append(dc); dc += 1
        else:
            prev = z_recs[-2] if basis == "Z" else x_recs[-2]
            for j in range(n_a):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc), stim.target_rec(prev[j] - rc)], (j, r))
                rd.append(dc); dc += 1
        round_dets.append(rd)

    if p_meas > 0:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_d, p_meas)
    c.append("M" if basis == "Z" else "MX", all_d)
    dm = list(range(rc, rc + n_d)); rc += n_d
    H_chk = code["H_Z"] if basis == "Z" else code["H_X"]
    L_obs = code["L_Z"] if basis == "Z" else code["L_X"]
    last_m = z_recs[-1] if basis == "Z" else x_recs[-1]
    rd_f = []
    for j in range(n_a):
        recs = [stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(H_chk[j])] + [stim.target_rec(last_m[j] - rc)]
        c.append("DETECTOR", recs, (j, rounds))
        rd_f.append(dc); dc += 1
    round_dets.append(rd_f)
    for l_i in range(L_obs.shape[0]):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(L_obs[l_i])], l_i)
    return c, round_dets


def edge_color_bipartite(H_sub: np.ndarray) -> list[list[tuple[int, int]]]:
    """Exact Konig bipartite edge coloring in max_deg colors."""
    n_anc, n_data = H_sub.shape
    edges = [(int(q), int(a)) for a in range(n_anc) for q in np.flatnonzero(H_sub[a])]
    max_d = max(int(H_sub.sum(axis=1).max()), int(H_sub.sum(axis=0).max()))
    d_used = [set() for _ in range(n_data)]
    a_used = [set() for _ in range(n_anc)]
    edge_col: dict[tuple[int, int], int] = {}
    for (q, a) in edges:
        common = [c for c in range(max_d) if c not in d_used[q] and c not in a_used[a]]
        if common:
            c = common[0]
            edge_col[(q, a)] = c
            d_used[q].add(c); a_used[a].add(c)
        else:
            c1 = next(c for c in range(max_d) if c not in d_used[q])
            c2 = next(c for c in range(max_d) if c not in a_used[a])
            path = []
            cur_a = a; cur_c = c1
            while True:
                nxt = next(((qq, aa) for (qq, aa), cc in edge_col.items() if aa == cur_a and cc == cur_c), None)
                if nxt is None: break
                path.append(nxt)
                cur_q = nxt[0]
                cur_c = c2 if cur_c == c1 else c1
                nxt2 = next(((qq, aa) for (qq, aa), cc in edge_col.items() if qq == cur_q and cc == cur_c), None)
                if nxt2 is None: break
                path.append(nxt2)
                cur_a = nxt2[1]
                cur_c = c2 if cur_c == c1 else c1
            for e in path:
                edge_col[e] = c2 if edge_col[e] == c1 else c1
            d_used = [set() for _ in range(n_data)]
            a_used = [set() for _ in range(n_anc)]
            for (qq, aa), cc in edge_col.items():
                d_used[qq].add(cc); a_used[aa].add(cc)
            edge_col[(q, a)] = c1
            d_used[q].add(c1); a_used[a].add(c1)
    layers: list[list[tuple[int, int]]] = [[] for _ in range(max_d)]
    for (q, a), c in edge_col.items():
        layers[c].append((q, a))
    for ly in layers:
        qs = [x[0] for x in ly]; ans = [x[1] for x in ly]
        assert len(qs) == len(set(qs)) and len(ans) == len(set(ans))
    return layers


def build_flagged_mcmr_baby_koszul(
    code: dict,
    n_pairs: int = 18,
    basis: str = "Z",
    rounds: int = 6,
    p_2q: float = 1e-3,
    p_1q: float = 5e-5,
    p_mr: float = 1e-3,
    p_idle_mcmr: float = 1e-4,
    emit_qasm: bool = False,
) -> tuple[stim.Circuit, str | None]:
    """
    1-Flagged Anti-Hook MCMR circuit & OpenQASM 3.0 exporter for 4D-Quat(1,1,1,0) [[54, 6, 6*]]:
      - n_pairs = 18 => 54 data + 18 syn + 18 flag = 90 physical qubits (fits Quantinuum Helios 98q!)
      - n_pairs =  9 => 54 data +  9 syn +  9 flag = 72 physical qubits
    Preserves exact bilateral circuit-level distance d_circ = 6/6 (eliminating weight-2/3 sequential hooks).
    """
    HZ, HX = code["H_Z"], code["H_X"]
    LZ, LX = code["L_Z"], code["L_X"]
    n_d = code["n"]
    n_chk = HZ.shape[0]
    assert n_chk % n_pairs == 0
    n_batches = n_chk // n_pairs

    z_batches = [edge_color_bipartite(HZ[b * n_pairs:(b + 1) * n_pairs]) for b in range(n_batches)]
    x_batches = [edge_color_bipartite(HX[b * n_pairs:(b + 1) * n_pairs]) for b in range(n_batches)]
    for zb in z_batches: assert len(zb) == 6
    for xb in x_batches: assert len(xb) == 6

    all_d = list(range(n_d))
    syn_q = list(range(n_d, n_d + n_pairs))
    flg_q = list(range(n_d + n_pairs, n_d + 2 * n_pairs))
    all_q = all_d + syn_q + flg_q

    c = stim.Circuit()
    qasm: list[str] = []
    if emit_qasm:
        qasm.append("OPENQASM 3.0;")
        qasm.append('include "stdgates.inc";')
        qasm.append(f"// Flagged Anti-Hook Baby Koszul 4D-Quat(1,1,1,0) [[{n_d}, {code['k']}, 6*]] | Total Physical Qubits = {n_d + 2*n_pairs}")
        qasm.append(f"// {n_pairs} syn + {n_pairs} flag reusable MCMR ancillas ({2*n_batches} batches/round) | Basis = {basis} | Rounds = {rounds}")
        qasm.append(f"qubit[{n_d}] data;")
        qasm.append(f"qubit[{n_pairs}] syn_a;")
        qasm.append(f"qubit[{n_pairs}] flg_a;")
        qasm.append(f"bit[{rounds * 2 * n_chk}] syn;")
        qasm.append(f"bit[{rounds * 2 * n_chk}] flg;")
        qasm.append(f"bit[{n_d}] data_out;")
        qasm.append("reset data;")
        if basis == "X":
            qasm.append("h data;")

    c.append("R" if basis == "Z" else "RX", all_d)
    if p_mr > 0:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_d, p_mr)
    c.append("TICK")

    rc = 0
    z_recs_all, x_recs_all = [], []
    s_qi = f_qi = 0

    def emit_cx_layer(cx_pairs: list[int]):
        c.append("CX", cx_pairs)
        if p_2q > 0:
            c.append("DEPOLARIZE2", cx_pairs, p_2q)
        if p_1q > 0:
            busy = set(cx_pairs)
            idle = [q for q in all_q if q not in busy]
            if idle:
                c.append("DEPOLARIZE1", idle, p_1q)
        c.append("TICK")

    for r in range(rounds):
        z_recs_r = []
        for bi, layers in enumerate(z_batches):
            c.append("R", syn_q); c.append("RX", flg_q)
            if p_mr > 0:
                c.append("X_ERROR", syn_q, p_mr); c.append("Z_ERROR", flg_q, p_mr)
            if p_idle_mcmr > 0:
                c.append("DEPOLARIZE1", all_d, p_idle_mcmr)
            c.append("TICK")
            if emit_qasm:
                qasm.append(f"// Round {r} Flagged Z-batch {bi}")
                qasm.append("reset syn_a; reset flg_a; h flg_a;")

            emit_cx_layer([v for (q, a) in layers[0] for v in (q, n_d + a)])
            if emit_qasm:
                for (q, a) in layers[0]: qasm.append(f"cx data[{q}], syn_a[{a}];")

            cxf = [v for a in range(n_pairs) for v in (n_d + n_pairs + a, n_d + a)]
            emit_cx_layer(cxf)
            if emit_qasm:
                for a in range(n_pairs): qasm.append(f"cx flg_a[{a}], syn_a[{a}];")

            for li in range(1, 5):
                emit_cx_layer([v for (q, a) in layers[li] for v in (q, n_d + a)])
                if emit_qasm:
                    for (q, a) in layers[li]: qasm.append(f"cx data[{q}], syn_a[{a}];")

            emit_cx_layer(cxf)
            if emit_qasm:
                for a in range(n_pairs): qasm.append(f"cx flg_a[{a}], syn_a[{a}];")

            emit_cx_layer([v for (q, a) in layers[5] for v in (q, n_d + a)])
            if emit_qasm:
                for (q, a) in layers[5]: qasm.append(f"cx data[{q}], syn_a[{a}];")

            if p_mr > 0:
                c.append("X_ERROR", syn_q, p_mr); c.append("Z_ERROR", flg_q, p_mr)
            if p_idle_mcmr > 0:
                c.append("DEPOLARIZE1", all_d, p_idle_mcmr)
            c.append("M", syn_q); z_recs_r.extend(range(rc, rc + n_pairs)); rc += n_pairs
            c.append("MX", flg_q); flg_recs = list(range(rc, rc + n_pairs)); rc += n_pairs
            c.append("TICK")
            if emit_qasm:
                qasm.append("h flg_a;")
                for a in range(n_pairs):
                    qasm.append(f"syn[{s_qi}] = measure syn_a[{a}]; flg[{f_qi}] = measure flg_a[{a}];")
                    s_qi += 1; f_qi += 1
            if basis == "X":
                for a in range(n_pairs):
                    c.append("DETECTOR", [stim.target_rec(flg_recs[a] - rc)], (100 + bi * n_pairs + a, r))
        z_recs_all.append(z_recs_r)

        x_recs_r = []
        for bi, layers in enumerate(x_batches):
            c.append("RX", syn_q); c.append("R", flg_q)
            if p_mr > 0:
                c.append("Z_ERROR", syn_q, p_mr); c.append("X_ERROR", flg_q, p_mr)
            if p_idle_mcmr > 0:
                c.append("DEPOLARIZE1", all_d, p_idle_mcmr)
            c.append("TICK")
            if emit_qasm:
                qasm.append(f"// Round {r} Flagged X-batch {bi}")
                qasm.append("reset syn_a; h syn_a; reset flg_a;")

            emit_cx_layer([v for (q, a) in layers[0] for v in (n_d + a, q)])
            if emit_qasm:
                for (q, a) in layers[0]: qasm.append(f"cx syn_a[{a}], data[{q}];")

            cxf = [v for a in range(n_pairs) for v in (n_d + a, n_d + n_pairs + a)]
            emit_cx_layer(cxf)
            if emit_qasm:
                for a in range(n_pairs): qasm.append(f"cx syn_a[{a}], flg_a[{a}];")

            for li in range(1, 5):
                emit_cx_layer([v for (q, a) in layers[li] for v in (n_d + a, q)])
                if emit_qasm:
                    for (q, a) in layers[li]: qasm.append(f"cx syn_a[{a}], data[{q}];")

            emit_cx_layer(cxf)
            if emit_qasm:
                for a in range(n_pairs): qasm.append(f"cx syn_a[{a}], flg_a[{a}];")

            emit_cx_layer([v for (q, a) in layers[5] for v in (n_d + a, q)])
            if emit_qasm:
                for (q, a) in layers[5]: qasm.append(f"cx syn_a[{a}], data[{q}];")

            if p_mr > 0:
                c.append("Z_ERROR", syn_q, p_mr); c.append("X_ERROR", flg_q, p_mr)
            if p_idle_mcmr > 0:
                c.append("DEPOLARIZE1", all_d, p_idle_mcmr)
            c.append("MX", syn_q); x_recs_r.extend(range(rc, rc + n_pairs)); rc += n_pairs
            c.append("M", flg_q); flg_recs = list(range(rc, rc + n_pairs)); rc += n_pairs
            c.append("TICK")
            if emit_qasm:
                qasm.append("h syn_a;")
                for a in range(n_pairs):
                    qasm.append(f"syn[{s_qi}] = measure syn_a[{a}]; flg[{f_qi}] = measure flg_a[{a}];")
                    s_qi += 1; f_qi += 1
            if basis == "Z":
                for a in range(n_pairs):
                    c.append("DETECTOR", [stim.target_rec(flg_recs[a] - rc)], (200 + bi * n_pairs + a, r))
        x_recs_all.append(x_recs_r)

        meas = z_recs_r if basis == "Z" else x_recs_r
        if r == 0:
            for j in range(n_chk):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc)], (j, r))
        else:
            prev = z_recs_all[-2] if basis == "Z" else x_recs_all[-2]
            for j in range(n_chk):
                c.append("DETECTOR", [stim.target_rec(meas[j] - rc), stim.target_rec(prev[j] - rc)], (j, r))

    if p_mr > 0:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", all_d, p_mr)
    c.append("M" if basis == "Z" else "MX", all_d)
    dm = list(range(rc, rc + n_d)); rc += n_d
    if emit_qasm:
        if basis == "X": qasm.append("h data;")
        qasm.append("data_out = measure data;")

    H_chk = HZ if basis == "Z" else HX
    L_obs = LZ if basis == "Z" else LX
    last_m = z_recs_all[-1] if basis == "Z" else x_recs_all[-1]
    for j in range(n_chk):
        recs = [stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(H_chk[j])] + [stim.target_rec(last_m[j] - rc)]
        c.append("DETECTOR", recs, (j, rounds))
    for l_i in range(L_obs.shape[0]):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(L_obs[l_i])], l_i)
    return c, ("\n".join(qasm) if emit_qasm else None)
