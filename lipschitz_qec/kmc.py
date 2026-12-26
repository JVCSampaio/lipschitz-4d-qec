"""
Python interface to the native C++20 multi-threaded O(1)-bucketed exact Davies thermal-bath
Gillespie KMC engine (`cpp/davies_kmc_fast.cpp`) with equal-time Fisher exact tests.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import numpy as np
from scipy.stats import fisher_exact


def write_sparse_matrix(path: str, H: np.ndarray) -> None:
    m, n = H.shape
    with open(path, "w") as f:
        f.write(f"{m} {n}\n")
        for r in range(m):
            cols = np.flatnonzero(H[r])
            f.write(f"{len(cols)} " + " ".join(str(int(c)) for c in cols) + "\n")


def run_davies_kmc_cpp(
    exe_path: str,
    H_Z: np.ndarray,
    beta: float,
    J: float,
    t_probes: list[float],
    n_traj: int = 64,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Invoke compiled `davies_kmc_fast` executable and return:
      - errs: uint8 array of shape (n_traj, len(t_probes), n)
      - flags: uint8 array of shape (n_traj, len(t_probes)) (1 = uncensored, 0 = step-censored)
      - info: stdout summary string from C++ binary.
    """
    _, n = H_Z.shape
    with tempfile.TemporaryDirectory() as td:
        mat_p = os.path.join(td, "H.mat")
        bin_p = os.path.join(td, "snap.bin")
        write_sparse_matrix(mat_p, H_Z)
        cmd = [exe_path, mat_p, f"{beta:.6f}", f"{J:.8f}", str(n_traj), str(seed), bin_p] + [f"{t:.1f}" for t in t_probes]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        raw = np.fromfile(bin_p, dtype=np.uint8).reshape((n_traj, len(t_probes), n + 1))
        return raw[:, :, :n].copy(), raw[:, :, n].copy(), proc.stdout.strip()


def equal_time_fisher_p(surv_a: int, surv_b: int, n_traj: int) -> float:
    """Two-sided exact Fisher test comparing survival counts at identical uncensored physical time t*."""
    _, pval = fisher_exact([[surv_a, n_traj - surv_a], [surv_b, n_traj - surv_b]])
    return float(pval)
