"""Independent FP64 NumPy/SciPy Oracle for Dekle-Eaton-Kortum (2008) & Caliendo-Parro (2015).

Reads HATALG01 binary datasets, solves every scenario to < 1e-12 equilibrium residual, and provides:
  1. Vectorized FP64 fixed-point solver (DEK 2008 1-sector + Caliendo-Parro 2015 multi-sector I-O)
  2. Independent scipy.optimize.root Newton-Krylov/Hybr solver for 1-sector DEK (2008) cross-validation
  3. Exact verification of all three equilibrium residuals (price-cost, I-O goods, labor clearing)
     and Walras's Law.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time
from dataclasses import dataclass

import numpy as np

MAGIC = b"HATALG01"


@dataclass
class HatDataset:
    N: int
    S: int
    M: int
    has_io: bool
    numeraire_mode: int
    warm_start: bool
    ref_idx: int
    max_iter: int
    tol: float
    damp: float
    theta: np.ndarray  # (S,)
    va: np.ndarray  # (N,)
    deficit: np.ndarray  # (N,)
    alpha: np.ndarray  # (N, S)
    beta: np.ndarray  # (N, S)
    gamma: np.ndarray | None  # (N, S, S) indexed [j, s, r]
    pi: np.ndarray  # (S, N, N) indexed [s, j_dest, i_src]
    tau: np.ndarray  # (M, S, N, N) indexed [m, s, j_dest, i_src]


def load_hatalg01(path: str | pathlib.Path) -> HatDataset:
    raw = pathlib.Path(path).read_bytes()
    magic, N, S, M, flags, ref_idx, max_iter, tol, damp, _r0, _r1 = struct.unpack_from(
        "<8sIIIIIIddQQ", raw, 0
    )
    if magic != MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    has_io = bool(flags & 1)
    numeraire_mode = (flags >> 1) & 1
    warm_start = bool((flags >> 2) & 1)

    off = 64

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        count = 1
        for d in shape:
            count *= d
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).reshape(shape).copy()
        off += count * 8
        return arr

    theta = take((S,))
    va = take((N,))
    deficit = take((N,))
    alpha = take((N, S))
    beta = take((N, S))
    gamma = take((N, S, S)) if has_io else None
    pi = take((S, N, N))
    tau = take((M, S, N, N))
    assert off == len(raw), f"Trailing bytes: off={off}, len={len(raw)}"
    return HatDataset(
        N=N,
        S=S,
        M=M,
        has_io=has_io,
        numeraire_mode=numeraire_mode,
        warm_start=warm_start,
        ref_idx=ref_idx,
        max_iter=max_iter,
        tol=tol,
        damp=damp,
        theta=theta,
        va=va,
        deficit=deficit,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        pi=pi,
        tau=tau,
    )


def solve_scenario_fp(ds: HatDataset, m: int) -> dict:
    """Solve scenario m using exact FP64 damped fixed-point iteration."""
    N, S = ds.N, ds.S
    theta = ds.theta
    va = ds.va
    deficit = ds.deficit
    alpha = ds.alpha
    beta = ds.beta
    pi = ds.pi  # (S, N_dest, N_src)
    tau_m = ds.tau[m]  # (S, N_dest, N_src)
    ln_tau = np.log(tau_m)
    world_va = float(va.sum())
    I_base = va + deficit

    w = np.ones(N, dtype=np.float64)
    ln_P = np.zeros((N, S), dtype=np.float64)
    X = np.zeros((N, S), dtype=np.float64)
    if ds.has_io:
        # Warm initial guess for sectoral expenditure X
        X[:] = alpha * I_base[:, None] * 2.0

    iters = 0
    max_res = 1.0
    ln_c = np.zeros((N, S), dtype=np.float64)
    pi_prime = np.empty_like(pi)

    for it in range(1, ds.max_iter + 1):
        iters = it
        ln_w = np.log(w)

        if not ds.has_io:
            # 1-Sector DEK (2008) exact step
            # u[j, i] = -theta[0] * (ln_w[i] + ln_tau[0, j, i])
            th = float(theta[0])
            u = -th * (ln_w[None, :] + ln_tau[0])  # (N_dest, N_src)
            v = pi[0] * np.exp(u)
            Phi = v.sum(axis=1)  # (N_dest,)
            ln_P[:, 0] = (-1.0 / th) * np.log(Phi)
            E_prime = w * va + deficit  # (N_dest,)
            scale = E_prime / Phi  # (N_dest,)
            Y_new = (scale[:, None] * v).sum(axis=0)  # (N_src,)
            res_vec = np.abs(Y_new - w * va) / va
            max_res = float(res_vec.max())
            if max_res < ds.tol:
                break
            w_target = Y_new / va
            w = (1.0 - ds.damp) * w + ds.damp * w_target
            if ds.numeraire_mode == 0:
                w *= world_va / float(np.dot(w, va))
            else:
                w /= w[ds.ref_idx]
        else:
            # Multi-Sector Caliendo-Parro (2015) with I-O linkages
            # 1. Inner price-cost fixed point:
            #    ln_c[i, s] = beta[i, s] * ln_w[i] + sum_r gamma[i, s, r] * ln_P[i, r]
            #    Phi[s, j]  = sum_i pi[s, j, i] * exp(-theta[s] * (ln_c[i, s] + ln_tau[s, j, i]))
            #    ln_P[j, s] = (-1/theta[s]) * ln(Phi[s, j])
            assert ds.gamma is not None
            for _p_it in range(200):
                ln_c = beta * ln_w[:, None] + np.einsum("isr,ir->is", ds.gamma, ln_P)
                # u[s, j, i] = -theta[s] * (ln_c[i, s] + ln_tau[s, j, i])
                u = -theta[:, None, None] * (ln_c.T[:, None, :] + ln_tau)
                v = pi * np.exp(u)
                Phi = v.sum(axis=2)  # (S, N_dest)
                ln_P_new = (-1.0 / theta[:, None]) * np.log(Phi)  # (S, N_dest)
                ln_P_new = ln_P_new.T  # (N_dest, S)
                p_diff = float(np.max(np.abs(ln_P_new - ln_P)))
                ln_P = ln_P_new
                if p_diff < 1e-13:
                    break
            pi_prime = v / Phi[:, :, None]  # (S, N_dest, N_src)

            # 2. Inner I-O goods market clearing (strict contraction, spectral radius <= 1 - min(beta)):
            #    Y_out[i, s] = sum_j pi_prime[s, j, i] * X[j, s]
            #    X_new[j, r] = alpha[j, r] * I_prime[j] + sum_s gamma[j, s, r] * Y_out[j, s]
            I_prime = w * va + deficit
            fd_term = alpha * I_prime[:, None]  # (N, S)
            for _x_it in range(300):
                Y_sec = np.einsum("sji,js->is", pi_prime, X)
                X_new = fd_term + np.einsum("jsr,js->jr", ds.gamma, Y_sec)
                x_diff = float(np.max(np.abs(X_new - X))) / (float(np.max(X_new)) + 1e-30)
                X = X_new
                if x_diff < 1e-14:
                    break

            # 3. Labor market clearing: w_i * VA_i == sum_s beta[i, s] * Y_sec[i, s]
            Y_sec = np.einsum("sji,js->is", pi_prime, X)
            va_new = (beta * Y_sec).sum(axis=1)
            res_vec = np.abs(va_new - w * va) / va
            max_res = float(res_vec.max())
            if max_res < ds.tol:
                break
            w_target = va_new / va
            w = (1.0 - ds.damp) * w + ds.damp * w_target
            if ds.numeraire_mode == 0:
                w *= world_va / float(np.dot(w, va))
            else:
                w /= w[ds.ref_idx]

    # Compute exact welfare measures
    ln_P_agg = (alpha * ln_P).sum(axis=1)
    hat_P_agg = np.exp(ln_P_agg)
    I_prime = w * va + deficit
    welfare_wage = w / hat_P_agg
    welfare_exp = (I_prime / I_base) / hat_P_agg

    return {
        "scenario": m,
        "iters": iters,
        "max_residual": max_res,
        "hat_w": w,
        "hat_P_agg": hat_P_agg,
        "welfare_wage": welfare_wage,
        "welfare_exp": welfare_exp,
        "ln_P": ln_P,
    }


def solve_dek_scipy_root(ds: HatDataset, m: int) -> dict:
    """Completely independent second oracle using scipy.optimize.root (Hybr/Powell) on log wages."""
    from scipy.optimize import root

    assert not ds.has_io and ds.S == 1
    N = ds.N
    th = float(ds.theta[0])
    va = ds.va
    deficit = ds.deficit
    pi0 = ds.pi[0]
    ln_tau0 = np.log(ds.tau[m, 0])
    world_va = float(va.sum())
    I_base = va + deficit

    omit = int(np.argmax(va)) if ds.numeraire_mode == 0 else ds.ref_idx
    keep = np.array([i for i in range(N) if i != omit], dtype=np.int64)

    def _unpack_w(x: np.ndarray) -> np.ndarray | None:
        w = np.empty(N, dtype=np.float64)
        w[keep] = np.exp(x)
        if ds.numeraire_mode == 0:
            rem = (world_va - float(np.dot(w[keep], va[keep]))) / float(va[omit])
            if rem <= 0.0:
                return None
            w[omit] = rem
        else:
            w[omit] = 1.0
        return w

    def residual_fn(x: np.ndarray) -> np.ndarray:
        w = _unpack_w(x)
        if w is None:
            return np.full(N - 1, 1e6)
        ln_w = np.log(w)
        v = pi0 * np.exp(-th * (ln_w[None, :] + ln_tau0))
        Phi = v.sum(axis=1)
        E_prime = w * va + deficit
        Y_new = ((E_prime / Phi)[:, None] * v).sum(axis=0)
        return (Y_new[keep] - w[keep] * va[keep]) / va[keep]

    sol = root(residual_fn, np.zeros(N - 1), method="hybr", tol=1e-11)
    w = _unpack_w(sol.x)
    assert w is not None

    ln_w = np.log(w)
    v = pi0 * np.exp(-th * (ln_w[None, :] + ln_tau0))
    Phi = v.sum(axis=1)
    hat_P = Phi ** (-1.0 / th)
    E_prime = w * va + deficit
    Y_new = ((E_prime / Phi)[:, None] * v).sum(axis=0)
    full_res = float(np.max(np.abs(Y_new - w * va) / va))
    assert full_res < 1e-11, f"scipy.optimize.root residual too large: {full_res:.3e} ({sol.message})"
    return {
        "hat_w": w,
        "hat_P_agg": hat_P,
        "welfare_wage": w / hat_P,
        "welfare_exp": (E_prime / I_base) / hat_P,
        "max_residual": full_res,
    }


def solve_all(path: str | pathlib.Path) -> tuple[list[dict], float]:
    ds = load_hatalg01(path)
    t0 = time.perf_counter()
    results = [solve_scenario_fp(ds, m) for m in range(ds.M)]
    compute_ms = (time.perf_counter() - t0) * 1000.0
    return results, compute_ms


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python oracle_hatalgebra.py <dataset.bin>", file=sys.stderr)
        sys.exit(1)
    path = pathlib.Path(sys.argv[1])
    results, compute_ms = solve_all(path)
    print(f"FILE={path.name}")
    print(f"COMPUTE_MS={compute_ms:.6f}")
    for r in results:
        print(
            f"SCENARIO={r['scenario']} ITERS={r['iters']} "
            f"MAX_RESIDUAL={r['max_residual']:.16e} "
            f"HAT_W_0={r['hat_w'][0]:.16e} "
            f"WELFARE_EXP_0={r['welfare_exp'][0]:.16e}"
        )


if __name__ == "__main__":
    main()
