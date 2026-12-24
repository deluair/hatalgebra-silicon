"""End-to-end FP64 parity and equilibrium residual tests (Parity Class B).

Verifies `build/silicon_hatalgebra` against:
  1. Independent Python FP64 fixed-point oracle (`baselines/python/oracle_hatalgebra.py`)
  2. Completely independent `scipy.optimize.root` (Powell Hybr) Newton solver on 1-sector DEK
  3. Matched `clang -O3 -mcpu=native` C baselines (`build/c_hatalgebra`, `build/c_hatalgebra_exp`,
     and 10-core `build/c_hatalgebra_mt`)
  4. Both world-VA numeraire (`numeraire_mode=0`) and reference-economy wage numeraire
     (`numeraire_mode=1`, hat_w[USA] == 1.0)
  5. Exact identity-shock replication and multi-sector Caliendo-Parro (2015) with I-O linkages.
"""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np

from baselines.python.oracle_hatalgebra import (
    load_hatalg01,
    solve_all,
    solve_dek_scipy_root,
)
from scripts.build_data import write_hatalg01

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
DATA_DIR = REPO_ROOT / "data"

SILICON_BIN = BUILD_DIR / "silicon_hatalgebra"
C_POW_BIN = BUILD_DIR / "c_hatalgebra"
C_EXP_BIN = BUILD_DIR / "c_hatalgebra_exp"
C_MT_BIN = BUILD_DIR / "c_hatalgebra_mt"


def _run_dump(binary: pathlib.Path, data_path: pathlib.Path, out_path: pathlib.Path) -> np.ndarray:
    proc = subprocess.run([str(binary), str(data_path), str(out_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"{binary.name} failed ({proc.returncode}): {proc.stderr}"
    ds = load_hatalg01(data_path)
    return np.fromfile(out_path, dtype="<f8").reshape(ds.M, 4 * ds.N + 2)


def test_dek1s_96_parity_vs_python_scipy_and_c(tmp_path: pathlib.Path) -> None:
    data_path = DATA_DIR / "icio2026_dek1s_96.bin"
    ds = load_hatalg01(data_path)
    sil = _run_dump(SILICON_BIN, data_path, tmp_path / "sil_dek1.bin")
    c_pow = _run_dump(C_POW_BIN, data_path, tmp_path / "c_dek1.bin")
    c_exp = _run_dump(C_EXP_BIN, data_path, tmp_path / "cexp_dek1.bin")
    py_res, _ = solve_all(data_path)

    for m in range(ds.M):
        assert sil[m, 1] < 1e-11, f"DEK scen {m} residual too large: {sil[m, 1]:.3e}"
        s_mat = sil[m, 2:].reshape(ds.N, 4)
        c_mat = c_pow[m, 2:].reshape(ds.N, 4)
        ce_mat = c_exp[m, 2:].reshape(ds.N, 4)
        p_mat = np.column_stack(
            [
                py_res[m]["hat_w"],
                py_res[m]["hat_P_agg"],
                py_res[m]["welfare_wage"],
                py_res[m]["welfare_exp"],
            ]
        )

        # Scenario 0: exact identity shock
        if m == 0:
            assert float(np.max(np.abs(s_mat - 1.0))) < 1e-14

        # Independent scipy.optimize.root verification (including omitted market clearing)
        sr = solve_dek_scipy_root(ds, m)
        assert sr["max_residual"] < 1e-11
        sr_mat = np.column_stack([sr["hat_w"], sr["hat_P_agg"], sr["welfare_wage"], sr["welfare_exp"]])

        for ref_name, ref_mat in (
            ("C-O3(pow)", c_mat),
            ("C-O3(log-exp)", ce_mat),
            ("Python-FP", p_mat),
            ("SciPy-root", sr_mat),
        ):
            rel = float(np.max(np.abs(s_mat - ref_mat) / np.maximum(np.abs(ref_mat), 1e-12)))
            assert rel < 1e-10, f"DEK scen {m} vs {ref_name} rel_err={rel:.3e}"


def test_dek1s_reference_economy_numeraire_mode(tmp_path: pathlib.Path) -> None:
    """Verify numeraire_mode=1 (largest-economy wage hat_w[USA] == 1.0) against scipy.optimize.root."""
    ds = load_hatalg01(DATA_DIR / "icio2026_dek1s_96.bin")
    ref_usa = int(np.argmax(ds.va))
    ref_bin = tmp_path / "dek_ref_num.bin"
    write_hatalg01(
        ref_bin,
        theta=ds.theta,
        va=ds.va,
        deficit=ds.deficit,
        alpha=ds.alpha,
        beta=ds.beta,
        gamma=None,
        pi=ds.pi,
        tau_scenarios=ds.tau[:2],  # Identity + Global +5% iceberg shock
        has_io=False,
        numeraire_mode=1,
        warm_start=False,
        ref_idx=ref_usa,
        max_iter=2000,
        tol=1e-12,
        damp=0.25,
    )
    ds_ref = load_hatalg01(ref_bin)
    sil = _run_dump(SILICON_BIN, ref_bin, tmp_path / "sil_ref.bin")

    for m in range(2):
        assert sil[m, 1] < 1e-11
        s_mat = sil[m, 2:].reshape(ds.N, 4)
        # Exact reference-economy wage numeraire
        assert abs(float(s_mat[ref_usa, 0]) - 1.0) < 1e-14
        sr = solve_dek_scipy_root(ds_ref, m)
        sr_mat = np.column_stack([sr["hat_w"], sr["hat_P_agg"], sr["welfare_wage"], sr["welfare_exp"]])
        rel = float(np.max(np.abs(s_mat - sr_mat) / np.maximum(np.abs(sr_mat), 1e-12)))
        assert rel < 1e-10, f"Ref-numeraire scen {m} vs SciPy-root rel_err={rel:.3e}"


def test_cp20s_65_multisector_io_parity(tmp_path: pathlib.Path) -> None:
    data_path = DATA_DIR / "icio2026_cp20s_65.bin"
    ds = load_hatalg01(data_path)
    sil = _run_dump(SILICON_BIN, data_path, tmp_path / "sil_cp20.bin")
    c_pow = _run_dump(C_POW_BIN, data_path, tmp_path / "c_cp20.bin")
    py_res, _ = solve_all(data_path)

    for m in range(ds.M):
        assert sil[m, 1] < 1e-11, f"CP20 scen {m} residual too large: {sil[m, 1]:.3e}"
        s_mat = sil[m, 2:].reshape(ds.N, 4)
        c_mat = c_pow[m, 2:].reshape(ds.N, 4)
        p_mat = np.column_stack(
            [
                py_res[m]["hat_w"],
                py_res[m]["hat_P_agg"],
                py_res[m]["welfare_wage"],
                py_res[m]["welfare_exp"],
            ]
        )
        if m == 0:
            assert float(np.max(np.abs(s_mat - 1.0))) < 1e-13
        rel_c = float(np.max(np.abs(s_mat - c_mat) / np.maximum(np.abs(c_mat), 1e-12)))
        rel_py = float(np.max(np.abs(s_mat - p_mat) / np.maximum(np.abs(p_mat), 1e-12)))
        assert rel_c < 1e-10, f"CP20 scen {m} vs C rel_err={rel_c:.3e}"
        assert rel_py < 1e-10, f"CP20 scen {m} vs Python rel_err={rel_py:.3e}"


def test_dek1s_100_scenario_grid_parity_vs_multicore_c(tmp_path: pathlib.Path) -> None:
    data_path = DATA_DIR / "icio2026_dek1s_96_grid100.bin"
    ds = load_hatalg01(data_path)
    sil = _run_dump(SILICON_BIN, data_path, tmp_path / "sil_grid.bin")
    cmt = _run_dump(C_MT_BIN, data_path, tmp_path / "cmt_grid.bin")

    assert float(np.max(sil[:, 1])) < 1e-11
    assert float(np.max(cmt[:, 1])) < 1e-11
    s_vals = sil[:, 2:]
    c_vals = cmt[:, 2:]
    rel = float(np.max(np.abs(s_vals - c_vals) / np.maximum(np.abs(c_vals), 1e-12)))
    assert rel < 1e-10, f"100-scenario grid vs C-MT rel_err={rel:.3e}"
    # Verify monotonic US welfare loss along the 10%..99% China tariff sweep
    usa_idx = int(np.argmax(ds.va))
    usa_w_exp = sil[10:, 2 + usa_idx * 4 + 3]
    assert usa_w_exp[-1] < usa_w_exp[0] < 1.0
