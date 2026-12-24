"""End-to-end FP64 parity, transcendental precision, and malformed-input safety tests.

Verifies `build/silicon_hatalgebra` against:
  1. Standalone live ARM64 machine-code tests for `exp_2d` ([-700, 700] <= 5e-16),
     `ln_d` ([1e-300, 1e+300] <= 5e-16 plus 0/-1/NaN/+inf guards), and `print_f64_17` (NaN/Inf guards)
  2. Independent Python FP64 fixed-point oracle (`baselines/python/oracle_hatalgebra.py`)
  3. Completely independent `scipy.optimize.root` (Powell Hybr) Newton solver on 1-sector DEK
  4. All algorithm-matched `clang -O3 -mcpu=native` C baselines:
     `c_hatalgebra` (pow), `c_hatalgebra_exp` (scalar log-exp), `c_hatalgebra_veclib`
     (Apple Darwin_libsystem_m vector exp), `c_hatalgebra_simd` (NEON intrinsics), & 10-core C-MT
  5. Full 70x20 CP20 (all 27 EU27 members), full 96x50 CP50, 100-scenario DEK sweep (strict monotonicity),
     both numeraire modes, and malformed/truncated/NaN/non-convergent input rejection.
"""

from __future__ import annotations

import decimal
import math
import pathlib
import struct
import subprocess

import numpy as np

from baselines.python.oracle_hatalgebra import (
    load_hatalg01,
    solve_all,
    solve_dek_scipy_root,
)
from scripts.build_data import write_hatalg01
from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.math_neon import (
    add_neon_exp_constants,
    emit_exp_2d_subroutine,
    emit_ln_d_subroutine,
    emit_print_f64_17_subroutine,
)
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_newline,
    emit_write_file_subroutine,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
DATA_DIR = REPO_ROOT / "data"

SILICON_BIN = BUILD_DIR / "silicon_hatalgebra"
C_POW_BIN = BUILD_DIR / "c_hatalgebra"
C_EXP_BIN = BUILD_DIR / "c_hatalgebra_exp"
C_VECLIB_BIN = BUILD_DIR / "c_hatalgebra_veclib"
C_SIMD_BIN = BUILD_DIR / "c_hatalgebra_simd"
C_MT_BIN = BUILD_DIR / "c_hatalgebra_mt"


def _run_dump(binary: pathlib.Path, data_path: pathlib.Path, out_path: pathlib.Path) -> np.ndarray:
    proc = subprocess.run([str(binary), str(data_path), str(out_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"{binary.name} failed ({proc.returncode}): {proc.stderr}"
    assert "CONVERGED=1" in proc.stdout, f"{binary.name} did not report CONVERGED=1:\n{proc.stdout}"
    ds = load_hatalg01(data_path)
    return np.fromfile(out_path, dtype="<f8").reshape(ds.M, 4 * ds.N + 2)


def test_standalone_neon_exp_2d_and_ln_d_precision_and_guards(tmp_path: pathlib.Path) -> None:
    """Emit a tiny live ARM64 test harness calling _exp_2d, _ln_d, and _print_f64_17 directly."""
    asm = Arm64Asm()
    exp_lbls = add_neon_exp_constants(asm, prefix="_texp")

    # Test binary argv[1]=in.f64 (N doubles), argv[2]=out_exp.f64, argv[3]=out_ln.f64
    # Also prints NaN, +Inf, -Inf via _print_f64_17 to verify zero infinite loops.
    asm.add_u64_const("_bits_nan", 0x7FF8000000000000)
    asm.add_u64_const("_bits_pinf", 0x7FF0000000000000)
    asm.add_u64_const("_bits_ninf", 0xFFF0000000000000)

    asm.label("_start")
    asm.mov(20, 1)  # argv
    asm.ldr(0, 20, 8)  # argv[1]
    asm.movz(1, 16)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)  # in_ptr
    asm.mov(22, 1)  # in_bytes
    asm.lsr_imm(23, 22, 3)  # count = in_bytes / 8

    emit_mmap_anon(asm, 22, 24)  # exp_out_ptr
    emit_mmap_anon(asm, 22, 25)  # ln_out_ptr

    # Run _exp_2d on pairs of inputs
    asm.movz(26, 0)
    asm.label("_el")
    asm.cmp(26, 23)
    asm.b_cond("hs", "_ed")
    asm.ldr_q(0, 21, 0)
    asm.add_imm(21, 21, 16)
    asm.bl("_exp_2d")
    asm.str_q(0, 24, 0)
    asm.add_imm(24, 24, 16)
    asm.add_imm(26, 26, 2)
    asm.b("_el")
    asm.label("_ed")

    # Reset pointers & run _ln_d on every element
    asm.sub(21, 21, 22)
    asm.sub(24, 24, 22)
    asm.movz(26, 0)
    asm.label("_ll")
    asm.cmp(26, 23)
    asm.b_cond("hs", "_ld")
    asm.ldr_d(0, 21, 0)
    asm.add_imm(21, 21, 8)
    asm.bl("_ln_d")
    asm.str_d(0, 25, 0)
    asm.add_imm(25, 25, 8)
    asm.add_imm(26, 26, 1)
    asm.b("_ll")
    asm.label("_ld")
    asm.sub(25, 25, 22)

    # Write output files
    asm.ldr(0, 20, 16)  # argv[2]
    asm.mov(1, 24)
    asm.mov(2, 22)
    asm.bl("_write_file")

    asm.ldr(0, 20, 24)  # argv[3]
    asm.mov(1, 25)
    asm.mov(2, 22)
    asm.bl("_write_file")

    # Print NaN, +Inf, -Inf via _print_f64_17 (must not hang!)
    for lbl, nl in (("_bits_nan", "_nl_a"), ("_bits_pinf", "_nl_b"), ("_bits_ninf", "_nl_c")):
        asm.ldr_d_lit(0, lbl)
        asm.bl("_print_f64_17")
        emit_print_newline(asm, nl)

    emit_exit(asm, 0)
    emit_exp_2d_subroutine(asm, exp_lbls, "_exp_2d")
    emit_ln_d_subroutine(asm, "_ln_d")
    emit_print_f64_17_subroutine(asm, "_print_f64_17")
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_write_file_subroutine(asm, "_write_file")

    raw, code_len = asm.assemble()
    harness = tmp_path / "math_harness"
    emit_macho_arm64(raw, code_len, harness, identifier="math_harness")

    # Build dense exp test grid across [-700, 700] + ln test grid across [1e-300, 1e+300] + edge values
    exp_xs = np.concatenate(
        [
            np.linspace(-700.0, 700.0, 2002),
            np.linspace(-30.0, 30.0, 500),
            np.array([0.0, -0.0, 1.0, -1.0, math.log(2.0), -math.log(2.0)]),
        ]
    )
    if len(exp_xs) % 2 == 1:
        exp_xs = np.append(exp_xs, 0.0)
    in_exp = tmp_path / "in_exp.f64"
    out_exp = tmp_path / "out_exp.f64"
    out_ln_unused = tmp_path / "out_ln_unused.f64"
    exp_xs.astype("<f8").tofile(in_exp)

    proc = subprocess.run(
        [str(harness), str(in_exp), str(out_exp), str(out_ln_unused)],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert proc.stdout.splitlines() == ["nan", "inf", "-inf"], (
        f"Bad non-finite printer output: {proc.stdout!r}"
    )

    got_exp = np.fromfile(out_exp, dtype="<f8")
    decimal.getcontext().prec = 60
    max_exp_err = 0.0
    for x, y in zip(exp_xs, got_exp):
        ref = float(decimal.Decimal.from_float(float(x)).exp())
        err = abs(float(y) - ref) / ref
        if err > max_exp_err:
            max_exp_err = err
    assert max_exp_err < 5e-16, f"exp_2d max rel err too high: {max_exp_err:.3e}"

    # Now test ln_d across [1e-300, 1e+300] + edge values (0, -0, -1, NaN, +inf)
    ln_pos = np.concatenate(
        [
            np.geomspace(1e-300, 1e300, 1000),
            np.linspace(math.sqrt(0.5) - 0.05, math.sqrt(2.0) + 0.05, 500),
            np.array([1.0, math.sqrt(0.5), math.sqrt(2.0), math.e, 2.0, 0.5]),
        ]
    )
    ln_edges = np.array([0.0, -0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    ln_all = np.concatenate([ln_pos, ln_edges])
    if len(ln_all) % 2 == 1:
        ln_all = np.append(ln_all, 1.0)
    in_ln = tmp_path / "in_ln.f64"
    out_exp_unused = tmp_path / "out_exp_unused.f64"
    out_ln = tmp_path / "out_ln.f64"
    ln_all.astype("<f8").tofile(in_ln)

    subprocess.run(
        [str(harness), str(in_ln), str(out_exp_unused), str(out_ln)],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    got_ln = np.fromfile(out_ln, dtype="<f8")
    max_ln_err = 0.0
    for x, y in zip(ln_pos, got_ln[: len(ln_pos)]):
        ref = float(decimal.Decimal.from_float(float(x)).ln())
        if abs(ref) > 1e-12:
            err = abs(float(y) - ref) / abs(ref)
            if err > max_ln_err:
                max_ln_err = err
    assert max_ln_err < 5e-16, f"ln_d max rel err too high: {max_ln_err:.3e}"

    edge_res = got_ln[len(ln_pos) : len(ln_pos) + len(ln_edges)]
    assert math.isinf(edge_res[0]) and edge_res[0] < 0  # ln(+0.0) == -inf
    assert math.isinf(edge_res[1]) and edge_res[1] < 0  # ln(-0.0) == -inf
    assert math.isnan(edge_res[2])  # ln(-1.0) == NaN
    assert math.isnan(edge_res[3])  # ln(NaN) == NaN
    assert math.isinf(edge_res[4]) and edge_res[4] > 0  # ln(+inf) == +inf
    assert math.isnan(edge_res[5])  # ln(-inf) == NaN


def test_dek1s_96_parity_vs_python_scipy_and_all_c(tmp_path: pathlib.Path) -> None:
    data_path = DATA_DIR / "icio2026_dek1s_96.bin"
    ds = load_hatalg01(data_path)
    sil = _run_dump(SILICON_BIN, data_path, tmp_path / "sil_dek1.bin")
    c_pow = _run_dump(C_POW_BIN, data_path, tmp_path / "c_dek1.bin")
    c_exp = _run_dump(C_EXP_BIN, data_path, tmp_path / "cexp_dek1.bin")
    c_vec = _run_dump(C_VECLIB_BIN, data_path, tmp_path / "cvec_dek1.bin")
    c_simd = _run_dump(C_SIMD_BIN, data_path, tmp_path / "csimd_dek1.bin")
    py_res, _ = solve_all(data_path)

    for m in range(ds.M):
        assert sil[m, 1] < 1e-12, f"DEK scen {m} residual too large: {sil[m, 1]:.3e}"
        s_mat = sil[m, 2:].reshape(ds.N, 4)
        p_mat = np.column_stack(
            [
                py_res[m]["hat_w"],
                py_res[m]["hat_P_agg"],
                py_res[m]["welfare_wage"],
                py_res[m]["welfare_exp"],
            ]
        )

        if m == 0:
            assert float(np.max(np.abs(s_mat - 1.0))) < 1e-14

        for ref_name, ref_mat in (
            ("C-O3(pow)", c_pow[m, 2:].reshape(ds.N, 4)),
            ("C-O3(log-exp)", c_exp[m, 2:].reshape(ds.N, 4)),
            ("C-O3(veclib)", c_vec[m, 2:].reshape(ds.N, 4)),
            ("C-O3(NEON-simd)", c_simd[m, 2:].reshape(ds.N, 4)),
            ("Python-FP", p_mat),
        ):
            rel = float(np.max(np.abs(s_mat - ref_mat) / np.maximum(np.abs(ref_mat), 1e-12)))
            assert rel < 1e-13, f"DEK scen {m} vs {ref_name} rel_err={rel:.3e}"

        # Independent scipy.optimize.root verification (including omitted market clearing)
        sr = solve_dek_scipy_root(ds, m)
        assert sr["max_residual"] < 1e-11
        sr_mat = np.column_stack([sr["hat_w"], sr["hat_P_agg"], sr["welfare_wage"], sr["welfare_exp"]])
        rel_sr = float(np.max(np.abs(s_mat - sr_mat) / np.maximum(np.abs(sr_mat), 1e-12)))
        assert rel_sr < 1e-11, f"DEK scen {m} vs SciPy-root rel_err={rel_sr:.3e}"


def test_dek1s_reference_economy_numeraire_mode(tmp_path: pathlib.Path) -> None:
    """Verify numeraire_mode=1 (hat_w[USA] == 1.0) against scipy.optimize.root."""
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
        tau_scenarios=ds.tau[:2],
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
        assert sil[m, 1] < 1e-12
        s_mat = sil[m, 2:].reshape(ds.N, 4)
        assert abs(float(s_mat[ref_usa, 0]) - 1.0) < 1e-14
        sr = solve_dek_scipy_root(ds_ref, m)
        sr_mat = np.column_stack([sr["hat_w"], sr["hat_P_agg"], sr["welfare_wage"], sr["welfare_exp"]])
        rel = float(np.max(np.abs(s_mat - sr_mat) / np.maximum(np.abs(sr_mat), 1e-12)))
        assert rel < 1e-11, f"Ref-numeraire scen {m} vs SciPy-root rel_err={rel:.3e}"


def test_cp20s_70_multisector_io_parity_all_baselines(tmp_path: pathlib.Path) -> None:
    data_path = DATA_DIR / "icio2026_cp20s_70.bin"
    ds = load_hatalg01(data_path)
    sil = _run_dump(SILICON_BIN, data_path, tmp_path / "sil_cp20.bin")
    c_pow = _run_dump(C_POW_BIN, data_path, tmp_path / "c_cp20.bin")
    c_exp = _run_dump(C_EXP_BIN, data_path, tmp_path / "cexp_cp20.bin")
    c_vec = _run_dump(C_VECLIB_BIN, data_path, tmp_path / "cvec_cp20.bin")
    c_simd = _run_dump(C_SIMD_BIN, data_path, tmp_path / "csimd_cp20.bin")
    py_res, _ = solve_all(data_path)

    for m in range(ds.M):
        assert sil[m, 1] < 1e-12, f"CP20 scen {m} residual too large: {sil[m, 1]:.3e}"
        s_mat = sil[m, 2:].reshape(ds.N, 4)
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
        for ref_name, ref_mat in (
            ("C-O3(pow)", c_pow[m, 2:].reshape(ds.N, 4)),
            ("C-O3(log-exp)", c_exp[m, 2:].reshape(ds.N, 4)),
            ("C-O3(veclib)", c_vec[m, 2:].reshape(ds.N, 4)),
            ("C-O3(NEON-simd)", c_simd[m, 2:].reshape(ds.N, 4)),
            ("Python-FP", p_mat),
        ):
            rel = float(np.max(np.abs(s_mat - ref_mat) / np.maximum(np.abs(ref_mat), 1e-12)))
            assert rel < 1e-13, f"CP20 scen {m} vs {ref_name} rel_err={rel:.3e}"


def test_cp50s_96_full_icio_parity(tmp_path: pathlib.Path) -> None:
    data_path = DATA_DIR / "icio2026_cp50s_96.bin"
    ds = load_hatalg01(data_path)
    sil = _run_dump(SILICON_BIN, data_path, tmp_path / "sil_cp50.bin")
    c_simd = _run_dump(C_SIMD_BIN, data_path, tmp_path / "csimd_cp50.bin")
    c_exp = _run_dump(C_EXP_BIN, data_path, tmp_path / "cexp_cp50.bin")

    assert sil[0, 1] < 1e-12, f"CP50 residual too large: {sil[0, 1]:.3e}"
    s_mat = sil[0, 2:].reshape(ds.N, 4)
    for ref_name, ref_mat in (
        ("C-O3(NEON-simd)", c_simd[0, 2:].reshape(ds.N, 4)),
        ("C-O3(log-exp)", c_exp[0, 2:].reshape(ds.N, 4)),
    ):
        rel = float(np.max(np.abs(s_mat - ref_mat) / np.maximum(np.abs(ref_mat), 1e-12)))
        assert rel < 1e-13, f"CP50 vs {ref_name} rel_err={rel:.3e}"


def test_dek1s_100_scenario_grid_parity_and_full_monotonicity(tmp_path: pathlib.Path) -> None:
    data_path = DATA_DIR / "icio2026_dek1s_96_grid100.bin"
    ds = load_hatalg01(data_path)
    sil = _run_dump(SILICON_BIN, data_path, tmp_path / "sil_grid.bin")
    cmt = _run_dump(C_MT_BIN, data_path, tmp_path / "cmt_grid.bin")

    assert float(np.max(sil[:, 1])) < 1e-12
    assert float(np.max(cmt[:, 1])) < 1e-12
    s_vals = sil[:, 2:]
    c_vals = cmt[:, 2:]
    rel = float(np.max(np.abs(s_vals - c_vals) / np.maximum(np.abs(c_vals), 1e-12)))
    assert rel < 1e-13, f"100-scenario grid vs C-MT rel_err={rel:.3e}"
    # Verify STRICT step-by-step monotonicity of US welfare across the entire 10%..99% sweep
    usa_idx = int(np.argmax(ds.va))
    usa_w_exp = sil[10:, 2 + usa_idx * 4 + 3]
    assert np.all(np.diff(usa_w_exp) < 0.0), "US welfare loss not strictly monotonic along 10%..99% sweep"


def test_malformed_truncated_nan_and_nonconvergent_inputs_rejected(tmp_path: pathlib.Path) -> None:
    """Verify both ARM64 and C reject truncated/OOB/NaN/non-convergent inputs cleanly (no hangs!)."""
    valid_path = DATA_DIR / "icio2026_dek1s_96.bin"
    valid_bytes = valid_path.read_bytes()
    ds = load_hatalg01(valid_path)

    # 1. Truncated payload (valid header, short file) -> exit code 2
    trunc_path = tmp_path / "truncated.bin"
    trunc_path.write_bytes(valid_bytes[:128])
    for b in (SILICON_BIN, C_POW_BIN, C_EXP_BIN, C_SIMD_BIN):
        p = subprocess.run([str(b), str(trunc_path)], capture_output=True, text=True, timeout=5)
        assert p.returncode == 2, f"{b.name} accepted truncated payload (rc={p.returncode})"

    # 2. Out-of-bounds ref_idx (>= N) -> exit code 2
    bad_ref = bytearray(valid_bytes)
    struct.pack_into("<I", bad_ref, 24, ds.N + 5)
    bad_ref_path = tmp_path / "bad_ref.bin"
    bad_ref_path.write_bytes(bytes(bad_ref))
    for b in (SILICON_BIN, C_POW_BIN, C_SIMD_BIN):
        p = subprocess.run([str(b), str(bad_ref_path)], capture_output=True, text=True, timeout=5)
        assert p.returncode == 2, f"{b.name} accepted OOB ref_idx (rc={p.returncode})"

    # 3. NaN in tau -> MUST NOT report converged! Must exit non-zero (6) cleanly without hanging!
    tau_nan = ds.tau[:1].copy()
    tau_nan[0, 0, 0, 1] = float("nan")
    nan_path = tmp_path / "nan_tau.bin"
    write_hatalg01(
        nan_path,
        theta=ds.theta,
        va=ds.va,
        deficit=ds.deficit,
        alpha=ds.alpha,
        beta=ds.beta,
        gamma=None,
        pi=ds.pi,
        tau_scenarios=tau_nan,
        has_io=False,
        ref_idx=ds.ref_idx,
        max_iter=50,
        tol=1e-12,
        damp=0.25,
    )
    for b in (SILICON_BIN, C_POW_BIN, C_EXP_BIN, C_SIMD_BIN):
        p = subprocess.run([str(b), str(nan_path)], capture_output=True, text=True, timeout=5)
        assert p.returncode == 6, f"{b.name} failed to flag NaN non-convergence (rc={p.returncode})"
        assert "CONVERGED=0" in p.stdout, f"{b.name} missing CONVERGED=0 on NaN:\n{p.stdout}"

    # 4. Iteration cap reached (max_iter = 2 on shocked scenario) -> exit 6, synchronized output
    nonconv_path = tmp_path / "nonconv.bin"
    write_hatalg01(
        nonconv_path,
        theta=ds.theta,
        va=ds.va,
        deficit=ds.deficit,
        alpha=ds.alpha,
        beta=ds.beta,
        gamma=None,
        pi=ds.pi,
        tau_scenarios=ds.tau[1:2],
        has_io=False,
        ref_idx=ds.ref_idx,
        max_iter=2,
        tol=1e-12,
        damp=0.25,
    )
    for b in (SILICON_BIN, C_POW_BIN, C_SIMD_BIN):
        out_f = tmp_path / f"nc_{b.name}.bin"
        p = subprocess.run(
            [str(b), str(nonconv_path), str(out_f)], capture_output=True, text=True, timeout=5
        )
        assert p.returncode == 6, f"{b.name} did not exit 6 on iteration cap (rc={p.returncode})"
        assert "CONVERGED=0" in p.stdout
        # Verify final w and hat_P are synchronized with the reported residual (not 1 iterate ahead)
        arr = np.fromfile(out_f, dtype="<f8").reshape(1, 4 * ds.N + 2)
        w_out = arr[0, 2:].reshape(ds.N, 4)[:, 0]
        p_out = arr[0, 2:].reshape(ds.N, 4)[:, 1]
        v = ds.pi[0] * np.exp(-float(ds.theta[0]) * (np.log(w_out)[None, :] + np.log(ds.tau[1, 0])))
        phi = v.sum(axis=1)
        p_expected = phi ** (-1.0 / float(ds.theta[0]))
        assert float(np.max(np.abs(p_out - p_expected))) < 1e-13
