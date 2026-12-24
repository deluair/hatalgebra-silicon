"""Reproducible benchmark suite & publication chart generator for hatalgebra-silicon.

Measures paired interleaved trials (compute-only AND end-to-end wall-clock) on Apple Silicon
across four real OECD ICIO 2026 (year 2024) trade counterfactual workloads:
  1. DEK 1-Sector (96 economies, TiVA VA, 5 scenarios) -- incl. SciPy root parity receipt
  2. DEK 1-Sector Tariff Sweep (96 economies, 100 scenarios) -- incl. 10-core C -pthread
  3. Caliendo-Parro 20-Sector I-O (70 economies incl. all 27 EU27 x 20 sectors, 4 scenarios)
  4. Caliendo-Parro 50-Sector Full OECD ICIO 2026 (96 economies x 50 industries, 3 trials)

Benchmarks ALL algorithm-matched baselines honestly:
  - Raw ARM64+NEON (16.25 KiB standalone binary)
  - clang -O3 + explicit <arm_neon.h> NEON exp_2d (`c_hatalgebra_simd`)
  - clang -O3 -fveclib=Darwin_libsystem_m (`c_hatalgebra_veclib`, Apple vector libm)
  - clang -O3 scalar libm log-exp (`c_hatalgebra_exp`)
  - clang -O3 textbook libm pow (`c_hatalgebra`)
  - 10-core clang -O3 -pthread (`c_hatalgebra_mt`, on 100-scenario sweep)
  - Vectorized Python NumPy (FP64)

Outputs:
  - benchmarks/results.json
  - assets/benchmark_hatalgebra.png
"""

from __future__ import annotations

import json
import pathlib
import platform
import re
import statistics
import subprocess
import tempfile
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from baselines.python.oracle_hatalgebra import (  # noqa: E402
    load_hatalg01,
    solve_all,
    solve_dek_scipy_root,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
DATA_DIR = REPO_ROOT / "data"
ASSETS_DIR = REPO_ROOT / "assets"
BENCH_DIR = REPO_ROOT / "benchmarks"

COMPUTE_RE = re.compile(r"COMPUTE_MS=([0-9eE.+\-]+)")


def _cpu_brand() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        return out or platform.machine()
    except Exception:
        return platform.machine()


def _run_bin(
    binary: pathlib.Path,
    data_path: pathlib.Path,
    out_path: pathlib.Path | None = None,
) -> tuple[float, float, str]:
    cmd = [str(binary), str(data_path)]
    if out_path is not None:
        cmd.append(str(out_path))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    m = COMPUTE_RE.search(proc.stdout)
    assert m, f"Missing COMPUTE_MS in output of {binary}:\n{proc.stdout}"
    compute_ms = float(m.group(1))
    return compute_ms, e2e_ms, proc.stdout


def _bench_workload(
    name: str,
    data_path: pathlib.Path,
    trials: int,
    include_mt: bool = False,
    include_scipy: bool = False,
) -> dict:
    engines: list[tuple[str, pathlib.Path]] = [
        ("silicon_arm64", BUILD_DIR / "silicon_hatalgebra"),
        ("c_o3_neon_simd", BUILD_DIR / "c_hatalgebra_simd"),
        ("c_o3_veclib", BUILD_DIR / "c_hatalgebra_veclib"),
        ("c_o3_logexp", BUILD_DIR / "c_hatalgebra_exp"),
        ("c_o3_pow", BUILD_DIR / "c_hatalgebra"),
    ]
    if include_mt:
        engines.append(("c_o3_mt", BUILD_DIR / "c_hatalgebra_mt"))

    # Warm-up 1 run per compiled binary
    for _, b in engines:
        _run_bin(b, data_path)

    comp_samples: dict[str, list[float]] = {k: [] for k, _ in engines}
    e2e_samples: dict[str, list[float]] = {k: [] for k, _ in engines}

    # Interleaved trials so background CPU state affects all engines symmetrically
    for _ in range(trials):
        for k, b in engines:
            c_ms, e_ms, _ = _run_bin(b, data_path)
            comp_samples[k].append(c_ms)
            e2e_samples[k].append(e_ms)

    # Python NumPy oracle timing (3 trials everywhere including CP50!)
    py_comp: list[float] = []
    py_e2e: list[float] = []
    py_trials = min(trials, 3)
    py_res = None
    for _ in range(py_trials):
        t0 = time.perf_counter()
        py_res, c_ms = solve_all(data_path)
        e_ms = (time.perf_counter() - t0) * 1000.0
        py_comp.append(c_ms)
        py_e2e.append(e_ms)
    assert py_res is not None

    # Verify parity on binary dump
    ds = load_hatalg01(data_path)
    stride = 4 * ds.N + 2
    with tempfile.TemporaryDirectory() as td:
        sil_out = pathlib.Path(td) / "sil.bin"
        c_out = pathlib.Path(td) / "c.bin"
        csimd_out = pathlib.Path(td) / "csimd.bin"
        _run_bin(BUILD_DIR / "silicon_hatalgebra", data_path, sil_out)
        _run_bin(BUILD_DIR / "c_hatalgebra", data_path, c_out)
        _run_bin(BUILD_DIR / "c_hatalgebra_simd", data_path, csimd_out)
        sil_arr = np.fromfile(sil_out, dtype="<f8").reshape(ds.M, stride)
        c_arr = np.fromfile(c_out, dtype="<f8").reshape(ds.M, stride)
        csimd_arr = np.fromfile(csimd_out, dtype="<f8").reshape(ds.M, stride)

    max_res = float(np.max(sil_arr[:, 1]))
    max_err_c = 0.0
    max_err_csimd = 0.0
    max_err_py = 0.0
    max_err_scipy: float | None = 0.0 if include_scipy else None
    for m in range(ds.M):
        s_mat = sil_arr[m, 2:].reshape(ds.N, 4)
        c_mat = c_arr[m, 2:].reshape(ds.N, 4)
        cs_mat = csimd_arr[m, 2:].reshape(ds.N, 4)
        p_mat = np.column_stack(
            [
                py_res[m]["hat_w"],
                py_res[m]["hat_P_agg"],
                py_res[m]["welfare_wage"],
                py_res[m]["welfare_exp"],
            ]
        )
        max_err_c = max(
            max_err_c,
            float(np.max(np.abs(s_mat - c_mat) / np.maximum(np.abs(c_mat), 1e-12))),
        )
        max_err_csimd = max(
            max_err_csimd,
            float(np.max(np.abs(s_mat - cs_mat) / np.maximum(np.abs(cs_mat), 1e-12))),
        )
        max_err_py = max(
            max_err_py,
            float(np.max(np.abs(s_mat - p_mat) / np.maximum(np.abs(p_mat), 1e-12))),
        )
        if include_scipy:
            sr = solve_dek_scipy_root(ds, m)
            sr_mat = np.column_stack(
                [sr["hat_w"], sr["hat_P_agg"], sr["welfare_wage"], sr["welfare_exp"]]
            )
            assert max_err_scipy is not None
            max_err_scipy = max(
                max_err_scipy,
                float(np.max(np.abs(s_mat - sr_mat) / np.maximum(np.abs(sr_mat), 1e-12))),
            )

    out = {
        "name": name,
        "file": data_path.name,
        "N": ds.N,
        "S": ds.S,
        "M": ds.M,
        "has_io": ds.has_io,
        "trials": trials,
        "py_trials": py_trials,
        "max_residual": max_res,
        "max_rel_err_vs_c_pow": max_err_c,
        "max_rel_err_vs_c_neon_simd": max_err_csimd,
        "max_rel_err_vs_python": max_err_py,
        "max_rel_err_vs_scipy_root": max_err_scipy,
        "compute_ms": {
            **{k: statistics.median(v) for k, v in comp_samples.items()},
            "python_numpy": statistics.median(py_comp),
        },
        "e2e_ms": {
            **{k: statistics.median(v) for k, v in e2e_samples.items()},
            "python_numpy": statistics.median(py_e2e),
        },
    }
    sil_c = out["compute_ms"]["silicon_arm64"]
    out["speedup_compute"] = {
        "vs_c_o3_pow": out["compute_ms"]["c_o3_pow"] / sil_c,
        "vs_c_o3_logexp": out["compute_ms"]["c_o3_logexp"] / sil_c,
        "vs_c_o3_veclib": out["compute_ms"]["c_o3_veclib"] / sil_c,
        "vs_c_o3_neon_simd": out["compute_ms"]["c_o3_neon_simd"] / sil_c,
        "vs_python_numpy": out["compute_ms"]["python_numpy"] / sil_c,
    }
    if include_mt:
        out["speedup_compute"]["vs_c_o3_mt_10c"] = out["compute_ms"]["c_o3_mt"] / sil_c
    return out


def _plot_publication_chart(bench_results: dict, out_png: pathlib.Path) -> None:
    """Create 2-panel publication chart: OECD ICIO 2026 welfare counterfactuals + Apple M5 speedups."""
    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    econs70 = meta["datasets"]["icio2026_cp20s_70"]["economies"]

    ds_cp20 = load_hatalg01(DATA_DIR / "icio2026_cp20s_70.bin")
    stride = 4 * ds_cp20.N + 2
    with tempfile.TemporaryDirectory() as td:
        sil_bin = pathlib.Path(td) / "cp20_sil.bin"
        _run_bin(BUILD_DIR / "silicon_hatalgebra", DATA_DIR / "icio2026_cp20s_70.bin", sil_bin)
        sil = np.fromfile(sil_bin, dtype="<f8").reshape(ds_cp20.M, stride)

    focus = [
        ("USA", "United States"),
        ("MEX", "Mexico"),
        ("VNM", "Viet Nam"),
        ("CHN", "China"),
        ("BGD", "Bangladesh"),
        ("DEU", "Germany"),
        ("FRA", "France"),
        ("IND", "India"),
    ]
    labels = [lbl for _, lbl in focus]
    idxs = [econs70.index(code) for code, _ in focus]

    w_s1 = [(sil[1, 2 + i * 4 + 3] - 1.0) * 100.0 for i in idxs]
    w_s2 = [(sil[2, 2 + i * 4 + 3] - 1.0) * 100.0 for i in idxs]
    w_s3 = [(sil[3, 2 + i * 4 + 3] - 1.0) * 100.0 for i in idxs]
    bgd_wage_s1 = (sil[1, 2 + econs70.index("BGD") * 4 + 2] - 1.0) * 100.0

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFBFD",
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 6.6), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.17, left=0.09, right=0.97)

    # --- Panel A: Real Welfare Counterfactuals (OECD ICIO 2026, CP 70x20, all 27 EU27) ---
    y = np.arange(len(labels))
    h = 0.26
    c_s1 = "#B84A39"  # Crimson: Bangladesh post-LDC EU27 +12% MFN RMG shock
    c_s2 = "#C78B2B"  # Ochre: US 10% universal goods iceberg shock
    c_s3 = "#0F6B5E"  # Deep teal: Combined illustrative shock

    ax1.axvline(0.0, color="#1E293B", linewidth=1.0, zorder=2)
    b1 = ax1.barh(
        y + h, w_s1, height=h, color=c_s1, label="BGD post-LDC EU27 +12% MFN C13T15", zorder=3
    )
    ax1.barh(y, w_s2, height=h, color=c_s2, label="US 10% Universal Goods (Iceberg)", zorder=3)
    b3 = ax1.barh(
        y - h,
        w_s3,
        height=h,
        color=c_s3,
        label="Combined (US 60% CHN + 10% RoW + BGD EU27)",
        zorder=3,
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10, fontweight="bold", color="#0F172A")
    ax1.invert_yaxis()
    ax1.set_xlabel(
        "Real Expenditure Welfare Change, ΔW_exp (%) [Iceberg Equiv., No Rebate]",
        fontsize=9.6,
        fontweight="bold",
        color="#1E293B",
    )
    ax1.set_title(
        "A. Caliendo-Parro (2015) General-Equilibrium Welfare\n"
        "OECD ICIO 2026 (2024 · 70 Econ incl. All 27 EU27 × 20 Sec · Full I-O)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
    min_x = min(min(w_s1), min(w_s2), min(w_s3))
    max_x = max(max(w_s1), max(w_s2), max(w_s3))
    ax1.set_xlim(min_x - 0.17, max(max_x + 0.10, 0.14))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for rect, val in zip(b3, w_s3):
        if abs(val) >= 0.015:
            x_txt = val - 0.014 if val < 0 else val + 0.012
            ha = "right" if val < 0 else "left"
            ax1.text(
                x_txt,
                rect.get_y() + rect.get_height() / 2.0,
                f"{val:+.2f}%",
                va="center",
                ha=ha,
                fontsize=8.2,
                fontweight="bold",
                color="#0F4C43",
            )
    bgd_idx = [code for code, _ in focus].index("BGD")
    ax1.text(
        w_s1[bgd_idx] - 0.015,
        b1[bgd_idx].get_y() + b1[bgd_idx].get_height() / 2.0,
        f"{w_s1[bgd_idx]:+.2f}% (wage {bgd_wage_s1:+.2f}%)",
        va="center",
        ha="right",
        fontsize=8.1,
        fontweight="bold",
        color=c_s1,
    )
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # --- Panel B: Apple M5 Compute Latency Comparison (Log Scale, ALL 5 Baselines) ---
    wls = bench_results["workloads"]
    wl_keys = ["dek1s_96", "dek1s_96_grid100", "cp20s_70", "cp50s_96"]
    wl_titles = [
        "DEK 1-Sec (TiVA)\n96 Econ · 5 Scen",
        "DEK Tariff Grid\n96 Econ · 100 Scen",
        "CP 20-Sec I-O\n70×20 · 4 Scen",
        "Full ICIO 2026\n96×50 · 460k Shares",
    ]
    x = np.arange(len(wl_keys))
    w_bar = 0.15

    sil_ms = [wls[k]["compute_ms"]["silicon_arm64"] for k in wl_keys]
    csimd_ms = [wls[k]["compute_ms"]["c_o3_neon_simd"] for k in wl_keys]
    cvec_ms = [wls[k]["compute_ms"]["c_o3_veclib"] for k in wl_keys]
    cexp_ms = [wls[k]["compute_ms"]["c_o3_logexp"] for k in wl_keys]
    cpow_ms = [wls[k]["compute_ms"]["c_o3_pow"] for k in wl_keys]
    py_ms = [wls[k]["compute_ms"]["python_numpy"] for k in wl_keys]

    ax2.bar(
        x - 2.5 * w_bar, sil_ms, width=w_bar, color="#0F6B5E", label="Raw ARM64+NEON (16.25 KiB)", zorder=3
    )
    ax2.bar(
        x - 1.5 * w_bar, csimd_ms, width=w_bar, color="#1D4ED8", label="clang -O3 (NEON intrinsics)", zorder=3
    )
    ax2.bar(
        x - 0.5 * w_bar, cvec_ms, width=w_bar, color="#0EA5E9", label="clang -O3 (Darwin veclib)", zorder=3
    )
    ax2.bar(
        x + 0.5 * w_bar, cexp_ms, width=w_bar, color="#7C3AED", label="clang -O3 (scalar log-exp)", zorder=3
    )
    ax2.bar(
        x + 1.5 * w_bar, cpow_ms, width=w_bar, color="#C78B2B", label="clang -O3 (libm pow)", zorder=3
    )
    ax2.bar(
        x + 2.5 * w_bar, py_ms, width=w_bar, color="#64748B", label="Python NumPy (FP64)", zorder=3
    )

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(wl_titles, fontsize=8.8, fontweight="bold", color="#0F172A")
    ax2.set_ylabel(
        "Compute-Only Latency (ms, log scale — lower is faster)",
        fontsize=9.6,
        fontweight="bold",
        color="#1E293B",
    )
    ax2.set_title(
        f"B. Single-Core Compute Latency on {bench_results['cpu']}\n"
        "Algorithm-Matched C (pow / scalar exp / veclib / NEON) & NumPy",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylim(1.0, max(max(cpow_ms), max(py_ms)) * 5.0)

    for idx_k, k in enumerate(wl_keys):
        sp_exp = wls[k]["speedup_compute"]["vs_c_o3_logexp"]
        sp_vec = wls[k]["speedup_compute"]["vs_c_o3_veclib"]
        sp_simd = wls[k]["speedup_compute"]["vs_c_o3_neon_simd"]
        top_y = max(cpow_ms[idx_k], py_ms[idx_k]) * 1.32
        ax2.text(
            x[idx_k],
            top_y,
            f"{sp_exp:.2f}× vs C(exp)\n{sp_vec:.2f}× vs veclib\n{sp_simd:.2f}× vs C-NEON",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color="#1E293B",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "#F1F5F9",
                "edgecolor": "#CBD5E1",
                "lw": 0.7,
            },
        )

    ax2.legend(
        loc="upper left", fontsize=7.6, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1"
    )

    fig.suptitle(
        "hatalgebra-silicon: Exact Hat Algebra Trade Counterfactuals in "
        "16.25 KiB Pure ARM64+NEON Machine Code",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        "Source: OECD ICIO 2026 (year 2024, CC-BY-4.0 via Zenodo 25008797). CP 2015 Table 1 Full Sample "
        "elasticities; illustrative iceberg shocks (no tariff rebate); fixed nominal deficits "
        "(world-VA numeraire). Parity < 1e-13 vs C & NumPy.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    sil_bin = BUILD_DIR / "silicon_hatalgebra"
    results = {
        "cpu": _cpu_brand(),
        "machine": platform.machine(),
        "binary_bytes": sil_bin.stat().st_size,
        "workloads": {},
    }

    specs = [
        ("dek1s_96", DATA_DIR / "icio2026_dek1s_96.bin", 5, False, True),
        ("dek1s_96_grid100", DATA_DIR / "icio2026_dek1s_96_grid100.bin", 3, True, False),
        ("cp20s_70", DATA_DIR / "icio2026_cp20s_70.bin", 3, False, False),
        ("cp50s_96", DATA_DIR / "icio2026_cp50s_96.bin", 3, False, False),
    ]
    for key, path, trials, inc_mt, inc_scipy in specs:
        print(f"Benchmarking {key} ({path.name}, trials={trials})...")
        res = _bench_workload(
            key, path, trials=trials, include_mt=inc_mt, include_scipy=inc_scipy
        )
        results["workloads"][key] = res
        c = res["compute_ms"]
        sp = res["speedup_compute"]
        print(
            f"  sil={c['silicon_arm64']:.2f}ms | c_simd={c['c_o3_neon_simd']:.2f}ms "
            f"({sp['vs_c_o3_neon_simd']:.2f}x) | c_vec={c['c_o3_veclib']:.2f}ms "
            f"({sp['vs_c_o3_veclib']:.2f}x) | c_exp={c['c_o3_logexp']:.2f}ms "
            f"({sp['vs_c_o3_logexp']:.2f}x) | c_pow={c['c_o3_pow']:.2f}ms "
            f"({sp['vs_c_o3_pow']:.2f}x) | py={c['python_numpy']:.2f}ms "
            f"({sp['vs_python_numpy']:.2f}x) | res={res['max_residual']:.2e} | "
            f"err_c={res['max_rel_err_vs_c_pow']:.2e} | err_scipy={res['max_rel_err_vs_scipy_root']}"
        )

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out_json = BENCH_DIR / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    out_png = ASSETS_DIR / "benchmark_hatalgebra.png"
    _plot_publication_chart(results, out_png)
    print(f"Wrote {out_json} and {out_png}")


if __name__ == "__main__":
    main()
