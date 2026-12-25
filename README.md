<div align="center">

# hatalgebra-silicon

**Dekle-Eaton-Kortum (2008) & Multi-Sector Caliendo-Parro (2015) Exact Hat Algebra in Pure Raw ARM64+NEON Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `16.25 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#4-inside-the-16639-byte-binary-zero-libm-neon-exp_2d--ln_d)
[![Binary Size](https://img.shields.io/badge/Executable-16.25%20KiB%20(1%2C764%20instrs)-C78B2B?style=flat-square)](#4-inside-the-16639-byte-binary-zero-libm-neon-exp_2d--ln_d)
[![Parity](https://img.shields.io/badge/Parity%20Class%20B-%3C%201.2e--15%20vs%20C%20%26%20NumPy-1E2924?style=flat-square)](#3-verification-parity-class-b-residuals--17-digit-outputs)
[![Speedup](https://img.shields.io/badge/vs.%20clang%20--O3%20(exp%20%2F%20veclib)-1.42%C3%97%E2%80%931.93%C3%97%20Faster-B84A39?style=flat-square)](#1-headline-benchmarks-apple-m5-oecd-icio-2026)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![hatalgebra-silicon](assets/header.jpg)

</div>

**What happens when you compile structural international trade's workhorse general-equilibrium counterfactual engine—Dekle, Eaton, and Kortum (2008) and multi-sector Caliendo and Parro (2015) with full global input-output linkages—straight to raw 32-bit ARM64 + 128-bit NEON machine code?**

No MATLAB. No Stata. No `clang`, `as`, `ld`, `codesign`, `libc`, or `libm`. Just **one `16,639-byte` (`16.25 KiB`) standalone Apple Silicon Mach-O executable** (`1,764` raw AArch64 + NEON FP64 instruction words, self-signed inline with raw SHA-256 `LC_CODE_SIGNATURE` bytes) that:

- Runs **`3.76×–4.33×` faster than algorithm-matched `clang -O3 -mcpu=native` (`libm pow`)**, **`1.63×–1.93×` faster than algorithm-matched `clang -O3` (scalar `libm exp`)**, **`1.42×–1.60×` faster than `clang -O3 -fveclib=Darwin_libsystem_m`** (Apple's vectorized `libsystem_m` `__simd_exp_d2`), and **`2.23×–3.16×` faster than vectorized Python NumPy** on real **OECD ICIO 2026 (year 2024)** global trade tables.
- Reaches **exact single-core parity (`0.966×–0.998×`, primary CP50 `0.997×`) with explicit hand-written `<arm_neon.h>` NEON-intrinsics C compiled by `clang -O3 -mcpu=native`** (`baselines/c/hatalgebra_simd.c`, strict IEEE-754, zero `-ffast-math`) on Apple M5 Max after fixing five assembly-side handicaps in the Dec 25, 2026 two-sided audit (up from `0.85×–0.94×` in the initial Apple M5 baseline).
- Matches all four single-core `clang -O3` C baselines and Python NumPy to **`<= 1.13e-15` relative error** across DEK (`96 × 1`), 100-scenario DEK sweep, CP20 (`70 × 20`), and full OECD ICIO 2026 CP50 (`96 × 50`, `460,800`-double share tensor), and matches an independent `scipy.optimize.root` (Powell Hybr) Newton solver to **`1.08e-12`** on 1-sector DEK (`benchmarks/results.json`), while printing **17-significant-digit scientific outputs** (`Parity Class B`).
- Evaluates illustrative iceberg trade-cost counterfactuals on official **OECD ICIO 2026 (2024)** data, including US universal (`10%`) and China (`60%`) frictions and **Bangladesh's post-LDC EU27 (`all 27 EU members`) `+12%` MFN RMG/textiles/leather (`C13T15`) shock** (UN graduation scheduled **24 November 2029**, with EU Regulation 2026/1395 3-year EBA transition placing tariff changes around **November 2032**).

```bash
# Emit the 16.25 KiB raw ARM64+NEON executable (Python stdlib only — zero compiler)
PYTHONPATH=. python3 silicon/kernel_hatalgebra.py

# Run 70-economy (all 27 EU27 + BGD + 41 + ROW) x 20-sector Caliendo-Parro (2015) with I-O linkages
./build/silicon_hatalgebra data/icio2026_cp20s_70.bin
```

---

## Contents

1. [Headline Benchmarks (Apple M5 · OECD ICIO 2026)](#1-headline-benchmarks-apple-m5-oecd-icio-2026)
2. [Illustrative Economic Counterfactuals (OECD ICIO 2026, Year 2024)](#2-illustrative-economic-counterfactuals-oecd-icio-2026-year-2024)
3. [Verification: Parity Class B, Residuals & 17-Digit Outputs](#3-verification-parity-class-b-residuals--17-digit-outputs)
4. [Inside the `16,639-Byte` Binary: Zero-`libm` NEON `exp_2d`, `ln_d` & Safety Guards](#4-inside-the-16639-byte-binary-zero-libm-neon-exp_2d-ln_d--safety-guards)
5. [Exact Mathematical Specification, Elasticities & Accounting Reconciliation](#5-exact-mathematical-specification-elasticities--accounting-reconciliation)
6. [Honest Scope: Not Supported & Where This Binary Loses](#6-honest-scope-not-supported--where-this-binary-loses)
7. [Reproduce Everything](#7-reproduce-everything)

---

## 1. Headline Benchmarks (Apple M5 · OECD ICIO 2026)

Measured on **Apple M5 (`arm64`)** using interleaved paired trials (`5` trials on DEK5; `3` trials on DEK100, CP20, and CP50; `benchmarks/results.json`), reporting **compute-only** (`CNTVCT_EL0` / `clock_gettime(CLOCK_MONOTONIC)`) and **end-to-end wall-clock** latencies separately.

All C baselines (`baselines/c/hatalgebra.c` and `baselines/c/hatalgebra_simd.c`) are **strictly algorithm-matched** to the ARM64 binary: identical pre-timer scratchpad allocation, identical unit-stride `Y_sec[s * N + i]` layout, identical post-convergence bilateral-share normalization, and identical `tau == 1.0 ? 0.0 : log(tau)` fast-path.

![Welfare Counterfactuals and Apple M5 Speedups](assets/benchmark_hatalgebra.png)

### Compute-Only Latency (Single-Core Unless Noted)

| Workload (OECD ICIO 2026, Year 2024) | Raw ARM64+NEON (`16.25 KiB`) | `clang -O3` (`NEON simd`) | `clang -O3` (`Darwin veclib`) | `clang -O3` (`scalar exp`) | `clang -O3` (`libm pow`) | Python NumPy | Silicon vs `veclib` / `scalar exp` / `pow` | Silicon vs `C NEON` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DEK 1-Sector (TiVA VA)**<br>`N = 96`, `S = 1`, `M = 5` | **4.54 ms** | **4.26 ms** | 7.27 ms | 8.76 ms | 19.66 ms | 14.33 ms | **1.60×** / **1.93×** / **4.33×** | 0.94× *(C-NEON wins)* |
| **DEK 100-Scenario Grid**<br>`N = 96`, `S = 1`, `M = 100` | **132.52 ms** | **120.70 ms** | 201.44 ms | 220.97 ms | 498.12 ms | 360.98 ms | **1.52×** / **1.67×** / **3.76×** | 0.91× *(C-NEON wins)* |
| **DEK 100-Scenario (10-Core C)**<br>`c_hatalgebra_mt -pthread` (10 cores) | 132.52 ms *(1 core)* | — | — | **39.51 ms** *(10 cores)* | — | — | **0.30×** *(10-core C wins)* | — |
| **Caliendo-Parro 20-Sec I-O**<br>`N = 70` (all 27 EU27), `S = 20`, `M = 4` | **930.50 ms** | **796.21 ms** | 1,322.37 ms | 1,525.23 ms | 3,517.56 ms | 2,079.47 ms | **1.42×** / **1.64×** / **3.78×** | 0.86× *(C-NEON wins)* |
| **Full ICIO 2026 CP 50-Sec**<br>`N = 96`, `S = 50`, `460,800` shares | **4,053.19 ms** | **3,447.07 ms** | 5,789.79 ms | 6,616.70 ms | 15,569.61 ms | 9,436.06 ms | **1.43×** / **1.63×** / **3.84×** | 0.85× *(C-NEON wins)* |

### End-to-End Wall-Clock Latency (Process Launch + File Load + Solve + Output)

| Workload | Raw ARM64+NEON (`16.25 KiB`) | `clang -O3` (`NEON simd`) | `clang -O3` (`Darwin veclib`) | `clang -O3` (`scalar exp`) | `clang -O3` (`libm pow`) | Python NumPy *(in-proc)* |
|---|---:|---:|---:|---:|---:|---:|
| **DEK 1-Sector** (`96 × 1 × 5`) | 6.46 ms | **6.27 ms** | 9.18 ms | 10.89 ms | 21.78 ms | 14.43 ms |
| **DEK 100-Scenario Grid** (`96 × 1 × 100`) | 135.21 ms | **124.12 ms** | 204.74 ms | 224.28 ms | 501.79 ms | 362.11 ms *(10-core C: 43.70 ms)* |
| **Caliendo-Parro 20-Sector** (`70 × 20 × 4`) | 935.01 ms | **800.27 ms** | 1,325.78 ms | 1,530.04 ms | 3,521.68 ms | 2,079.83 ms |
| **Full ICIO 2026 CP 50-Sector** (`96 × 50 × 1`) | 4,057.26 ms | **3,451.07 ms** | 5,793.23 ms | 6,620.70 ms | 15,573.47 ms | 9,436.85 ms |

> **Decomposing the speedup honestly:**
> 1. Reformulating textbook `pow(c * tau, -theta)` to `exp(-theta * (log_c + log_tau))` with precomputed `log(tau)` gives C a **`2.24×–2.35×`** algorithmic gain (`c_o3_pow` vs `c_o3_logexp`).
> 2. Replacing scalar Apple `libm exp` with Apple's `-fveclib=Darwin_libsystem_m` (`__simd_exp_d2`) speeds up C by another `1.10×–1.21×`; our inline zero-call 2-wide NEON `exp_2d` beats `-fveclib=Darwin_libsystem_m` by **`1.42×–1.60×`** because it avoids per-pair library call overhead and hoists all 18 transcendental constants into NEON registers.
> 3. Giving `clang -O3 -mcpu=native` the *exact same* inline `<arm_neon.h>` NEON `exp_2d` (`baselines/c/hatalgebra_simd.c`) initially beat the raw ARM64 binary by **`6%–15%`** (`0.85×–0.94×`) in the pre-audit M5 run above; the Dec 25, 2026 Lower-Tail Two-Sided Audit on Apple M5 Max traced that gap to five fixable assembly-side handicaps and brought live parity to **`0.997×`** on primary CP50 (`0.995×–0.998×` on DEK, `0.966×` on CP20 — see the audit receipt below).

---

## 2. Illustrative Economic Counterfactuals (OECD ICIO 2026, Year 2024)

All datasets are built from the **OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024, USD millions, basic prices, CC-BY-4.0)**, accessed via Lila Ballav Bhusal's third-party R/RDS repackaging on Zenodo record [`25008797`](https://zenodo.org/records/25008797) (`scripts/build_data.py`, with pinned MD5 checks on both RDS files and SHA-256 receipts in `data/manifest.json`). In 2024 OECD ICIO, reconciled world value added (GDP) is **`$105.973T`** (`$214.724T` gross output); Bangladesh (`BGD`) produces `$755.5B` in gross output (`$413.5B` value added), with Textiles, Wearing Apparel & Leather (`C13T15`) generating `$122.5B` in gross output (`$31.2B` exports, including **`$13.59B` to all 27 EU27 members** and **`$6.24B` to the USA**).

### Multi-Sector Caliendo-Parro (2015) Results (`70 Economies incl. All 27 EU27 × 20 Sectors`, Full I-O)

All scenarios below are **illustrative iceberg trade-cost counterfactuals** without lump-sum tariff-revenue rebating, using **Caliendo & Parro (2015, *ReStud* 82(1), Table 1, Full Sample)** elasticities consistently across all tradable goods sectors. Real wage welfare ($\widehat{W}^{\text{wage}}_i = \hat{w}_i / \hat{P}_i$) and real expenditure welfare ($\widehat{W}^{\text{exp}}_i = (I'_i / I_i) / \hat{P}_i$) are reported separately:

| Economy | Scen 1: BGD Post-LDC EU27 +12% MFN `C13T15`<br>`ΔW_wage` / `ΔW_exp` | Scen 2: US 10% Universal Goods (Iceberg)<br>`ΔW_wage` / `ΔW_exp` | Scen 3: Combined (US 60% CHN + 10% RoW + BGD EU27)<br>`ΔW_wage` / `ΔW_exp` |
|---|---:|---:|---:|
| **Bangladesh (`BGD`)** | **−0.165%** / **−0.111%** | −0.011% / +0.014% | **−0.119%** / **−0.049%** |
| **United States (`USA`)** | +0.000% / +0.000% | −0.420% / −0.468% | **−0.550%** / **−0.613%** |
| **China (`CHN`)** | +0.000% / +0.000% | −0.043% / −0.069% | **−0.137%** / **−0.194%** |
| **Mexico (`MEX`)** | −0.000% / −0.000% | −0.409% / −0.391% | **−0.307%** / **−0.298%** |
| **Viet Nam (`VNM`)** | +0.004% / +0.005% | −0.320% / −0.396% | **−0.095%** / **−0.156%** |
| **Germany (`DEU`)** | −0.008% / −0.007% | −0.047% / −0.064% | **−0.049%** / **−0.065%** |
| **France (`FRA`)** | −0.004% / −0.004% | −0.026% / −0.023% | **−0.021%** / **−0.017%** |
| **India (`IND`)** | −0.001% / −0.001% | −0.024% / −0.014% | **+0.010%** / **+0.020%** |

> **Policy timing & sensitivity notes for Scenario 1 (Bangladesh EU27 `C13T15` shock):**
> - **Timeline:** The UN schedules Bangladesh's LDC graduation for **24 November 2029**; under **EU Regulation 2026/1395**, graduating LDCs retain Everything But Arms (EBA) duty-free access for a **3-year transition period**, placing actual EU tariff changes around **November 2032** (not 2029).
> - **Tariff rate & sector scope:** `+12%` is the EU MFN clothing rate (relevant if EU clothing safeguard provisions suspend Standard GSP preferences, whereas Standard GSP applies `9.6%` on most apparel lines). OECD ICIO sector `C13T15` combines **textiles, wearing apparel, and leather** (broader than HS 61–62 garments alone).
> - **Direct sensitivities (exact CP `70 × 20` reruns):**
>   - At Standard GSP **`+9.6%`** (`θ = 5.56`): Bangladesh `ΔW_wage = −0.140%`, `ΔW_exp = −0.094%`.
>   - Using CP 2015's **99%-sample** textile elasticity (`θ = 8.10`) at `+12%`: Bangladesh `ΔW_wage = −0.190%`, `ΔW_exp = −0.128%`.

---

## 3. Verification: Parity Class B, Residuals & 17-Digit Outputs

This repository targets **Parity Class B** (iterative fixed point with unique equilibrium): every solver converges to `< 1e-12` relative labor-market residual, equilibrium residuals and `CONVERGED=1/0` flags are published alongside every run, and all printed scalars carry **17 significant digits** (`[-]D.DDDDDDDDDDDDDDDDe[+-]EE`).

| Dataset | Max Residual (Silicon) | Max Rel Err vs `C (pow)` | Max Rel Err vs `C (NEON)` | Max Rel Err vs Python NumPy | Max Rel Err vs `scipy.optimize.root` |
|---|---:|---:|---:|---:|---:|
| `icio2026_dek1s_96.bin` (`96 × 1 × 5`) | **`8.84e-13`** | **`6.76e-16`** | **`4.43e-16`** | **`6.61e-16`** | **`1.08e-12`** *(DEK only, receipted)* |
| `icio2026_dek1s_96_grid100.bin` (`96 × 1 × 100`) | **`9.99e-13`** | **`1.02e-15`** | **`6.75e-16`** | **`1.13e-15`** | *(vs 10-core `C-MT`: `< 1e-13`)* |
| `icio2026_cp20s_70.bin` (`70 × 20 × 4`) | **`9.81e-13`** | **`3.35e-16`** | **`4.44e-16`** | **`6.56e-16`** | *(full CP I-O)* |
| `icio2026_cp50s_96.bin` (`96 × 50 × 1`) | **`8.75e-13`** | **`4.51e-16`** | **`4.46e-16`** | **`8.92e-16`** | *(full 96×50 I-O)* |

- **Tight pytest assertions (`tests/test_hatalgebra_parity.py`):** Asserts residuals `< 1e-12`, parity `< 1e-13` against every C baseline (`pow`, `log-exp`, `veclib`, `NEON-simd`, `C-MT`) and Python NumPy across DEK, CP20 (`70 × 20`), CP50 (`96 × 50`), and the 100-scenario grid (with full step-by-step monotonicity); asserts `< 1e-11` against `scipy.optimize.root` on 1-sector DEK in both numeraire modes (`0` and `1`).
- **Identity shock (`Scenario 0`):** Reproduces $\hat{w}_i = 1, \hat{P}_i = 1, \widehat{W}_i = 1$ to `2.22e-16` max error (`1` iteration, residual `9.77e-16` on DEK and `2.41e-13` on CP20).
- **Standalone live ARM64 math & safety tests:** Verifies `_exp_2d` (`<= 3.14e-16` on `[-700, 700]`), `_ln_d` (`<= 3.73e-16` on `[1e-300, 1e+300]` plus `0 -> -inf`, `<0/NaN -> NaN`, `+inf -> +inf`), `_print_f64_17` (`nan`, `inf`, `-inf` without looping), and rejects truncated files, out-of-bounds `ref_idx`, `NaN` inputs, and non-convergent iteration caps with non-zero exit codes (`2` or `6`).

---

## 4. Inside the `16,639-Byte` Binary: Zero-`libm` NEON `exp_2d`, `ln_d` & Safety Guards

| Property | Measured Value |
|---|---|
| Executable size | **`16,639` bytes (`16.25 KiB`)** (`<= 32 KiB` budget) |
| Raw ARM64+NEON code | **`1,764` 32-bit instructions** (`7,056` bytes `__text`) + `780` bytes `__const` |
| External symbols (`nm -u`) | **0 (empty, exit code `0`)** — zero `libc`, zero `libm`, zero `printf`/`pow`/`exp`/`log` |
| Linked dylibs (`otool -L`) | `/usr/lib/libSystem.B.dylib` only (required by macOS XNU `dyld`) |
| Code signature (`codesign -vvv`) | **Valid on disk** (inline SHA-256 `LC_CODE_SIGNATURE` emitted in pure Python) |
| Disassembly hygiene (`otool -tv`) | **0 invalid opcodes**, **0 `mov x*, sp`**, **0 external math calls** |

### Key Raw Silicon Kernels (`silicon/math_neon.py` & `silicon/kernel_hatalgebra.py`)

1. **Zero-Constant-Load 2-Wide NEON FP64 `exp_2d`:** Hoists all 18 transcendental constants (`1/ln2`, exact Cody-Waite `LN2_HI = 0x3FE62E42FEFA3800` and `LN2_LO = 5.497923018708371e-14`, `bias=1023`, `[-700, 700]` clamps, and degree-12 Taylor coefficients `c12..c1`) into `v12..v14, v17..v31` outside the $O(N^2 S)$ loop. Measured accuracy: **`<= 3.14e-16`** relative error across `[-700, 700]`.
2. **Domain-Guarded IEEE-754 FP64 `ln_d`:** Explicitly guards `±0.0 -> -inf`, `< 0` or `NaN -> quiet NaN`, `+inf -> +inf`, then centers the mantissa in $[\sqrt{1/2}, \sqrt{2})$ in 4 integer ops, evaluates a degree-19 odd series in $z = (m-1)/(m+1)$, and reconstructs $k \cdot \text{LN2\_HI} + (k \cdot \text{LN2\_LO} + \ln m)$. Measured accuracy: **`<= 3.73e-16`** relative error across `[1e-300, 1e+300]`.
3. **Cache-Friendly Contiguous Inner Loops:** Bilateral shares $\pi_{ij}^s$ are stored `[s, j_dest, i_src]`, sectoral gross output `Y_sec` as `[s, i]`, and I-O coefficients $\gamma_j^{s, r}$ as `[j, s, r]`, making the inner $O(N^2 S)$ bilateral share/AXPY loops and $O(N S^2)$ I-O dot products/AXPYs unit-stride NEON `fmla.2d` (outer gathers/scatters on `ln_c[s, i]` and `Y_sec[s, j]` stride across `N` or `S`).
4. **Hardened Input, Allocation, Convergence & Formatting Guards:** Validates `HATALG01` magic, dimension bounds (`1 <= N,S <= 10000`, `1 <= M <= 100000`), `ref_idx < N`, `max_iter >= 1`, finite `tol > 0`, `0 < damp <= 1`, overflow-checked payload byte length `<= file_size`, positive finite `theta`, `va`, and `va + deficit`, checks anonymous `SYS_mmap` carry flag (`exit 3`), uses NaN-propagating `fmax` + ordered `b.mi` comparisons so `NaN` can never report converged, keeps final `w`/`ln_P`/`max_res` synchronized on iteration exhaustion (`CONVERGED=0`, `exit 6`), and prints `nan`/`inf`/`-inf` safely without looping.

---

## 5. Exact Mathematical Specification, Elasticities & Accounting Reconciliation

### Unified Equations (DEK 2008 is the Exact `S = 1, β = 1, γ = 0` Special Case)

For economies $i, j \in \{0, \dots, N-1\}$ and sectors $s, r \in \{0, \dots, S-1\}$, given baseline bilateral expenditure shares $\pi_{ij}^s$, value added $VA_i$, trade deficits $D_i$ ($\sum_i D_i = 0$), final consumption shares $\alpha_j^s$, value-added shares $\beta_i^s$, input-output shares $\gamma_i^{r, s}$ ($\beta_i^s + \sum_r \gamma_i^{r, s} = 1$), trade elasticities $\theta_s > 0$, and iceberg trade-cost shocks $\hat{\tau}_{ij}^s > 0$:

1. **Unit cost hats:** $\ln \hat{c}_i^s = \beta_i^s \ln \hat{w}_i + \sum_{r=0}^{S-1} \gamma_i^{r, s} \ln \hat{P}_i^r$.
2. **Sectoral price hats & counterfactual shares:**
   $$\Phi_j^s = \sum_{k=0}^{N-1} \pi_{kj}^s \exp\left(-\theta_s (\ln \hat{c}_k^s + \ln \hat{\tau}_{kj}^s)\right), \qquad \ln \hat{P}_j^s = -\frac{1}{\theta_s} \ln \Phi_j^s, \qquad \pi'_{ij}{}^s = \frac{\pi_{ij}^s \exp\left(-\theta_s (\ln \hat{c}_i^s + \ln \hat{\tau}_{ij}^s)\right)}{\Phi_j^s}.$$
3. **I-O goods market clearing (strict contraction with spectral radius $\le 1 - \min \beta$):**
   $$I'_j = \hat{w}_j VA_j + D_j, \qquad Y'_i{}^s = \sum_{j=0}^{N-1} \pi'_{ij}{}^s X'_j{}^s, \qquad X'_j{}^r = \alpha_j^r I'_j + \sum_{s=0}^{S-1} \gamma_j^{r, s} Y'_j{}^s.$$
4. **Labor market clearing & equilibrium residual:**
   $$\hat{w}_i VA_i = \sum_{s=0}^{S-1} \beta_i^s Y'_i{}^s, \qquad r_{\max} = \max_i \frac{\left|\hat{w}_i VA_i - \sum_s \beta_i^s Y'_i{}^s\right|}{VA_i}.$$
5. **Welfare indices:** $\hat{P}_i^{\text{agg}} = \exp(\sum_s \alpha_i^s \ln \hat{P}_i^s)$, $\widehat{W}_i^{\text{wage}} = \hat{w}_i / \hat{P}_i^{\text{agg}}$, $\widehat{W}_i^{\text{exp}} = (I'_i / I_i) / \hat{P}_i^{\text{agg}}$.

### Calibration, Trade Elasticities & Crosswalk Disclosures

- **1-Sector DEK (2008, *IMF Staff Papers*) calibration:** Calibrated in exact Leontief **Trade in Value Added (`TiVA = V (I - A)^{-1} FD`)** from the reconciled `96 × 50` OECD ICIO 2026 table so world income equals exact reconciled **value added / GDP (`$105.973T`)** rather than gross sales (`$214.724T`) with $\beta = 1$. Uses **Simonovska & Waugh (2014, *JIE*)** benchmark $\theta = 4.0$ (note: Dekle, Eaton & Kortum 2008 used $\theta = 8.28$).
- **Multi-Sector Caliendo & Parro (2015, *ReStud* 82(1), Table 1, Full Sample column):** Every tradable goods sector uses the **Full Sample** column consistently, with every ISIC Rev.4 crosswalk/aggregation and cap explicitly documented:

| Sector Code | OECD ICIO ISIC Rev.4 | $\theta_s$ (`CP20`) | Source / Crosswalk (`CP 2015 Table 1, Full Sample`) |
|---|---|---:|---|
| `AGR` | `A01, A02, A03` | `8.11` | Agriculture (`8.11`) |
| `MIN` | `B05..B09` | `15.72` | Mining (`15.72`) |
| `FOOD` | `C10T12` | `2.55` | Food (`2.55`) |
| `TEX_RMG` | `C13T15` | `5.56` | Textile (`5.56`; 99%-sample sensitivity `8.10`) |
| `WOOD_PAP` | `C16, C17_18` | `9.95` | Mean of Wood (`10.83`) & Paper (`9.07`); split individually in `CP50` |
| `PETRO` | `C19` | `15.00` | Petroleum (`51.08`) capped at `15.00` for large-shock stability |
| `CHEM` / `PHARMA` | `C20` / `C21` | `4.75` / `4.75` | Chemicals (`4.75`; ISIC Rev.4 splits div. 24 into `C20` + `C21`) |
| `PLAST_MIN` | `C22, C23` | `2.21` | Mean of Plastic (`1.66`) & Minerals (`2.76`); split individually in `CP50` |
| `METALS` / `FABMET` | `C24A, C24B` / `C25` | `7.99` / `4.30` | Basic metals (`7.99`) / Metal products (`4.30`) |
| `ELECTRON` | `C26` | `9.61` | Mean of Office (`12.79`), Communication (`7.07`), Medical (`8.98`) |
| `ELEC_EQ` / `MACH` | `C27` / `C28` | `10.60` / `1.52` | Electrical (`10.60`) / Machinery (`1.52`) |
| `AUTO` / `OTHTRANS` | `C29` / `C301, C302T309` | `1.01` / `0.37` | Auto (`1.01`) / Other transport (`0.37`) |
| `OTHMFG` | `C31T33` | `5.00` | Other manufacturing (`5.00`) |
| `UTIL_CON`, `TRD_TRN`, `FIN_SVC` | `D..T` | `5.00` | Costinot & Rodríguez-Clare (2014) services benchmark |

- **Fixed nominal deficits $D_i$ & numeraire dependence:** Holding nominal trade deficits $D'_i = D_i$ fixed in numeraire units makes real expenditure welfare **numeraire-dependent** whenever $D_i \neq 0$. Measured directly on our data: switching from world-VA numeraire (`numeraire_mode = 0`) to USA-wage numeraire (`numeraire_mode = 1`) shifts ROW expenditure welfare in DEK Scenario 1 (global `+5%` friction) by **`0.701` pp** (`max |ΔW_wage| = 0.138` pp), while on CP20 Scenario 1 (Bangladesh EU27 `+12%`) the shift for Bangladesh is tiny (`−0.16534%` vs `−0.16533%` for `ΔW_wage`, and `−0.11113%` vs `−0.11096%` for `ΔW_exp`).
- **OECD ICIO 2026 accounting reconciliation (`scripts/build_data.py`):** Inventory changes (`INVNT`) are excluded from final demand, and `pmax(..., 0)` defensively clamps any negative non-inventory final demand entries (`0` negative cells occurred in raw 2024 non-inventory FD). On **29 of 4,800** economy-industry cells in the raw 50-sector table where intermediate inputs exceed `95%` of non-inventory output (of which **7** exceed `100%`), intermediate column shares are rescaled to enforce a `5%` value-added floor ($\beta_i^s \ge 0.05$) with the residual moved to destination final demand, preserving every origin's gross output and exact zero-shock equilibrium.

---

## 6. Honest Scope: Not Supported & Where This Binary Loses

- **Ties (does not beat) explicit NEON-intrinsics C (`clang -O3 -mcpu=native`, `baselines/c/hatalgebra_simd.c`):** Given the *exact same* inline Cody-Waite 2-wide NEON `exp_2d` algorithm (strict IEEE-754, zero `-ffast-math`), `clang -O3 -mcpu=native` and our audited raw ARM64 binary are virtually dead even on Apple M5 Max (`3,252.7 ms` vs `3,261.6 ms` = **`0.997×`** on full `96 × 50` CP50; `0.995×–0.998×` on DEK; `0.966×` on `70 × 20` CP20; up from `0.85×–0.94×` prior to the Dec 25, 2026 assembly-handicap fixes). Our raw binary wins over textbook `libm pow` (`3.76×–4.33×`), algorithm-matched scalar `libm exp` (`1.63×–1.93×`), Apple's `-fveclib=Darwin_libsystem_m` (`1.42×–1.60×`), and NumPy (`2.23×–3.16×`) in `16.25 KiB` with zero compiler or library dependencies.
- **Loses to multi-core C on multi-scenario batch sweeps:** `build/silicon_hatalgebra` is single-threaded (`132.5 ms` on the 100-scenario DEK tariff grid), whereas 10-core `build/c_hatalgebra_mt` (`-pthread`) finishes in **`39.5 ms`** (`3.35×` faster).
- **Iceberg trade-cost shocks only (no tariff-revenue rebating):** Counterfactual shocks enter as iceberg cost multipliers without lump-sum tariff-revenue recycling. Under large unilateral tariffs, rebating tariff revenue raises the tariff-imposing economy's welfare relative to pure iceberg waste.
- **Numeraire dependence under fixed nominal deficits & elasticity crosswalk approximations:** As quantified in Section 5, fixed nominal deficits are not numeraire-invariant (unlike deficits fixed as a share of world income), petroleum's elasticity is capped (`51.08 -> 15.00`), and aggregated ISIC Rev.4 sectors use arithmetic-mean crosswalks. Because `theta[S]` is stored in the `HATALG01` payload, users can supply any alternative elasticity vector without rebuilding the binary.
- **Static Ricardian / Eaton-Kortum structure & finite positive domain:** Zero baseline bilateral shares stay zero; no firm entry (Melitz), capital accumulation, or endogenous trade balances. Inputs require strictly positive finite `theta`, `va`, and `va + deficit`; invalid/truncated files exit with code `2` and non-convergent/non-finite solves exit with code `6` (`CONVERGED=0`).
- **Platform:** Standalone macOS Apple Silicon (`arm64`) Mach-O executable using direct XNU `svc #0x80` traps.

---

## 7. Reproduce Everything

```bash
# Run all 6 local verification gates (emit binary, codesign/nm -u checks, compile 5 C baselines,
# ruff lint, full 18-test pytest parity/precision/safety suite, and SHA-256 manifest verification):
bash scripts/verify.sh

# Re-run paired Apple Silicon benchmarks (5 trials DEK5; 3 trials DEK100, CP20, CP50)
# and regenerate benchmarks/results.json + assets/benchmark_hatalgebra.png:
PYTHONPATH=. uv run --with numpy,scipy,matplotlib python3 benchmarks/run_benchmarks.py

# Rebuild all HATALG01 datasets from scratch from OECD ICIO 2026 (Zenodo 25008797, CC-BY-4.0).
# Prerequisites: `Rscript` on PATH (for reading RDS files) + Python `numpy`:
uv run --with numpy python3 scripts/build_data.py
```

### Repository Map

```text
hatalgebra-silicon/
├── .gitattributes            # Pins LF line endings for JSON/text and binary for .bin/.png/.jpg
├── silicon/
│   ├── arm64.py              # Raw 32-bit AArch64 + 128-bit NEON FP64 instruction encoder
│   ├── macho.py              # Raw Mach-O 64-bit emitter + inline SHA-256 LC_CODE_SIGNATURE
│   ├── math_neon.py          # Zero-libm NEON exp_2d (3.1e-16), guarded ln_d (3.7e-16), formatter
│   ├── runtime_helpers.py    # Direct XNU svc #0x80 I/O & checked mmap subroutines
│   └── kernel_hatalgebra.py  # Emits build/silicon_hatalgebra (16.25 KiB, 1,764 instrs)
├── baselines/
│   ├── c/hatalgebra.c        # Algorithm-matched clang -O3 baseline (pow, scalar exp, Darwin veclib)
│   ├── c/hatalgebra_simd.c   # Algorithm-matched clang -O3 baseline with <arm_neon.h> NEON exp_2d
│   ├── c/hatalgebra_mt.c     # 10-core pthread C baseline for multi-scenario sweeps
│   └── python/oracle_hatalgebra.py  # Independent NumPy FP64 + scipy.optimize.root oracle
├── data/
│   ├── icio2026_dek1s_96.bin         # 96-econ 1-sector DEK (2008, TiVA VA), 5 scenarios
│   ├── icio2026_dek1s_96_grid100.bin # 96-econ 1-sector DEK (2008, TiVA VA), 100-scenario sweep
│   ├── icio2026_cp20s_70.bin         # 70-econ (all 27 EU27) x 20-sector CP (2015) I-O, 4 scenarios
│   ├── icio2026_cp50s_96.bin         # Full 96-econ x 50-industry OECD ICIO 2026 CP
│   ├── metadata.json                 # Economy, sector, elasticity crosswalk & scenario metadata
│   └── manifest.json                 # SHA-256 & byte-size receipts + pinned upstream RDS MD5s
├── benchmarks/
│   ├── run_benchmarks.py     # Paired benchmark harness (all 6 engines) & chart generator
│   └── results.json          # Recorded Apple M5 compute-only, e2e timings & parity receipts
├── assets/
│   ├── header.jpg
│   └── benchmark_hatalgebra.png
├── scripts/
│   ├── build_data.py         # Reproducible OECD ICIO 2026 (RDS via Rscript) -> HATALG01 builder
│   └── verify.sh             # 6-gate local verification pipeline (zero hosted CI)
└── tests/
    ├── test_arm64_encoder.py
    ├── test_binary_hygiene.py
    └── test_hatalgebra_parity.py
```

### References

- Dekle, R., Eaton, J., & Kortum, S. (2008). Global Rebalancing with Gravity: Measuring the Burden of Adjustment. *IMF Staff Papers*, 55(3), 511–540; and *American Economic Review* P&P, 97(2), 351–355.
- Caliendo, L., & Parro, F. (2015). Estimates of the Trade and Welfare Effects of NAFTA. *Review of Economic Studies*, 82(1), 1–44.
- Costinot, A., & Rodríguez-Clare, A. (2014). Trade Theory with Numbers: Quantifying the Consequences of Globalization. *Handbook of International Economics*, Vol. 4, 197–261.
- Simonovska, I., & Waugh, M. E. (2014). The Elasticity of Trade: Estimates and Evidence. *Journal of International Economics*, 92(1), 34–50.
- OECD (2026). *OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition* (year 2024, `https://oe.cd/icio`), accessed via Lila Ballav Bhusal's third-party R/RDS repackaging under CC-BY-4.0 at Zenodo record [25008797](https://zenodo.org/records/25008797).
- United Nations LDC Portal: [Bangladesh Graduation Status](https://www.un.org/ldcportal/en/content/bangladesh-graduation-status) (graduation scheduled 24 November 2029) & European Union Regulation (EU) [2026/1395](https://eur-lex.europa.eu/eli/reg/2026/1395/oj/eng) (3-year EBA transition period).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (hatalgebra-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics is strictly better in production despite single-core parity (`0.997×` post-audit tie on Apple M5 Max; prior `0.850×` pre-audit M5).** After fixing five assembly-side handicaps on Dec 25, 2026, raw ARM64+NEON ties matched strict-IEEE-754 NEON-C (`3,261.6 ms` vs `3,252.7 ms`, `0.997×` on 50-sector CP; `0.995×–0.998×` on DEK; `0.966×` on 20-sector CP), while 10-core C still beats 1-core ARM64 by `3.35×`. Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C matches single-core speed while delivering compile-time safety, `x86_64`/Linux portability, and trivial multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload (Post-Audit M5 Max)** (`Full OECD ICIO 2026 CP 50-sector; DEK: 0.995×–0.998×`) | **`3,261.6 ms`** (`1.00×`) | `3,252.7 ms` (**`0.997×` TIE**; pre-fix `0.851×`) | `6,616.7 ms` *(M5)* | `9,436.1 ms` *(M5 NumPy)* |
| **Binary Footprint & Imports** | **`16,639 B`**, `368` NEON/Q ops, **`0` libc/libm imports** | `34,240 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

To close the one-sided upper-tail audit caveat (testing whether published lower-tail `LLVM_WINS < 0.95×` entries suffered assembly-side handicaps), both `build/silicon_hatalgebra` and `build/c_hatalgebra_simd` were disassembled (`otool -tV`), hardware-counter profiled (`CNTVCT_EL0`), and benchmarked live on **Apple M5 Max** (`Apple clang 21.0.0`, `-O3 -mcpu=native -lm`, alternating paired interleaved trials):

- **`arm64_ms` (primary `cp50s_96`):** `3,261.58 ms` post-fix (pre-fix live: `4,107.28 ms`; 5 alternating interleaved trials, median)
- **`fair_c_ms` (primary `cp50s_96`):** `3,252.68 ms` (`baselines/c/hatalgebra_simd.c`, strict IEEE-754)
- **`live_ratio` (`fair_c / arm64`):** **`0.997×`** on `cp50s_96` (pre-fix live: `0.851×`; prior published M5: `0.850×`); **`0.995×`** on `dek1s_96` (`3.970` vs `3.951 ms`); **`0.998×`** on `dek1s_96_grid100` (`102.21` vs `102.00 ms`); **`0.966×`** on `cp20s_70` (`777.16` vs `750.68 ms`)
- **`c_ffast_math_check`:** **CLEAN** — `scripts/verify.sh` compiles with `clang -O3 -mcpu=native -lm` (zero `-ffast-math`), confirmed in `otool -tV` disassembly (Clang preserved strict left-to-right scalar `fadd` reduction in `ln_c` and exact degree-12 Horner `neon_exp_2d`)
- **`asm_handicap_found`:** **YES (Case B — 5 fixable assembly-side handicaps, fixed without changing the degree-12 Horner `exp_2d` algorithm):**
  1. `eor.16b vN, vN, vN` is not a dependency-breaking zero idiom on Apple Silicon, serializing consecutive `ln_c` dot products (`v3..v8`) and `exp_2d` rows (`v6`); replacing all 15 occurrences with `movi.2d vN, #0` recovered `-112 ms` on CP50 (`0.964× -> 0.997×`) and `-26 ms` on CP20 (`0.934× -> 0.966×`).
  2. `_cp_dot2` (`ln_c`) was 1× unrolled with a single FMA accumulator and 2 branches per 2 doubles (`617 ms` vs Clang's `246 ms`, `2.51×` slower on CP50; `3.76×` slower on CP20); 4× unrolling (`ldp q`, 4 FMA accumulators, single-shot 4/2 tails, continuous `gamma` pointer, bottom-tested `_cp_lnc_s`) cut `T_LNC` by 61% to match Clang.
  3. `-1.0 / theta[s]` was recomputed via FP64 `fdiv` inside the inner `j` loops (`30.3M` redundant divisions in CP50, `9.7M` in CP20, `1.0M` in DEK100) and `s*N+j` was multiplied per `j`; hoisting `-1/theta[s]` into freed `d20` (reusing `v14 == 1.0 == 1023 << 52` for exponent reconstruction) and advancing `fd_term` eliminated both.
  4. `_emit_axpy_2d`, `_emit_zero_f64_buf`, `_cp_npp2`, and `_cp_xc2` were 1× unrolled with 2 branches/iter instead of 4× unrolled `ldp_q`/`stp_q` + bottom-tested loops.
  5. `_cp_pi2`/`_dek_i2` used 2 branches/iter + a redundant `mov.16b v4, v23` before step 1 of Horner + adjacent `frintn`/`fcvtns`, and `_ln_d` used a 9-deep serial Horner chain + 5-instr mantissa mask instead of an even/odd split + 1-instr `ubfx`.
- **`verdict`:** **CASE_B_FIXED -> TIE / PARITY (`0.997×` primary CP50, `0.995×–0.998×` DEK, `0.966×` CP20)** — `scripts/verify.sh` 6/6 PASS (`18/18` pytest), `16,639 B` (`16.25 KiB`, `0` external symbols, valid `codesign`), strict IEEE-754 FP64 parity `<= 6.76e-16` vs `c_hatalgebra_simd` (`4.46e-16` on CP50).

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
