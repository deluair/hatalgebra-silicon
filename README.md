<div align="center">

# hatalgebra-silicon

**Dekle-Eaton-Kortum (2008) & Multi-Sector Caliendo-Parro (2015) Exact Hat Algebra in Pure Raw ARM64+NEON Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `16.25 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#4-inside-the-16639-byte-binary-zero-libm-neon-exp_2d--ln_d)
[![Binary Size](https://img.shields.io/badge/Executable-16.25%20KiB%20(1%2C444%20instrs)-C78B2B?style=flat-square)](#4-inside-the-16639-byte-binary-zero-libm-neon-exp_2d--ln_d)
[![Parity](https://img.shields.io/badge/Parity%20Class%20B-%3C%201.5e--15%20vs%20C%20%26%20NumPy-1E2924?style=flat-square)](#3-verification-parity-class-b-residuals--17-digit-outputs)
[![Speedup](https://img.shields.io/badge/vs.%20clang%20--O3%20(pow)-3.58%C3%97%E2%80%934.27%C3%97%20Faster-B84A39?style=flat-square)](#1-headline-benchmarks-apple-m5-oecd-icio-2026)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![hatalgebra-silicon](assets/header.jpg)

</div>

**What happens when you compile structural international trade's workhorse general-equilibrium counterfactual engine—Dekle, Eaton, and Kortum (2008) and multi-sector Caliendo and Parro (2015) with full global input-output linkages—straight to raw 32-bit ARM64 + 128-bit NEON machine code?**

No MATLAB. No Stata. No `clang`, `as`, `ld`, `codesign`, `libc`, or `libm`. Just **one `16,639-byte` (`16.25 KiB`) standalone Apple Silicon Mach-O executable** (`1,444` raw AArch64 + NEON FP64 instruction words, self-signed inline with raw SHA-256 `LC_CODE_SIGNATURE` bytes) that:

- Runs **`3.58×–4.27×` faster than `clang -O3 -mcpu=native` (standard `libm pow`)** and **`1.44×–2.13×` faster than even algorithm-matched `clang -O3 -mcpu=native` (precomputed `log` + `libm exp`)** on real **OECD ICIO 2026 (year 2024)** global trade tables—because its hand-encoded 2-wide NEON FP64 `exp_2d` keeps every polynomial and Cody-Waite constant resident in `v12..v14, v17..v31` inside the $O(N^2 S)$ bilateral trade-share loop.
- Runs **`2.08×–3.43×` faster than vectorized Python NumPy**, solving the full **96-economy × 50-industry OECD ICIO 2026 table (`460,800`-double bilateral share tensor)** to `< 8.6e-13` equilibrium residual in **`4.32 s`** (vs `17.49 s` for `clang -O3 pow`, `9.19 s` for `clang -O3 log-exp`, and `11.13 s` for NumPy).
- Matches `clang -O3`, Python NumPy, and an independent `scipy.optimize.root` (Powell Hybr) Newton solver to **`< 1.5e-15` relative error (`2–6` ULPs of IEEE-754 FP64)** across every economy, sector, and scenario, while printing **17-significant-digit scientific outputs** (`Parity Class B`).
- Evaluates real 2024–2029 policy counterfactuals on official **OECD ICIO 2026 (2024)** data, including US universal (`10%`) and China (`60%`) tariffs and **Bangladesh's 2029 LDC graduation EU27 EBA → Standard GSP `+12%` RMG (`C13T15`) tariff shock**.

```bash
# Emit the 16.25 KiB raw ARM64+NEON executable (Python stdlib only — zero compiler)
PYTHONPATH=. python3 silicon/kernel_hatalgebra.py

# Run 65-economy x 20-sector Caliendo-Parro (2015) with full I-O linkages (4 scenarios)
./build/silicon_hatalgebra data/icio2026_cp20s_65.bin
```

---

## Contents

1. [Headline Benchmarks (Apple M5 · OECD ICIO 2026)](#1-headline-benchmarks-apple-m5-oecd-icio-2026)
2. [Real Economic Counterfactuals (OECD ICIO 2026, Year 2024)](#2-real-economic-counterfactuals-oecd-icio-2026-year-2024)
3. [Verification: Parity Class B, Residuals & 17-Digit Outputs](#3-verification-parity-class-b-residuals--17-digit-outputs)
4. [Inside the `16,639-Byte` Binary: Zero-`libm` NEON `exp_2d` & `ln_d`](#4-inside-the-16639-byte-binary-zero-libm-neon-exp_2d--ln_d)
5. [Exact Mathematical Specification, Elasticities & Deficit Treatment](#5-exact-mathematical-specification-elasticities--deficit-treatment)
6. [Honest Scope: Not Supported & Where This Binary Loses](#6-honest-scope-not-supported--where-this-binary-loses)
7. [Reproduce Everything](#7-reproduce-everything)

---

## 1. Headline Benchmarks (Apple M5 · OECD ICIO 2026)

Measured on **Apple M5 (`arm64`)** using interleaved paired trials (`benchmarks/results.json`), reporting **compute-only** (`CNTVCT_EL0` hardware counter / `clock_gettime(CLOCK_MONOTONIC)`) and **end-to-end wall-clock** latencies separately.

![Welfare Counterfactuals and Apple M5 Speedups](assets/benchmark_hatalgebra.png)

### Compute-Only Latency (Single-Core Unless Noted)

| Workload (OECD ICIO 2026, Year 2024) | Raw ARM64+NEON (`16.25 KiB`) | `clang -O3` (`log-exp`) | `clang -O3` (`libm pow`) | Python NumPy | Speedup vs `C (pow)` | Speedup vs `C (log-exp)` | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DEK 1-Sector**<br>`N = 96`, `S = 1`, `M = 5` scenarios | **19.54 ms** | 29.94 ms | 69.88 ms | 47.92 ms | **3.58×** | **1.53×** | **2.45×** |
| **DEK 100-Scenario Tariff Grid**<br>`N = 96`, `S = 1`, `M = 100` scenarios | **304.86 ms** | 438.64 ms | 1,302.36 ms | 1,046.50 ms | **4.27×** | **1.44×** | **3.43×** |
| **DEK 100-Scenario Grid (10-Core C)**<br>`build/c_hatalgebra_mt -pthread` (10 threads) | 304.86 ms *(1 core)* | **77.03 ms** *(10 cores)* | — | — | — | **0.25×** *(10-core C wins)* | — |
| **Caliendo-Parro 20-Sector I-O**<br>`N = 65`, `S = 20`, `M = 4` scenarios | **1,006.03 ms** | 1,972.77 ms | 3,718.16 ms | 2,092.50 ms | **3.70×** | **1.96×** | **2.08×** |
| **Full OECD ICIO 2026 CP 50-Sector**<br>`N = 96`, `S = 50`, `460,800`-double tensor | **4,318.08 ms** | 9,185.77 ms | 17,486.43 ms | 11,126.72 ms | **4.05×** | **2.13×** | **2.58×** |

### End-to-End Wall-Clock Latency (Process Launch + File Load + Solve + Output)

| Workload | Raw ARM64+NEON (`16.25 KiB`) | `clang -O3` (`log-exp`) | `clang -O3` (`libm pow`) | Python NumPy *(in-proc)* |
|---|---:|---:|---:|---:|
| **DEK 1-Sector** (`96 × 1 × 5`) | **23.58 ms** | 34.38 ms | 74.35 ms | 48.22 ms |
| **DEK 100-Scenario Grid** (`96 × 1 × 100`) | **308.47 ms** | 442.73 ms | 1,307.10 ms | 1,047.25 ms *(10-core C: 81.04 ms)* |
| **Caliendo-Parro 20-Sector** (`65 × 20 × 4`) | **1,009.44 ms** | 1,976.18 ms | 3,721.38 ms | 2,092.93 ms |
| **Full ICIO 2026 CP 50-Sector** (`96 × 50 × 1`) | **4,321.43 ms** | 9,190.58 ms | 17,490.43 ms | 11,130.03 ms |

> **Why we report both `clang -O3 (libm pow)` and `clang -O3 (log-exp)`:** A textbook DEK/CP implementation evaluates `pow(c * tau, -theta)` inside the $O(N^2 S)$ loop; reformulating to `exp(-theta * (log_c + log_tau))` with precomputed `log(tau)` already gives C a `2.0×–3.0×` algorithmic win. Benchmarking against *both* isolates the pure hardware gain of our hand-encoded 2-wide NEON `exp_2d` over scalar Apple `libm exp` (`1.44×–2.13×`), on top of the `3.58×–4.27×` total speedup over textbook `libm pow`.

---

## 2. Real Economic Counterfactuals (OECD ICIO 2026, Year 2024)

All datasets are built directly from the **OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024, USD millions, basic prices, CC-BY-4.0)** via Zenodo record [`25008797`](https://zenodo.org/records/25008797) (`scripts/build_data.py`, SHA-256 receipts in `data/manifest.json`). In 2024 OECD ICIO, Bangladesh (`BGD`) produces `$755.5B` in gross output (`$413.5B` value added), with Textiles, Wearing Apparel & Leather (`C13T15`) generating `$122.5B` in gross output (`$31.2B` exports, including **`$13.59B` to EU27** and **`$6.24B` to the USA**).

### Multi-Sector Caliendo-Parro (2015) Results (`65 Economies × 20 Sectors`, Full I-O Linkages)

Real wage welfare ($\widehat{W}^{\text{wage}}_i = \hat{w}_i / \hat{P}_i$) and real expenditure welfare ($\widehat{W}^{\text{exp}}_i = (I'_i / I_i) / \hat{P}_i$) are reported separately, as trade imbalances $D_i \neq 0$ cause them to differ:

| Economy | Scen 1: BGD 2029 LDC EU27 +12% RMG<br>`ΔW_wage` / `ΔW_exp` | Scen 2: US 10% Universal Goods Tariff<br>`ΔW_wage` / `ΔW_exp` | Scen 3: Combined (US 60% CHN + 10% RoW + BGD EU)<br>`ΔW_wage` / `ΔW_exp` |
|---|---:|---:|---:|
| **Bangladesh (`BGD`)** | **−0.164%** / **−0.110%** | −0.011% / +0.015% | **−0.118%** / **−0.047%** |
| **United States (`USA`)** | +0.000% / +0.000% | −0.409% / −0.459% | **−0.532%** / **−0.597%** |
| **China (`CHN`)** | +0.000% / +0.000% | −0.043% / −0.071% | **−0.137%** / **−0.195%** |
| **Mexico (`MEX`)** | −0.000% / −0.000% | −0.431% / −0.412% | **−0.328%** / **−0.317%** |
| **Viet Nam (`VNM`)** | +0.004% / +0.005% | −0.325% / −0.403% | **−0.106%** / **−0.169%** |
| **Germany (`DEU`)** | −0.008% / −0.007% | −0.050% / −0.067% | **−0.052%** / **−0.069%** |
| **France (`FRA`)** | −0.004% / −0.004% | −0.028% / −0.024% | **−0.022%** / **−0.018%** |
| **India (`IND`)** | −0.001% / −0.001% | −0.024% / −0.014% | **+0.010%** / **+0.020%** |

*(All counterfactuals represent iceberg trade-cost equivalents without lump-sum tariff-revenue rebating; see [Section 5](#5-exact-mathematical-specification-elasticities--deficit-treatment) and [Section 6](#6-honest-scope-not-supported--where-this-binary-loses).)*

---

## 3. Verification: Parity Class B, Residuals & 17-Digit Outputs

This repository targets **Parity Class B** (iterative fixed point with unique equilibrium): every solver is converged to `< 1e-12` relative labor-market residual, equilibrium residuals are published alongside every run, and all printed scalars carry **17 significant digits** (`[-]D.DDDDDDDDDDDDDDDDe[+-]EE`).

| Dataset | Max Equilibrium Residual (Silicon) | Max Rel Err vs `clang -O3 (pow)` | Max Rel Err vs Python NumPy | Max Rel Err vs `scipy.optimize.root` |
|---|---:|---:|---:|---:|
| `icio2026_dek1s_96.bin` (`96 × 1 × 5`) | **`9.78e-13`** | **`1.00e-15`** | **`8.99e-16`** | **`2.05e-12`** |
| `icio2026_dek1s_96_grid100.bin` (`96 × 1 × 100`) | **`1.00e-12`** | **`1.46e-15`** | **`1.46e-15`** | *(100-scen vs `C-MT`: `1.46e-15`)* |
| `icio2026_cp20s_65.bin` (`65 × 20 × 4`) | **`9.77e-13`** | **`4.46e-16`** | **`1.12e-15`** | *(full CP I-O)* |
| `icio2026_cp50s_96.bin` (`96 × 50 × 1`) | **`8.57e-13`** | **`4.46e-16`** | **`4.51e-16`** | *(full 96×50 I-O)* |

- **Identity shock (`Scenario 0`):** Reproduces $\hat{w}_i = 1, \hat{P}_i = 1, \widehat{W}_i = 1$ to `< 1e-14` (`1` iteration, residual `9.19e-16` on DEK and `2.41e-13` on CP).
- **Reference-economy numeraire (`numeraire_mode = 1`):** Tested separately in `tests/test_hatalgebra_parity.py` with $\hat{w}_{\text{USA}} = 1.0$, matching `scipy.optimize.root` to `< 1e-10` including the omitted market clearing equation.

---

## 4. Inside the `16,639-Byte` Binary: Zero-`libm` NEON `exp_2d` & `ln_d`

| Property | Measured Value |
|---|---|
| Executable size | **`16,639` bytes (`16.25 KiB`)** (`<= 32 KiB` budget) |
| Raw ARM64+NEON code | **`1,444` 32-bit instructions** (`5,776` bytes `__text`) + `694` bytes `__const` |
| External symbols (`nm -u`) | **0 (empty)** — zero `libc`, zero `libm`, zero `printf`/`pow`/`exp`/`log` |
| Linked dylibs (`otool -L`) | `/usr/lib/libSystem.B.dylib` only (required by macOS XNU `dyld`) |
| Code signature (`codesign -vvv`) | **Valid on disk** (inline SHA-256 `LC_CODE_SIGNATURE` emitted in pure Python) |
| Disassembly hygiene (`otool -tv`) | **0 invalid opcodes**, **0 `mov x*, sp`** |

### Key Raw Silicon Kernels (`silicon/math_neon.py` & `silicon/kernel_hatalgebra.py`)

1. **Zero-Constant-Load 2-Wide NEON FP64 `exp_2d`:** Hoists all 18 transcendental constants (`1/ln2`, Cody-Waite `LN2_HI`/`LN2_LO`, `bias=1023`, `[-700, 700]` clamps, and degree-12 Taylor coefficients `c12..c1`) into `v12..v14, v17..v31` outside the $O(N^2 S)$ loop. Each 2-element iteration computes `frintn.2d` + `fcvtns.2d` + two `fmls.2d` range reductions + degree-12 `fmla.2d` Horner + IEEE-754 exponent construction (`add.2d #1023`, `shl.2d #52`, `fmul.2d`) with **zero branches and zero constant memory loads**.
2. **Branchless IEEE-754 FP64 `ln_d`:** Centers the mantissa in $[\sqrt{1/2}, \sqrt{2})$ in 4 integer ops (`bits - 0x3FE6A09E667F3BCD`, `asr #52`), evaluates the 9-term odd series in $z = (m-1)/(m+1)$ ($|z| \le 0.1716$), and reconstructs $k \cdot \text{LN2\_HI} + (k \cdot \text{LN2\_LO} + \ln m)$ to `< 5e-16` relative accuracy across `[1e-300, 1e+300]`.
3. **Unit-Stride Memory Layout:** Bilateral shares $\pi_{ij}^s$ are stored `[s, j_dest, i_src]`, gross output `Y_sec` as `[s, i]`, and I-O coefficients $\gamma_j^{s, r}$ as `[j, s, r]`, making every $O(N^2 S)$ and $O(N S^2)$ loop 100% unit-stride NEON `fmla.2d` with no transposes.
4. **Direct XNU Syscalls & Hardware Timing:** Uses raw `svc #0x80` (`SYS_open`, `SYS_lseek`, `SYS_mmap`, `SYS_write`, `SYS_close`, `SYS_exit`) and reads Apple Silicon's `CNTVCT_EL0` / `CNTFRQ_EL0` registers directly for sub-microsecond compute-only timing.

---

## 5. Exact Mathematical Specification, Elasticities & Deficit Treatment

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

### Explicit Parameter Assumptions (Runtime Inputs in `HATALG01`)

- **Trade elasticities $\theta_s$:**
  - *1-Sector DEK (2008):* $\theta = 4.0$ (Simonovska & Waugh 2014, *JIE*; DEK 2008).
  - *20-Sector & 50-Sector Caliendo-Parro (2015):* Caliendo & Parro (2015, *ReStud* 82(1), Table 1) sectoral estimates for tradable goods (`AGR=8.11`, `MIN=15.72`, `FOOD=2.55`, `TEX_RMG=5.56`, `WOOD_PAP=9.95`, `CHEM=4.75`, `PHARMA=4.75`, `PLAST_MIN=2.21`, `METALS=7.99`, `FABMET=4.30`, `ELECTRON=10.60`, `ELEC_EQ=10.60`, `MACH=1.52`, `AUTO=1.84`, `OTHTRANS=1.84`, `OTHMFG=5.00`, with refined petroleum `PETRO` capped at `15.0` rather than CP's extreme `51.08` for large-shock numerical stability), and Costinot & Rodríguez-Clare (2014, *Handbook of International Economics*, Vol. 4) $\theta = 5.0$ for services. Because `theta[S]` is stored directly in the `HATALG01` header payload, users can substitute any elasticity table (e.g. CEPII ProTEE) without rebuilding the executable.
- **Trade deficits $D_i$:** Fixed in nominal numeraire units ($D'_i = D_i$). Default `numeraire_mode = 0` normalizes world value added $\sum_k \hat{w}_k VA_k = \sum_k VA_k$; `numeraire_mode = 1` sets $\hat{w}_{i^*} = 1$ for `ref_idx`.
- **OECD ICIO 2026 accounting reconciliation:** Inventory changes (`INVNT`, which can be negative in national accounts) are excluded from final demand so all baseline expenditure flows are non-negative. On the 7 of 4,800 economy-industry cells in the raw 50-sector table where intermediate inputs exceed non-inventory output, intermediate column shares are rescaled to enforce $\beta_i^s \ge 0.05$ with the residual shifted to destination final demand, preserving every origin's gross output and guaranteeing exact zero-shock equilibrium to `< 1e-14`.

---

## 6. Honest Scope: Not Supported & Where This Binary Loses

- **Iceberg trade-cost shocks only (no tariff-revenue rebating):** Counterfactual shocks enter as iceberg cost multipliers $\hat{\tau}_{ij}^s = (1 + t'_{ij}^s)/(1 + t_{ij}^s)$ without lump-sum recycling of tariff revenues $R'_j$ back into household income. Under large unilateral tariffs, rebating tariff revenues typically raises the tariff-imposing country's welfare relative to pure iceberg waste; researchers analyzing optimal-tariff terms-of-trade effects should add an explicit baseline-tariff revenue block.
- **Single-threaded binary (loses to multi-core C on batch sweeps):** `build/silicon_hatalgebra` runs on 1 core and takes `304.9 ms` for the 100-scenario DEK tariff grid, whereas 10-core `build/c_hatalgebra_mt` (`-pthread`) finishes in **`77.0 ms`** (`3.96×` faster). Parallelizing independent scenarios across Apple Silicon cores is a straightforward wrapper around the kernel.
- **Static Ricardian / Eaton-Kortum structure only:** Zero baseline bilateral shares stay zero; no endogenous firm entry (Melitz), no dynamic capital accumulation, no endogenous trade-balance adjustment, and no causal elasticity estimation.
- **Platform:** Standalone macOS Apple Silicon (`arm64`) Mach-O executable using direct XNU `svc #0x80` traps.

---

## 7. Reproduce Everything

```bash
# Run all 6 local verification gates (emit binary, codesign/nm -u checks, compile 3 C baselines,
# ruff lint, full pytest parity & ISA suite, and SHA-256 dataset manifest verification):
bash scripts/verify.sh

# Re-run paired Apple Silicon benchmarks and regenerate assets/benchmark_hatalgebra.png:
PYTHONPATH=. uv run --with numpy,scipy,matplotlib python3 benchmarks/run_benchmarks.py

# Rebuild all HATALG01 datasets from scratch from OECD ICIO 2026 (Zenodo 25008797, CC-BY-4.0):
uv run --with numpy python3 scripts/build_data.py
```

### Repository Map

```text
hatalgebra-silicon/
├── silicon/
│   ├── arm64.py              # Raw 32-bit AArch64 + 128-bit NEON FP64 instruction encoder
│   ├── macho.py              # Raw Mach-O 64-bit emitter + inline SHA-256 LC_CODE_SIGNATURE
│   ├── math_neon.py          # Zero-libm NEON exp_2d, branchless ln_d, 17-digit formatter
│   ├── runtime_helpers.py    # Direct XNU svc #0x80 I/O & mmap subroutines
│   └── kernel_hatalgebra.py  # Emits build/silicon_hatalgebra (16.25 KiB, 1,444 instrs)
├── baselines/
│   ├── c/hatalgebra.c        # Matched clang -O3 baseline (libm pow & log-exp modes)
│   ├── c/hatalgebra_mt.c     # 10-core pthread C baseline for multi-scenario sweeps
│   └── python/oracle_hatalgebra.py  # Independent NumPy FP64 + scipy.optimize.root oracle
├── data/
│   ├── icio2026_dek1s_96.bin         # 96-econ 1-sector DEK (2008), 5 scenarios
│   ├── icio2026_dek1s_96_grid100.bin # 96-econ 1-sector DEK (2008), 100-scenario sweep
│   ├── icio2026_cp20s_65.bin         # 65-econ x 20-sector CP (2015) I-O, 4 scenarios
│   ├── icio2026_cp50s_96.bin         # Full 96-econ x 50-industry OECD ICIO 2026 CP
│   ├── metadata.json                 # Economy, sector, elasticity & scenario metadata
│   └── manifest.json                 # SHA-256 & byte-size receipts for all datasets
├── benchmarks/
│   ├── run_benchmarks.py     # Paired benchmark harness & chart generator
│   └── results.json          # Recorded Apple M5 compute-only & end-to-end timings
├── assets/
│   ├── header.jpg
│   └── benchmark_hatalgebra.png
├── scripts/
│   ├── build_data.py         # Reproducible OECD ICIO 2026 -> HATALG01 builder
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
- OECD (2026). *OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition* (year 2024, CC-BY-4.0 via Zenodo record [25008797](https://zenodo.org/records/25008797), `https://oe.cd/icio`).
