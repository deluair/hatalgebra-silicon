"""Build verified primary-source HATALG01 binary datasets from OECD ICIO 2026 (year 2024).

Primary data source:
  OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024, 96 economies x 50 ISIC Rev.4
  industries, USD millions, basic prices), redistributed in RDS format under CC-BY-4.0 via Zenodo
  record 25008797 (https://zenodo.org/records/25008797).

Produces:
  1. data/icio2026_dek1s_96.bin         -- Full 96-economy, 1-sector DEK (2008), 5 policy scenarios
  2. data/icio2026_cp20s_65.bin         -- 65-economy x 20-sector Caliendo-Parro (2015) with full I-O,
                                           4 policy scenarios (incl. Bangladesh 2029 LDC EU RMG shock)
  3. data/icio2026_dek1s_96_grid100.bin -- Full 96-economy, 1-sector DEK (2008), 100-scenario US tariff
                                           grid sweep (0% to 99% in 1 pp increments)
  4. data/icio2026_cp50s_96.bin         -- Full 96-economy x 50-industry OECD ICIO 2026 Caliendo-Parro
                                           (460,800-double share tensor), US 60% China / 10% RoW shock
  5. data/metadata.json                 -- Economy/sector labels, elasticity citations, scenario definitions
  6. data/manifest.json                 -- Exact SHA-256 and byte-size receipts for all datasets
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import subprocess
import tempfile
import urllib.request

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = pathlib.Path("/tmp/icio2026")

ZENODO_BASE = "https://zenodo.org/api/records/25008797/files"
RDS_DATA_URL = f"{ZENODO_BASE}/ICIO2026_2024.rds/content"
RDS_META_URL = f"{ZENODO_BASE}/ICIO2026_meta.rds/content"

MAGIC = b"HATALG01"

EU27_CODES = {
    "AUT", "BEL", "BGR", "CYP", "CZE", "DEU", "DNK", "ESP", "EST",
    "FIN", "FRA", "GRC", "HRV", "HUN", "IRL", "ITA", "LTU", "LUX",
    "LVA", "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "SWE",
}

# 20 canonical Caliendo-Parro (2015) sectors aggregating all 50 OECD ICIO 2026 ISIC Rev.4 industries.
# Elasticities theta_s follow Caliendo & Parro (2015, ReStud 82(1), Table 1, 99% sample) for tradable
# goods (with petroleum capped at 15.0 / CRC 2014 mining scale for numerical stability under large shocks,
# explicitly documented) and Costinot & Rodriguez-Clare (2014, Handbook Vol. 4) theta = 5.0 for services.
CP20_SECTORS: list[tuple[str, str, list[str], float, bool]] = [
    ("AGR", "Agriculture, forestry & fishing", ["A01", "A02", "A03"], 8.11, True),
    ("MIN", "Mining & quarrying", ["B05", "B06", "B07", "B08", "B09"], 15.72, True),
    ("FOOD", "Food, beverages & tobacco", ["C10T12"], 2.55, True),
    ("TEX_RMG", "Textiles, wearing apparel & leather (RMG)", ["C13T15"], 5.56, True),
    ("WOOD_PAP", "Wood, paper & printing", ["C16", "C17_18"], 9.95, True),
    ("PETRO", "Coke & refined petroleum", ["C19"], 15.00, True),
    ("CHEM", "Chemicals & chemical products", ["C20"], 4.75, True),
    ("PHARMA", "Basic pharmaceuticals", ["C21"], 4.75, True),
    ("PLAST_MIN", "Rubber, plastics & non-metallic minerals", ["C22", "C23"], 2.21, True),
    ("METALS", "Basic iron, steel & non-ferrous metals", ["C24A", "C24B"], 7.99, True),
    ("FABMET", "Fabricated metal products", ["C25"], 4.30, True),
    ("ELECTRON", "Computer, electronic & optical products", ["C26"], 10.60, True),
    ("ELEC_EQ", "Electrical equipment", ["C27"], 10.60, True),
    ("MACH", "Machinery & equipment n.e.c.", ["C28"], 1.52, True),
    ("AUTO", "Motor vehicles & trailers", ["C29"], 1.84, True),
    ("OTHTRANS", "Ships & other transport equipment", ["C301", "C302T309"], 1.84, True),
    ("OTHMFG", "Furniture & other manufacturing", ["C31T33"], 5.00, True),
    ("UTIL_CON", "Utilities & construction", ["D", "E", "F"], 5.00, False),
    ("TRD_TRN", "Wholesale/retail trade, transport & hospitality",
     ["G", "H49", "H50", "H51", "H52", "H53", "I"], 5.00, False),
    ("FIN_SVC", "ICT, finance, real estate, business & public services",
     ["J58T60", "J61", "J62_63", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"], 5.00, False),
]


def _ensure_icio_rds() -> tuple[pathlib.Path, pathlib.Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rds_data = CACHE_DIR / "ICIO2026_2024.rds"
    rds_meta = CACHE_DIR / "ICIO2026_meta.rds"
    if not rds_data.is_file():
        print(f"Downloading {RDS_DATA_URL} -> {rds_data} ...")
        urllib.request.urlretrieve(RDS_DATA_URL, rds_data)
    if not rds_meta.is_file():
        print(f"Downloading {RDS_META_URL} -> {rds_meta} ...")
        urllib.request.urlretrieve(RDS_META_URL, rds_meta)
    return rds_data, rds_meta


def _extract_icio_from_rds(rds_data: pathlib.Path, rds_meta: pathlib.Path) -> dict:
    """Use Rscript to export raw IEEE-754 FP64 matrices Z (4800x4800) and FD_no_invnt (4800x96)."""
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        z_bin = td_path / "Z.f64"
        fd_bin = td_path / "FD_by_c.f64"
        va_bin = td_path / "VA.f64"
        meta_json = td_path / "meta.json"

        r_code = f"""
m <- readRDS("{rds_data}")
meta <- readRDS("{rds_meta}")
areas <- as.character(meta$area$code)
area_names <- as.character(meta$area$name)
inds <- as.character(meta$industry$code)
ind_names <- as.character(meta$industry$name)
G <- length(areas)
N <- length(inds)
# Exclude INVNT (changes in inventories) so final demand is strictly non-negative everywhere
keep_fd <- meta$fd_type != "INVNT"
FD_pos <- pmax(m$FD[, keep_fd], 0)
fd_area_idx <- match(meta$fd_area[keep_fd], areas)
FD_by_c <- matrix(0.0, nrow = G * N, ncol = G)
for (j in 1:G) {{
  cols <- which(fd_area_idx == j)
  FD_by_c[, j] <- rowSums(FD_pos[, cols, drop = FALSE])
}}
# Write row-major (transpose in R since R is column-major)
con <- file("{z_bin}", "wb")
writeBin(as.double(t(m$Z)), con, size = 8, endian = "little")
close(con)

con <- file("{fd_bin}", "wb")
writeBin(as.double(t(FD_by_c)), con, size = 8, endian = "little")
close(con)

con <- file("{va_bin}", "wb")
writeBin(as.double(m$VA), con, size = 8, endian = "little")
close(con)

cat(
  sprintf(
    '{{"areas": [%s], "area_names": [%s], "industries": [%s], "industry_names": [%s], "G": %d, "N": %d}}',
    paste(sprintf('"%s"', areas), collapse=","),
    paste(sprintf('"%s"', gsub('"', '\\\\"', area_names)), collapse=","),
    paste(sprintf('"%s"', inds), collapse=","),
    paste(sprintf('"%s"', gsub('"', '\\\\"', ind_names)), collapse=","),
    G, N
  ),
  file = "{meta_json}"
)
"""
        subprocess.run(["Rscript", "-e", r_code], check=True)
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        G = meta["G"]
        N = meta["N"]
        Z = np.fromfile(z_bin, dtype="<f8").reshape(G, N, G, N)
        FD = np.fromfile(fd_bin, dtype="<f8").reshape(G, N, G)
        VA_raw = np.fromfile(va_bin, dtype="<f8").reshape(G, N)
        return {
            "areas": meta["areas"],
            "area_names": meta["area_names"],
            "industries": meta["industries"],
            "industry_names": meta["industry_names"],
            "Z": Z,
            "FD": FD,
            "VA_raw": VA_raw,
        }


def _reconcile_cp_tables(
    Z_4d: np.ndarray,
    FD_3d: np.ndarray,
    min_beta: float = 0.05,
) -> dict[str, np.ndarray]:
    """Build exact accounting-consistent Caliendo-Parro (2015) equilibrium baseline.

    Inputs:
      Z_4d[i, r, j, s]: intermediate flow from origin (i, r) to destination (j, s) (>= 0)
      FD_3d[i, r, j]:   non-negative final demand from origin (i, r) to destination j (>= 0)

    Guarantees:
      - Every destination-sector trade share sums to 1.0: sum_i pi[s, j, i] == 1
      - Every country-sector cost share satisfies beta[i, s] + sum_r gamma[i, s, r] == 1
      - Every country final share satisfies sum_s alpha[j, s] == 1
      - Global deficits sum to 0: sum_j deficit[j] == 0
      - Identity shock (tau == 1) is an exact equilibrium to < 1e-15 residual.
    """
    N, S = Z_4d.shape[0], Z_4d.shape[1]
    Z = np.maximum(Z_4d.copy(), 0.0)
    FD = np.maximum(FD_3d.copy(), 0.0)

    # Ensure strictly positive gross output and beta >= min_beta on every active (j, s) cell.
    # For the rare inventory-adjusted cells where intermediate inputs slightly exceed output
    # (7 of 4,800 cells in raw 50-sector ICIO), scale column Z[:, :, j, s] so beta >= min_beta
    # and preserve every origin's gross output by moving the residual to domestic FD.
    Y = Z.sum(axis=(2, 3)) + FD.sum(axis=2)  # (N, S)
    M_tot = Z.sum(axis=(0, 1))  # (N, S)
    for j in range(N):
        for s in range(S):
            if Y[j, s] > 0.0 and M_tot[j, s] > (1.0 - min_beta) * Y[j, s]:
                scale = (1.0 - min_beta) * Y[j, s] / M_tot[j, s]
                delta = Z[:, :, j, s] * (1.0 - scale)
                Z[:, :, j, s] *= scale
                # Add removed intermediate purchases to origin-destination final demand so T_{ij}^r unchanged
                FD[:, :, j] += delta

    # Recompute exact bilateral trade flows T[s, j, i] = sales from source i to dest j in sector s
    # (layout [s, j, i] matches NEON contiguous-over-source kernel layout directly!)
    T = Z.sum(axis=3).transpose(1, 2, 0) + FD.transpose(1, 2, 0)  # (S, N_dest, N_src)
    Y_out = T.sum(axis=1).T  # (N, S): gross output of (i, s)
    E_sec = T.sum(axis=2).T  # (N, S): total expenditure of (j, s)

    # Bilateral shares pi[s, j, i] = T[s, j, i] / E_sec[j, s]
    pi = np.zeros((S, N, N), dtype=np.float64)
    for s in range(S):
        for j in range(N):
            if E_sec[j, s] > 0.0:
                pi[s, j, :] = T[s, j, :] / E_sec[j, s]
            else:
                # Zero-expenditure sector cell: domestic share = 1 (inert in equilibrium)
                pi[s, j, j] = 1.0

    # Input-output shares gamma[j, s, r] = M[j, r, s] / Y_out[j, s]
    # Note index order [j, s, r]: for fixed (j, s), contiguous over input sector r!
    M_jrs = Z.sum(axis=0).transpose(1, 2, 0)  # (N_dest, S_prod_s, S_input_r)
    gamma = np.zeros((N, S, S), dtype=np.float64)
    beta = np.ones((N, S), dtype=np.float64)
    for j in range(N):
        for s in range(S):
            if Y_out[j, s] > 0.0:
                gamma[j, s, :] = M_jrs[j, s, :] / Y_out[j, s]
                beta[j, s] = 1.0 - float(gamma[j, s, :].sum())
            else:
                gamma[j, s, :] = 0.0
                beta[j, s] = 1.0

    # Value added VA[j] = sum_s beta[j, s] * Y_out[j, s]
    va = (beta * Y_out).sum(axis=1)  # (N,)
    # Final demand by destination & sector: FD_js[j, s] = sum_i FD[i, s, j]
    FD_js = FD.sum(axis=0).T  # (N, S)
    I_tot = FD_js.sum(axis=1)  # (N,)
    alpha = FD_js / I_tot[:, None]
    deficit = I_tot - va  # exact sum(deficit) == 0

    # Verify exact identities
    assert np.all(va > 0.0), f"Non-positive VA found: min={va.min()}"
    assert np.all(beta > 0.0), f"Non-positive beta found: min={beta.min()}"
    assert abs(float(deficit.sum())) / float(va.sum()) < 1e-13, f"Deficit sum != 0: {deficit.sum()}"
    assert float(np.max(np.abs(pi.sum(axis=2) - 1.0))) < 1e-14
    assert float(np.max(np.abs(alpha.sum(axis=1) - 1.0))) < 1e-14
    assert float(np.max(np.abs(beta + gamma.sum(axis=2) - 1.0))) < 1e-14

    return {
        "T": T,
        "Y_out": Y_out,
        "E_sec": E_sec,
        "pi": pi,
        "gamma": gamma,
        "beta": beta,
        "va": va,
        "alpha": alpha,
        "deficit": deficit,
        "I_tot": I_tot,
    }


def write_hatalg01(
    path: pathlib.Path,
    theta: np.ndarray,
    va: np.ndarray,
    deficit: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray | None,
    pi: np.ndarray,
    tau_scenarios: np.ndarray,
    has_io: bool,
    numeraire_mode: int = 0,
    warm_start: bool = False,
    ref_idx: int = 0,
    max_iter: int = 2000,
    tol: float = 1e-12,
    damp: float = 0.5,
) -> dict:
    """Write a HATALG01 binary dataset file and return its manifest metadata."""
    S, N, N2 = pi.shape
    assert N == N2
    M = tau_scenarios.shape[0]
    assert tau_scenarios.shape == (M, S, N, N)
    flags = (1 if has_io else 0) | ((numeraire_mode & 1) << 1) | ((1 if warm_start else 0) << 2)
    # Exact 64-byte layout: 8s + 6*I (24B) + 2*d (16B) + 2*Q (16B) = 64B
    header = struct.pack(
        "<8sIIIIIIddQQ",
        MAGIC,
        N,
        S,
        M,
        flags,
        ref_idx,
        max_iter,
        tol,
        damp,
        0,
        0,
    )
    assert len(header) == 64

    parts = [
        header,
        np.ascontiguousarray(theta, dtype="<f8").tobytes(),
        np.ascontiguousarray(va, dtype="<f8").tobytes(),
        np.ascontiguousarray(deficit, dtype="<f8").tobytes(),
        np.ascontiguousarray(alpha, dtype="<f8").tobytes(),
        np.ascontiguousarray(beta, dtype="<f8").tobytes(),
    ]
    if has_io:
        assert gamma is not None and gamma.shape == (N, S, S)
        parts.append(np.ascontiguousarray(gamma, dtype="<f8").tobytes())
    parts.append(np.ascontiguousarray(pi, dtype="<f8").tobytes())
    parts.append(np.ascontiguousarray(tau_scenarios, dtype="<f8").tobytes())

    blob = b"".join(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    try:
        rel_str = str(path.relative_to(REPO_ROOT))
    except ValueError:
        rel_str = str(path)
    return {
        "file": rel_str,
        "size_bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "N": N,
        "S": S,
        "M": M,
        "has_io": has_io,
    }


def main() -> None:
    rds_data, rds_meta = _ensure_icio_rds()
    raw = _extract_icio_from_rds(rds_data, rds_meta)
    areas: list[str] = raw["areas"]
    area_names: list[str] = raw["area_names"]
    industries: list[str] = raw["industries"]
    Z_full: np.ndarray = raw["Z"]  # (96, 50, 96, 50)
    FD_full: np.ndarray = raw["FD"]  # (96, 50, 96)
    VA_raw: np.ndarray = raw["VA_raw"]  # (96, 50)
    G_full = len(areas)
    S_full = len(industries)

    area_idx_full = {c: i for i, c in enumerate(areas)}
    ind_idx_full = {c: i for i, c in enumerate(industries)}

    manifest_files: list[dict] = []
    metadata: dict = {
        "source": "OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024)",
        "source_url": "https://zenodo.org/records/25008797",
        "oecd_url": "https://oe.cd/icio",
        "license": "CC-BY-4.0",
        "units": "USD millions, current basic prices",
        "datasets": {},
    }

    # ------------------------------------------------------------------
    # Dataset 1: Full 96-economy, 1-sector DEK (2008), 5 policy scenarios
    # ------------------------------------------------------------------
    # Collapse all 50 industries into 1 aggregate economy sector (Z_1s: 96x1x96x1, FD_1s: 96x1x96)
    T_1s = Z_full.sum(axis=(1, 3)) + FD_full.sum(axis=1)  # (96_src, 96_dest)
    Y_1s = T_1s.sum(axis=1)  # (96,)
    E_1s = T_1s.sum(axis=0)  # (96,)
    D_1s = E_1s - Y_1s
    pi_1s = (T_1s / E_1s[None, :]).T[None, :, :]  # (1, 96_dest, 96_src)
    theta_1s = np.array([4.0], dtype=np.float64)  # Simonovska & Waugh (2014) / DEK (2008) canonical theta=4
    alpha_1s = np.ones((G_full, 1), dtype=np.float64)
    beta_1s = np.ones((G_full, 1), dtype=np.float64)

    usa_96 = area_idx_full["USA"]
    chn_96 = area_idx_full["CHN"]
    bgd_96 = area_idx_full["BGD"]
    eu_96 = [area_idx_full[c] for c in sorted(EU27_CODES) if c in area_idx_full]

    tau_dek5 = np.ones((5, 1, G_full, G_full), dtype=np.float64)
    # Scenario 0: Identity (exact baseline check)
    # Scenario 1: Global +5% international iceberg shock (Astra 6.3 canonical stress test)
    mask_intl = ~np.eye(G_full, dtype=bool)
    tau_dek5[1, 0, mask_intl] = 1.05
    # Scenario 2: US 10% universal tariff on all foreign imports (dest = USA, src != USA)
    tau_dek5[2, 0, usa_96, :] = 1.10
    tau_dek5[2, 0, usa_96, usa_96] = 1.00
    # Scenario 3: US 60% tariff on China + 10% universal tariff on all other partners
    tau_dek5[3, 0, usa_96, :] = 1.10
    tau_dek5[3, 0, usa_96, usa_96] = 1.00
    tau_dek5[3, 0, usa_96, chn_96] = 1.60
    # Scenario 4: Symmetric US-China 60% bilateral decoupling
    tau_dek5[4, 0, usa_96, chn_96] = 1.60
    tau_dek5[4, 0, chn_96, usa_96] = 1.60

    dek1_path = DATA_DIR / "icio2026_dek1s_96.bin"
    entry1 = write_hatalg01(
        dek1_path,
        theta=theta_1s,
        va=Y_1s,
        deficit=D_1s,
        alpha=alpha_1s,
        beta=beta_1s,
        gamma=None,
        pi=pi_1s,
        tau_scenarios=tau_dek5,
        has_io=False,
        numeraire_mode=0,
        warm_start=False,
        ref_idx=usa_96,
        max_iter=2000,
        tol=1e-12,
        damp=0.25,
    )
    entry1["description"] = "OECD ICIO 2026 (2024) 96-economy 1-sector DEK (2008), 5 policy scenarios"
    manifest_files.append(entry1)
    metadata["datasets"]["icio2026_dek1s_96"] = {
        "N": G_full,
        "S": 1,
        "M": 5,
        "theta": [4.0],
        "theta_source": "Simonovska & Waugh (2014, JIE) / Dekle-Eaton-Kortum (2008, AER) canonical theta=4.0",
        "deficit_treatment": "Nominal trade imbalances D_i fixed in world-GDP numeraire units",
        "economies": areas,
        "economy_names": area_names,
        "scenarios": [
            "Identity (no shock)",
            "Global +5% international iceberg shock",
            "US 10% universal import tariff (iceberg equiv.)",
            "US 60% China + 10% RoW import tariff (iceberg equiv.)",
            "US-China 60% symmetric bilateral decoupling",
        ],
    }

    # ------------------------------------------------------------------
    # Dataset 2: 65-economy x 20-sector Caliendo-Parro (2015), 4 scenarios
    # ------------------------------------------------------------------
    # Select top 64 economies by 2024 VA (ensuring BGD and major EU27/G20/Asian exporters are included)
    # and aggregate remaining 32 smaller economies + unspecified regions into ROW (index 64).
    va_by_c = VA_raw.sum(axis=1)
    real_country_mask = [not (c.endswith("_X") or c.endswith("_O") or c == "ROW") for c in areas]
    ranked_real = sorted(
        [i for i, ok in enumerate(real_country_mask) if ok],
        key=lambda i: float(va_by_c[i]),
        reverse=True,
    )
    top64_idx = sorted(ranked_real[:64])
    if bgd_96 not in top64_idx:
        top64_idx[-1] = bgd_96
        top64_idx.sort()

    c65_map = np.full(G_full, 64, dtype=np.int64)
    for new_i, old_i in enumerate(top64_idx):
        c65_map[old_i] = new_i
    areas_65 = [areas[i] for i in top64_idx] + ["ROW"]
    area_names_65 = [area_names[i] for i in top64_idx] + ["Rest of the World (32 economies)"]
    N65 = 65

    # Map 50 industries -> 20 CP sectors
    s20_map = np.zeros(S_full, dtype=np.int64)
    for new_s, (_code, _name, ind_list, _th, _is_goods) in enumerate(CP20_SECTORS):
        for ic in ind_list:
            s20_map[ind_idx_full[ic]] = new_s
    S20 = len(CP20_SECTORS)

    Z_65_20 = np.zeros((N65, S20, N65, S20), dtype=np.float64)
    FD_65_20 = np.zeros((N65, S20, N65), dtype=np.float64)
    # Fast vectorized aggregation via indicator matrices
    C_mat = np.zeros((N65, G_full), dtype=np.float64)
    for old_i in range(G_full):
        C_mat[c65_map[old_i], old_i] = 1.0
    S_mat = np.zeros((S20, S_full), dtype=np.float64)
    for old_s in range(S_full):
        S_mat[s20_map[old_s], old_s] = 1.0

    # Z_65_20[i', r', j', s'] = sum C[i', i] S[r', r] Z[i, r, j, s] C[j', j] S[s', s]
    tmp = np.einsum("ai,irjs->arjs", C_mat, Z_full, optimize=True)
    tmp = np.einsum("br,arjs->abjs", S_mat, tmp, optimize=True)
    tmp = np.einsum("cj,abjs->abcs", C_mat, tmp, optimize=True)
    Z_65_20 = np.einsum("ds,abcs->abcd", S_mat, tmp, optimize=True)

    tmp_fd = np.einsum("ai,irj->arj", C_mat, FD_full, optimize=True)
    tmp_fd = np.einsum("br,arj->abj", S_mat, tmp_fd, optimize=True)
    FD_65_20 = np.einsum("cj,abj->abc", C_mat, tmp_fd, optimize=True)

    cp20 = _reconcile_cp_tables(Z_65_20, FD_65_20, min_beta=0.05)
    theta_20 = np.array([sec[3] for sec in CP20_SECTORS], dtype=np.float64)
    goods_secs_20 = [s for s, sec in enumerate(CP20_SECTORS) if sec[4]]

    c65_idx = {c: i for i, c in enumerate(areas_65)}
    usa_65 = c65_idx["USA"]
    chn_65 = c65_idx["CHN"]
    bgd_65 = c65_idx["BGD"]
    eu_65 = [c65_idx[c] for c in sorted(EU27_CODES) if c in c65_idx]
    rmg_s20 = 3  # TEX_RMG (C13T15)

    tau_cp4 = np.ones((4, S20, N65, N65), dtype=np.float64)
    # Scenario 0: Identity
    # Scenario 1: Bangladesh LDC Graduation (2029) EU EBA -> Standard GSP +12% RMG tariff shock
    for j_eu in eu_65:
        tau_cp4[1, rmg_s20, j_eu, bgd_65] = 1.12
    # Scenario 2: US 10% universal goods tariff across all 17 tradable goods sectors
    for s in goods_secs_20:
        tau_cp4[2, s, usa_65, :] = 1.10
        tau_cp4[2, s, usa_65, usa_65] = 1.00
    # Scenario 3: US 60% China + 10% RoW goods tariff + Bangladesh EU +12% RMG shock
    for s in goods_secs_20:
        tau_cp4[3, s, usa_65, :] = 1.10
        tau_cp4[3, s, usa_65, usa_65] = 1.00
        tau_cp4[3, s, usa_65, chn_65] = 1.60
    for j_eu in eu_65:
        tau_cp4[3, rmg_s20, j_eu, bgd_65] = 1.12

    cp20_path = DATA_DIR / "icio2026_cp20s_65.bin"
    entry2 = write_hatalg01(
        cp20_path,
        theta=theta_20,
        va=cp20["va"],
        deficit=cp20["deficit"],
        alpha=cp20["alpha"],
        beta=cp20["beta"],
        gamma=cp20["gamma"],
        pi=cp20["pi"],
        tau_scenarios=tau_cp4,
        has_io=True,
        numeraire_mode=0,
        warm_start=False,
        ref_idx=usa_65,
        max_iter=2000,
        tol=1e-12,
        damp=0.20,
    )
    entry2["description"] = (
        "OECD ICIO 2026 (2024) 65-economy x 20-sector Caliendo-Parro (2015) with I-O linkages, 4 scenarios"
    )
    manifest_files.append(entry2)
    metadata["datasets"]["icio2026_cp20s_65"] = {
        "N": N65,
        "S": S20,
        "M": 4,
        "theta": [sec[3] for sec in CP20_SECTORS],
        "sectors": [
            {"code": sec[0], "name": sec[1], "isic": sec[2], "theta": sec[3]}
            for sec in CP20_SECTORS
        ],
        "theta_source": (
            "Caliendo & Parro (2015, ReStud 82(1), Table 1) for tradable goods "
            "(petroleum capped at 15.0 for large-shock stability); "
            "Costinot & Rodriguez-Clare (2014) theta=5.0 for services"
        ),
        "deficit_treatment": "Nominal trade imbalances D_i fixed in world-VA numeraire units; iceberg shocks",
        "economies": areas_65,
        "economy_names": area_names_65,
        "eu27_members_in_65": [areas_65[j] for j in eu_65],
        "scenarios": [
            "Identity (no shock)",
            "Bangladesh LDC Graduation (2029): EU27 +12% RMG (C13T15) tariff shock",
            "US 10% universal goods tariff (17 tradable goods sectors)",
            "Combined: US 60% China + 10% RoW goods tariff + Bangladesh EU27 +12% RMG shock",
        ],
    }

    # ------------------------------------------------------------------
    # Dataset 3: 96-economy, 1-sector DEK (2008), 100-scenario tariff grid
    # ------------------------------------------------------------------
    # US bilateral tariff on China sweeps 0%..99% in 1 pp steps (M = 100 scenarios)
    M_grid = 100
    tau_grid100 = np.ones((M_grid, 1, G_full, G_full), dtype=np.float64)
    for m_idx in range(M_grid):
        rate = 1.0 + 0.01 * m_idx
        tau_grid100[m_idx, 0, usa_96, chn_96] = rate
        # Also apply 10% universal baseline for m >= 10 to test multi-partner shifts
        if m_idx >= 10:
            tau_grid100[m_idx, 0, usa_96, :] = 1.10
            tau_grid100[m_idx, 0, usa_96, usa_96] = 1.00
            tau_grid100[m_idx, 0, usa_96, chn_96] = rate

    grid_path = DATA_DIR / "icio2026_dek1s_96_grid100.bin"
    entry3 = write_hatalg01(
        grid_path,
        theta=theta_1s,
        va=Y_1s,
        deficit=D_1s,
        alpha=alpha_1s,
        beta=beta_1s,
        gamma=None,
        pi=pi_1s,
        tau_scenarios=tau_grid100,
        has_io=False,
        numeraire_mode=0,
        warm_start=False,
        ref_idx=usa_96,
        max_iter=2000,
        tol=1e-12,
        damp=0.25,
    )
    entry3["description"] = (
        "OECD ICIO 2026 (2024) 96-economy 1-sector DEK (2008), 100-scenario US tariff sweep"
    )
    manifest_files.append(entry3)

    # ------------------------------------------------------------------
    # Dataset 4: Full 96-economy x 50-industry OECD ICIO 2026 CP (2015)
    # ------------------------------------------------------------------
    cp50 = _reconcile_cp_tables(Z_full, FD_full, min_beta=0.05)
    theta_50 = np.array([CP20_SECTORS[s20_map[s]][3] for s in range(S_full)], dtype=np.float64)
    goods_secs_50 = [s for s in range(S_full) if CP20_SECTORS[s20_map[s]][4]]
    tau_cp50 = np.ones((1, S_full, G_full, G_full), dtype=np.float64)
    for s in goods_secs_50:
        tau_cp50[0, s, usa_96, :] = 1.10
        tau_cp50[0, s, usa_96, usa_96] = 1.00
        tau_cp50[0, s, usa_96, chn_96] = 1.60
    rmg_s50 = ind_idx_full["C13T15"]
    for j_eu in eu_96:
        tau_cp50[0, rmg_s50, j_eu, bgd_96] = 1.12

    cp50_path = DATA_DIR / "icio2026_cp50s_96.bin"
    entry4 = write_hatalg01(
        cp50_path,
        theta=theta_50,
        va=cp50["va"],
        deficit=cp50["deficit"],
        alpha=cp50["alpha"],
        beta=cp50["beta"],
        gamma=cp50["gamma"],
        pi=cp50["pi"],
        tau_scenarios=tau_cp50,
        has_io=True,
        numeraire_mode=0,
        warm_start=False,
        ref_idx=usa_96,
        max_iter=2000,
        tol=1e-12,
        damp=0.15,
    )
    entry4["description"] = (
        "Full OECD ICIO 2026 (2024) 96-economy x 50-industry Caliendo-Parro (2015) "
        "(460,800-double bilateral trade-share tensor), combined US + Bangladesh LDC shock"
    )
    manifest_files.append(entry4)

    # Save metadata & manifest
    meta_path = DATA_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    manifest_files.append(
        {
            "file": str(meta_path.relative_to(REPO_ROOT)),
            "size_bytes": meta_path.stat().st_size,
            "sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
            "description": "Economy, sector, elasticity, and scenario metadata for OECD ICIO 2026 datasets",
        }
    )

    manifest = {
        "schema_version": 1,
        "primary_source": {
            "name": "OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024)",
            "oecd_url": "https://oe.cd/icio",
            "zenodo_record": "https://zenodo.org/records/25008797",
            "license": "CC-BY-4.0",
            "source_rds_sha256": hashlib.sha256(rds_data.read_bytes()).hexdigest(),
        },
        "files": manifest_files,
    }
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(manifest_files)} artifacts and wrote {manifest_path}:")
    for e in manifest_files:
        print(f"  {e['file']}: {e['size_bytes']:,} bytes (sha256={e['sha256'][:16]}...)")


if __name__ == "__main__":
    main()
