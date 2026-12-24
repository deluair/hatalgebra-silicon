"""Build verified primary-source HATALG01 binary datasets from OECD ICIO 2026 (year 2024).

Primary data source:
  OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024, 96 economies x 50 ISIC Rev.4
  industries, USD millions, basic prices, https://oe.cd/icio), accessed via Lila Ballav Bhusal's
  third-party R/RDS repackaging under CC-BY-4.0 at Zenodo record 25008797
  (https://zenodo.org/records/25008797). Requires `Rscript` on PATH to extract IEEE-754 FP64 tables.

Produces:
  1. data/icio2026_dek1s_96.bin         -- Full 96-economy, 1-sector DEK (2008) calibrated in exact
                                           Leontief Trade-in-Value-Added (TiVA, world GDP = $105.97T),
                                           5 illustrative iceberg scenarios
  2. data/icio2026_cp20s_70.bin         -- 70-economy (ALL 27 EU27 members + BGD + top 41 + ROW) x
                                           20-sector Caliendo-Parro (2015) with full I-O linkages,
                                           4 illustrative iceberg scenarios
  3. data/icio2026_dek1s_96_grid100.bin -- Full 96-economy, 1-sector DEK (2008, TiVA VA), 100-scenario
                                           US tariff grid sweep (0% to 99% in 1 pp increments)
  4. data/icio2026_cp50s_96.bin         -- Full 96-economy x 50-industry OECD ICIO 2026 Caliendo-Parro
                                           (460,800-double share tensor), combined US + BGD EU27 shock
  5. data/metadata.json                 -- Economy/sector labels, elasticity crosswalks, scenario notes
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
# Published Zenodo record 25008797 MD5 checksums (verified against Zenodo API)
RDS_DATA_MD5 = "c779f45c0907512e7e26ad492084ae9e"
RDS_META_MD5 = "a5f248737a4165528009ad5615221263"

MAGIC = b"HATALG01"

EU27_CODES = {
    "AUT", "BEL", "BGR", "CYP", "CZE", "DEU", "DNK", "ESP", "EST",
    "FIN", "FRA", "GRC", "HRV", "HUN", "IRL", "ITA", "LTU", "LUX",
    "LVA", "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "SWE",
}

# 20 canonical Caliendo-Parro (2015) sectors aggregating all 50 OECD ICIO 2026 ISIC Rev.4 industries.
# ALL tradable goods elasticities come consistently from ONE column:
#   Caliendo & Parro (2015, ReStud 82(1), Table 1, Full Sample column).
# Every ISIC Rev.4 crosswalk/aggregation or cap is documented per sector below:
#   - WOOD_PAP: arithmetic mean of CP Full Sample Wood (10.83) and Paper (9.07) = 9.95
#               (in CP50, C16=10.83 and C17_18=9.07 are assigned individually).
#   - PETRO:    CP Full Sample Petroleum is 51.08; capped at 15.00 for large-shock numerical stability.
#   - PHARMA:   ISIC Rev.4 C21 split of CP ISIC Rev.3 Chemicals (24) -> 4.75.
#   - PLAST_MIN: arithmetic mean of CP Full Sample Plastic (1.66) and Minerals (2.76) = 2.21
#               (in CP50, C22=1.66 and C23=2.76 are assigned individually).
#   - ELECTRON: ISIC Rev.4 C26 combines CP Office (12.79), Communication (7.07), and Medical (8.98)
#               -> arithmetic mean (12.79 + 7.07 + 8.98) / 3 = 9.61.
#   - Services (UTIL_CON, TRD_TRN, FIN_SVC): Costinot & Rodriguez-Clare (2014, Handbook Vol. 4)
#               benchmark theta = 5.00 (CP 2015 treats services as nontradable).
CP20_SECTORS: list[tuple[str, str, list[str], float, bool, str]] = [
    ("AGR", "Agriculture, forestry & fishing", ["A01", "A02", "A03"], 8.11, True,
     "CP 2015 Table 1 Full Sample: Agriculture (8.11)"),
    ("MIN", "Mining & quarrying", ["B05", "B06", "B07", "B08", "B09"], 15.72, True,
     "CP 2015 Table 1 Full Sample: Mining (15.72)"),
    ("FOOD", "Food, beverages & tobacco", ["C10T12"], 2.55, True,
     "CP 2015 Table 1 Full Sample: Food (2.55)"),
    ("TEX_RMG", "Textiles, wearing apparel & leather (C13T15)", ["C13T15"], 5.56, True,
     "CP 2015 Table 1 Full Sample: Textile (5.56; 99%-sample sensitivity = 8.10)"),
    ("WOOD_PAP", "Wood, paper & printing", ["C16", "C17_18"], 9.95, True,
     "Mean of CP 2015 Full Sample Wood (10.83) & Paper (9.07); split in CP50"),
    ("PETRO", "Coke & refined petroleum", ["C19"], 15.00, True,
     "CP 2015 Full Sample Petroleum (51.08) capped at 15.00 for large-shock stability"),
    ("CHEM", "Chemicals & chemical products", ["C20"], 4.75, True,
     "CP 2015 Table 1 Full Sample: Chemicals (4.75)"),
    ("PHARMA", "Basic pharmaceuticals", ["C21"], 4.75, True,
     "Mapped to CP 2015 Full Sample Chemicals (4.75; ISIC Rev.4 split of ISIC Rev.3 div. 24)"),
    ("PLAST_MIN", "Rubber, plastics & non-metallic minerals", ["C22", "C23"], 2.21, True,
     "Mean of CP 2015 Full Sample Plastic (1.66) & Minerals (2.76); split in CP50"),
    ("METALS", "Basic iron, steel & non-ferrous metals", ["C24A", "C24B"], 7.99, True,
     "CP 2015 Table 1 Full Sample: Basic metals (7.99)"),
    ("FABMET", "Fabricated metal products", ["C25"], 4.30, True,
     "CP 2015 Table 1 Full Sample: Metal products (4.30)"),
    ("ELECTRON", "Computer, electronic & optical products", ["C26"], 9.61, True,
     "Mean of CP 2015 Full Sample Office (12.79), Communication (7.07) & Medical (8.98)"),
    ("ELEC_EQ", "Electrical equipment", ["C27"], 10.60, True,
     "CP 2015 Table 1 Full Sample: Electrical (10.60)"),
    ("MACH", "Machinery & equipment n.e.c.", ["C28"], 1.52, True,
     "CP 2015 Table 1 Full Sample: Machinery (1.52)"),
    ("AUTO", "Motor vehicles & trailers", ["C29"], 1.01, True,
     "CP 2015 Table 1 Full Sample: Auto (1.01)"),
    ("OTHTRANS", "Ships & other transport equipment", ["C301", "C302T309"], 0.37, True,
     "CP 2015 Table 1 Full Sample: Other transport (0.37)"),
    ("OTHMFG", "Furniture & other manufacturing", ["C31T33"], 5.00, True,
     "CP 2015 Table 1 Full Sample: Other (5.00)"),
    ("UTIL_CON", "Utilities & construction", ["D", "E", "F"], 5.00, False,
     "Costinot & Rodriguez-Clare (2014) services benchmark (5.00)"),
    ("TRD_TRN", "Wholesale/retail trade, transport & hospitality",
     ["G", "H49", "H50", "H51", "H52", "H53", "I"], 5.00, False,
     "Costinot & Rodriguez-Clare (2014) services benchmark (5.00)"),
    ("FIN_SVC", "ICT, finance, real estate, business & public services",
     ["J58T60", "J61", "J62_63", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"], 5.00, False,
     "Costinot & Rodriguez-Clare (2014) services benchmark (5.00)"),
]

# Exact unaveraged CP 2015 Full Sample industry overrides for the 50-industry OECD ICIO dataset
CP50_INDUSTRY_THETA_OVERRIDES: dict[str, float] = {
    "C16": 10.83,     # Wood
    "C17_18": 9.07,   # Paper & printing
    "C22": 1.66,      # Rubber & plastics
    "C23": 2.76,      # Non-metallic minerals
}


def _verify_md5(path: pathlib.Path, expected_md5: str) -> None:
    actual = hashlib.md5(path.read_bytes()).hexdigest()
    if actual != expected_md5:
        raise RuntimeError(
            f"MD5 mismatch for {path}: actual={actual}, expected={expected_md5}"
        )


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
    _verify_md5(rds_data, RDS_DATA_MD5)
    _verify_md5(rds_meta, RDS_META_MD5)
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
# Exclude INVNT (changes in inventories) and clamp any remaining negative final demand entries to 0
keep_fd <- meta$fd_type != "INVNT"
FD_raw <- m$FD[, keep_fd]
n_neg_fd <- sum(FD_raw < 0)
n_neg_z <- sum(m$Z < 0)
FD_pos <- pmax(FD_raw, 0)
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
    paste0(
      '{{"areas": [%s], "area_names": [%s], "industries": [%s], "industry_names": [%s], ',
      '"G": %d, "N": %d, "n_neg_fd_clamped": %d, "n_neg_z": %d}}'
    ),
    paste(sprintf('"%s"', areas), collapse=","),
    paste(sprintf('"%s"', gsub('"', '\\\\"', area_names)), collapse=","),
    paste(sprintf('"%s"', inds), collapse=","),
    paste(sprintf('"%s"', gsub('"', '\\\\"', ind_names)), collapse=","),
    G, N, n_neg_fd, n_neg_z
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
            "n_neg_fd_clamped": int(meta["n_neg_fd_clamped"]),
            "n_neg_z": int(meta["n_neg_z"]),
            "Z": Z,
            "FD": FD,
            "VA_raw": VA_raw,
        }


def _reconcile_cp_tables(
    Z_4d: np.ndarray,
    FD_3d: np.ndarray,
    min_beta: float = 0.05,
) -> dict:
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

    # Enforce beta >= min_beta on every active (j, s) cell.
    # On cells where intermediate inputs exceed (1 - min_beta) * output (29 of 4,800 cells in
    # raw 50-sector ICIO, of which 7 exceed 100% of non-inventory output), rescale column Z[:, :, j, s]
    # and move the removed residual to origin-destination final demand so origin gross output is exact.
    Y = Z.sum(axis=(2, 3)) + FD.sum(axis=2)  # (N, S)
    M_tot = Z.sum(axis=(0, 1))  # (N, S)
    n_exceed_100 = int(np.sum((Y > 0.0) & (M_tot > Y)))
    n_va_floor = 0
    for j in range(N):
        for s in range(S):
            if Y[j, s] > 0.0 and M_tot[j, s] > (1.0 - min_beta) * Y[j, s]:
                n_va_floor += 1
                scale = (1.0 - min_beta) * Y[j, s] / M_tot[j, s]
                delta = Z[:, :, j, s] * (1.0 - scale)
                Z[:, :, j, s] *= scale
                FD[:, :, j] += delta

    # Recompute exact bilateral trade flows T[s, j, i] = sales from source i to dest j in sector s
    T = Z.sum(axis=3).transpose(1, 2, 0) + FD.transpose(1, 2, 0)  # (S, N_dest, N_src)
    Y_out = T.sum(axis=1).T  # (N, S): gross output of (i, s)
    E_sec = T.sum(axis=2).T  # (N, S): total expenditure of (j, s)

    pi = np.zeros((S, N, N), dtype=np.float64)
    for s in range(S):
        for j in range(N):
            if E_sec[j, s] > 0.0:
                pi[s, j, :] = T[s, j, :] / E_sec[j, s]
            else:
                pi[s, j, j] = 1.0

    # Input-output shares gamma[j, s, r] = M[j, r, s] / Y_out[j, s]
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

    va = (beta * Y_out).sum(axis=1)  # (N,)
    FD_js = FD.sum(axis=0).T  # (N, S)
    I_tot = FD_js.sum(axis=1)  # (N,)
    alpha = FD_js / I_tot[:, None]
    deficit = I_tot - va  # exact sum(deficit) == 0

    assert np.all(va > 0.0), f"Non-positive VA found: min={va.min()}"
    assert np.all(beta > 0.0), f"Non-positive beta found: min={beta.min()}"
    assert abs(float(deficit.sum())) / float(va.sum()) < 1e-13, f"Deficit sum != 0: {deficit.sum()}"
    assert float(np.max(np.abs(pi.sum(axis=2) - 1.0))) < 1e-14
    assert float(np.max(np.abs(alpha.sum(axis=1) - 1.0))) < 1e-14
    assert float(np.max(np.abs(beta + gamma.sum(axis=2) - 1.0))) < 1e-14

    return {
        "Z_rec": Z,
        "FD_rec": FD,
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
        "n_exceed_100": n_exceed_100,
        "n_va_floor": n_va_floor,
    }


def _compute_leontief_tiva(cp50: dict) -> np.ndarray:
    """Compute exact 96x96 bilateral Trade-in-Value-Added matrix TiVA[i_src, j_dest].

    Solves (I - A) X_fd = FD_rec, then weights origin (i, r) output by value-added share beta[i, r]
    and sums over origin sectors r. Satisfies:
      - TiVA >= 0 everywhere
      - sum_j TiVA[i, j] == VA[i]  (exact reconciled GDP, world total = $105.973T)
      - sum_i TiVA[i, j] == I_tot[j] = VA[j] + D[j]
    """
    Z_rec = cp50["Z_rec"]
    FD_rec = cp50["FD_rec"]
    Y_out = cp50["Y_out"]
    beta = cp50["beta"]
    G, S = Y_out.shape

    Y_flat = Y_out.reshape(G * S)
    Z_flat = Z_rec.reshape(G * S, G * S)
    FD_flat = FD_rec.reshape(G * S, G)
    A = np.zeros_like(Z_flat)
    nz = Y_flat > 0.0
    A[:, nz] = Z_flat[:, nz] / Y_flat[None, nz]
    X_fd = np.linalg.solve(np.eye(G * S) - A, FD_flat)
    VA_emb = (beta.reshape(G * S)[:, None] * X_fd).reshape(G, S, G)
    TiVA = np.maximum(VA_emb.sum(axis=1), 0.0)  # (G_src, G_dest)
    assert float(np.max(np.abs(TiVA.sum(axis=1) - cp50["va"]))) < 1e-6
    assert float(np.max(np.abs(TiVA.sum(axis=0) - cp50["I_tot"]))) < 1e-6
    return TiVA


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

    # Reconcile full 96x50 table first so DEK (TiVA) and CP50 share identical reconciled VA ($105.973T)
    cp50 = _reconcile_cp_tables(Z_full, FD_full, min_beta=0.05)

    manifest_files: list[dict] = []
    metadata: dict = {
        "source": "OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024)",
        "repackaging": (
            "Third-party R/RDS repackaging by Lila Ballav Bhusal (Yokohama National University), "
            "Zenodo record 25008797 (https://zenodo.org/records/25008797), CC-BY-4.0"
        ),
        "source_url": "https://zenodo.org/records/25008797",
        "oecd_url": "https://oe.cd/icio",
        "license": "CC-BY-4.0",
        "units": "USD millions, current basic prices",
        "accounting_reconciliation": {
            "inventory_changes_excluded": True,
            "negative_non_invnt_fd_cells_clamped": raw["n_neg_fd_clamped"],
            "negative_intermediate_cells": raw["n_neg_z"],
            "raw_50s_intermediate_exceeds_output_cells": cp50["n_exceed_100"],
            "raw_50s_va_floor_cells_beta_lt_0_05": cp50["n_va_floor"],
            "world_value_added_usd_trillions": round(float(cp50["va"].sum()) / 1e6, 6),
            "world_gross_output_usd_trillions": round(float(cp50["Y_out"].sum()) / 1e6, 6),
        },
        "datasets": {},
    }

    usa_96 = area_idx_full["USA"]
    chn_96 = area_idx_full["CHN"]
    bgd_96 = area_idx_full["BGD"]
    eu_96 = [area_idx_full[c] for c in sorted(EU27_CODES) if c in area_idx_full]
    assert len(eu_96) == 27, f"Expected all 27 EU members in ICIO 2026, got {len(eu_96)}"

    # ------------------------------------------------------------------
    # Dataset 1: Full 96-economy, 1-sector DEK (2008) in exact TiVA Value Added ($105.973T)
    # ------------------------------------------------------------------
    TiVA_1s = _compute_leontief_tiva(cp50)  # (96_src, 96_dest)
    Y_1s = TiVA_1s.sum(axis=1)  # exact reconciled value added (world GDP = $105.973T)
    E_1s = TiVA_1s.sum(axis=0)  # exact final expenditure
    D_1s = E_1s - Y_1s          # exact trade deficit (sum == 0)
    pi_1s = (TiVA_1s / E_1s[None, :]).T[None, :, :]  # (1, 96_dest, 96_src)
    theta_1s = np.array([4.0], dtype=np.float64)  # Simonovska & Waugh (2014, JIE); DEK 2008 used 8.28
    alpha_1s = np.ones((G_full, 1), dtype=np.float64)
    beta_1s = np.ones((G_full, 1), dtype=np.float64)

    tau_dek5 = np.ones((5, 1, G_full, G_full), dtype=np.float64)
    # Scenario 0: Identity (exact baseline check)
    # Scenario 1: Global +5% international iceberg trade-cost shock (uniform friction benchmark)
    mask_intl = ~np.eye(G_full, dtype=bool)
    tau_dek5[1, 0, mask_intl] = 1.05
    # Scenario 2: US 10% universal iceberg import shock (dest = USA, src != USA)
    tau_dek5[2, 0, usa_96, :] = 1.10
    tau_dek5[2, 0, usa_96, usa_96] = 1.00
    # Scenario 3: US 60% China + 10% RoW iceberg import shock
    tau_dek5[3, 0, usa_96, :] = 1.10
    tau_dek5[3, 0, usa_96, usa_96] = 1.00
    tau_dek5[3, 0, usa_96, chn_96] = 1.60
    # Scenario 4: Symmetric US-China 60% bilateral iceberg decoupling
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
    entry1["description"] = (
        "OECD ICIO 2026 (2024) 96-economy 1-sector DEK (2008) in Leontief TiVA value added "
        "(world GDP = $105.97T), 5 illustrative iceberg scenarios"
    )
    manifest_files.append(entry1)
    metadata["datasets"]["icio2026_dek1s_96"] = {
        "N": G_full,
        "S": 1,
        "M": 5,
        "calibration": (
            "Exact Leontief Trade-in-Value-Added (TiVA = V (I-A)^-1 FD) from reconciled 96x50 "
            "OECD ICIO 2026; world VA = $105.973T (beta = 1)"
        ),
        "theta": [4.0],
        "theta_source": (
            "Simonovska & Waugh (2014, JIE) benchmark theta = 4.0 "
            "(Dekle, Eaton & Kortum 2008, IMF Staff Papers used theta = 8.28)"
        ),
        "deficit_treatment": (
            "Nominal trade imbalances D_i fixed in world-VA numeraire units "
            "(note: fixed nominal deficits make real welfare slightly numeraire-dependent)"
        ),
        "economies": areas,
        "economy_names": area_names,
        "scenarios": [
            "Identity (no shock)",
            "Global +5% international iceberg trade-cost shock",
            "US 10% universal import iceberg shock (no tariff rebate)",
            "US 60% China + 10% RoW import iceberg shock (no tariff rebate)",
            "US-China 60% symmetric bilateral iceberg decoupling",
        ],
    }

    # ------------------------------------------------------------------
    # Dataset 2: 70-economy (ALL 27 EU27 + BGD + top 41 + ROW) x 20-sector CP (2015), 4 scenarios
    # ------------------------------------------------------------------
    va_by_c = VA_raw.sum(axis=1)
    mandatory_codes = EU27_CODES | {"BGD"}
    mandatory_idx = {area_idx_full[c] for c in mandatory_codes}
    real_country_mask = [not (c.endswith("_X") or c.endswith("_O") or c == "ROW") for c in areas]
    remaining_real = sorted(
        [i for i, ok in enumerate(real_country_mask) if ok and i not in mandatory_idx],
        key=lambda i: float(va_by_c[i]),
        reverse=True,
    )
    # 28 mandatory (27 EU27 + BGD) + 41 largest other economies = 69 named + ROW = 70 economies
    top69_idx = sorted(mandatory_idx | set(remaining_real[: 69 - len(mandatory_idx)]))
    assert len(top69_idx) == 69

    c70_map = np.full(G_full, 69, dtype=np.int64)
    for new_i, old_i in enumerate(top69_idx):
        c70_map[old_i] = new_i
    n_in_row = G_full - len(top69_idx)
    areas_70 = [areas[i] for i in top69_idx] + ["ROW"]
    area_names_70 = [area_names[i] for i in top69_idx] + [f"Rest of the World ({n_in_row} ICIO areas)"]
    N70 = 70

    # Map 50 industries -> 20 CP sectors
    s20_map = np.zeros(S_full, dtype=np.int64)
    for new_s, (_code, _name, ind_list, _th, _is_goods, _src) in enumerate(CP20_SECTORS):
        for ic in ind_list:
            s20_map[ind_idx_full[ic]] = new_s
    S20 = len(CP20_SECTORS)

    C_mat = np.zeros((N70, G_full), dtype=np.float64)
    for old_i in range(G_full):
        C_mat[c70_map[old_i], old_i] = 1.0
    S_mat = np.zeros((S20, S_full), dtype=np.float64)
    for old_s in range(S_full):
        S_mat[s20_map[old_s], old_s] = 1.0

    tmp = np.einsum("ai,irjs->arjs", C_mat, Z_full, optimize=True)
    tmp = np.einsum("br,arjs->abjs", S_mat, tmp, optimize=True)
    tmp = np.einsum("cj,abjs->abcs", C_mat, tmp, optimize=True)
    Z_70_20 = np.einsum("ds,abcs->abcd", S_mat, tmp, optimize=True)

    tmp_fd = np.einsum("ai,irj->arj", C_mat, FD_full, optimize=True)
    tmp_fd = np.einsum("br,arj->abj", S_mat, tmp_fd, optimize=True)
    FD_70_20 = np.einsum("cj,abj->abc", C_mat, tmp_fd, optimize=True)

    cp20 = _reconcile_cp_tables(Z_70_20, FD_70_20, min_beta=0.05)
    theta_20 = np.array([sec[3] for sec in CP20_SECTORS], dtype=np.float64)
    goods_secs_20 = [s for s, sec in enumerate(CP20_SECTORS) if sec[4]]

    c70_idx = {c: i for i, c in enumerate(areas_70)}
    usa_70 = c70_idx["USA"]
    chn_70 = c70_idx["CHN"]
    bgd_70 = c70_idx["BGD"]
    eu_70 = [c70_idx[c] for c in sorted(EU27_CODES)]
    assert len(eu_70) == 27
    rmg_s20 = 3  # TEX_RMG (C13T15: textiles, wearing apparel & leather)

    tau_cp4 = np.ones((4, S20, N70, N70), dtype=np.float64)
    # Scenario 0: Identity
    # Scenario 1: Illustrative Bangladesh post-LDC EU27 +12% MFN RMG (C13T15) iceberg shock
    #   UN graduation scheduled 24 Nov 2029; EU Reg. 2026/1395 3-yr EBA transition -> ~Nov 2032.
    #   +12% is EU MFN clothing rate (relevant if clothing safeguards suspend Standard GSP 9.6%).
    for j_eu in eu_70:
        tau_cp4[1, rmg_s20, j_eu, bgd_70] = 1.12
    # Scenario 2: Illustrative US 10% universal goods iceberg shock across 17 tradable goods sectors
    for s in goods_secs_20:
        tau_cp4[2, s, usa_70, :] = 1.10
        tau_cp4[2, s, usa_70, usa_70] = 1.00
    # Scenario 3: Combined US 60% CHN + 10% RoW goods + Bangladesh EU27 +12% C13T15 iceberg shock
    for s in goods_secs_20:
        tau_cp4[3, s, usa_70, :] = 1.10
        tau_cp4[3, s, usa_70, usa_70] = 1.00
        tau_cp4[3, s, usa_70, chn_70] = 1.60
    for j_eu in eu_70:
        tau_cp4[3, rmg_s20, j_eu, bgd_70] = 1.12

    cp20_path = DATA_DIR / "icio2026_cp20s_70.bin"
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
        ref_idx=usa_70,
        max_iter=2000,
        tol=1e-12,
        damp=0.20,
    )
    entry2["description"] = (
        "OECD ICIO 2026 (2024) 70-economy (all 27 EU27 + BGD + 41 + ROW) x 20-sector "
        "Caliendo-Parro (2015) with I-O linkages, 4 illustrative iceberg scenarios"
    )
    manifest_files.append(entry2)
    metadata["datasets"]["icio2026_cp20s_70"] = {
        "N": N70,
        "S": S20,
        "M": 4,
        "theta": [sec[3] for sec in CP20_SECTORS],
        "sectors": [
            {"code": sec[0], "name": sec[1], "isic": sec[2], "theta": sec[3], "source": sec[5]}
            for sec in CP20_SECTORS
        ],
        "theta_source": (
            "Caliendo & Parro (2015, ReStud 82(1), Table 1, Full Sample column) consistently "
            "across all 17 tradable goods sectors (with ISIC Rev.4 crosswalk averages for WOOD_PAP, "
            "PLAST_MIN, ELECTRON, PHARMA->CHEM, and PETRO capped at 15.00 from 51.08); "
            "Costinot & Rodriguez-Clare (2014) theta=5.00 for services"
        ),
        "deficit_treatment": (
            "Nominal trade imbalances D_i fixed in world-VA numeraire units; "
            "illustrative iceberg trade-cost shocks (no tariff-revenue rebating)"
        ),
        "economies": areas_70,
        "economy_names": area_names_70,
        "eu27_members_in_70": [areas_70[j] for j in eu_70],
        "eu27_count": len(eu_70),
        "va_floor_cells_beta_lt_0_05": cp20["n_va_floor"],
        "scenarios": [
            "Identity (no shock)",
            (
                "Illustrative iceberg shock: Bangladesh post-LDC EU27 +12% MFN RMG/textiles/leather "
                "(C13T15) rate (UN graduation 24 Nov 2029; EU Reg. 2026/1395 3-yr EBA transition to "
                "~Nov 2032; 12% applies if clothing safeguards suspend 9.6% Standard GSP)"
            ),
            "Illustrative iceberg shock: US 10% universal goods friction (17 tradable goods sectors)",
            (
                "Illustrative combined iceberg shock: US 60% China + 10% RoW goods + "
                "Bangladesh post-LDC EU27 +12% C13T15"
            ),
        ],
    }

    # ------------------------------------------------------------------
    # Dataset 3: 96-economy, 1-sector DEK (2008, TiVA VA), 100-scenario tariff grid
    # ------------------------------------------------------------------
    M_grid = 100
    tau_grid100 = np.ones((M_grid, 1, G_full, G_full), dtype=np.float64)
    for m_idx in range(M_grid):
        rate = 1.0 + 0.01 * m_idx
        tau_grid100[m_idx, 0, usa_96, chn_96] = rate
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
        "OECD ICIO 2026 (2024) 96-economy 1-sector DEK (2008, TiVA VA), 100-scenario US iceberg sweep"
    )
    manifest_files.append(entry3)

    # ------------------------------------------------------------------
    # Dataset 4: Full 96-economy x 50-industry OECD ICIO 2026 CP (2015)
    # ------------------------------------------------------------------
    theta_50 = np.array(
        [
            CP50_INDUSTRY_THETA_OVERRIDES.get(industries[s], CP20_SECTORS[s20_map[s]][3])
            for s in range(S_full)
        ],
        dtype=np.float64,
    )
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
        "(460,800-double bilateral trade-share tensor), combined US + Bangladesh EU27 iceberg shock"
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
            "description": "Economy, sector, elasticity crosswalk, and scenario metadata for ICIO 2026",
        }
    )

    manifest = {
        "schema_version": 2,
        "primary_source": {
            "name": "OECD Inter-Country Input-Output (ICIO) Tables, 2026 edition (year 2024)",
            "oecd_url": "https://oe.cd/icio",
            "repackaging": (
                "Lila Ballav Bhusal (Yokohama National University), third-party R/RDS repackaging "
                "at Zenodo record 25008797"
            ),
            "zenodo_record": "https://zenodo.org/records/25008797",
            "license": "CC-BY-4.0",
            "source_rds_md5": RDS_DATA_MD5,
            "source_rds_sha256": hashlib.sha256(rds_data.read_bytes()).hexdigest(),
            "source_meta_rds_md5": RDS_META_MD5,
            "source_meta_rds_sha256": hashlib.sha256(rds_meta.read_bytes()).hexdigest(),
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
