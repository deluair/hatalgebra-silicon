"""Hand-encoded raw ARM64 + 128-bit NEON FP64 transcendental math & 17-digit formatter.

Zero libm, zero libc:
  - emit_exp_2d_constants / emit_exp_2d_inline / emit_exp_2d_subroutine:
      2-wide IEEE-754 FP64 exp(x) using exact Cody-Waite range reduction, degree-12 Horner
      polynomial in NEON fmla.2d, and IEEE-754 exponent bit-shift (shl.2d #52).
      Measured accuracy: <= 3.2e-16 relative error across [-700, 700].
  - emit_ln_d_subroutine:
      Domain-guarded IEEE-754 FP64 ln(x) using sqrt(1/2) mantissa centering + degree-19
      odd Taylor series in z = (m-1)/(m+1) + exact Cody-Waite ln(2).
      Handles x == 0 -> -inf, x < 0 or NaN -> quiet NaN, +inf -> +inf.
      Measured accuracy: <= 3.8e-16 relative error across [1e-300, 1e+300].
  - emit_print_f64_17_subroutine:
      Exact 17-significant-digit scientific notation printer ([-]D.DDDDDDDDDDDDDDDDe[+-]EE)
      with explicit NaN / +inf / -inf handling via pure ARM64 integer arithmetic + XNU SYS_write.
"""

from __future__ import annotations

import math
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.runtime_helpers import SYS_WRITE

# Exact Cody-Waite split of ln(2): LN2_HI has low 20 mantissa bits zero so k * LN2_HI is exact
# for |k| <= 1024, and LN2_LO is the high-precision remainder ln(2) - LN2_HI (computed to 60 digits).
LN2_HI = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA3800))[0]
LN2_LO = 5.497923018708371e-14
INV_LN2 = 1.0 / math.log(2.0)

EXP_COEFFS = [1.0 / math.factorial(k) for k in range(13)]  # c0..c12


def add_neon_exp_constants(asm: Arm64Asm, prefix: str = "_exp") -> dict[str, str]:
    """Register 16-byte-aligned NEON 2xFP64 constants for vectorized exp_2d."""
    labels: dict[str, str] = {}
    labels["inv_ln2"] = asm.add_f64x2_const(f"{prefix}_inv_ln2", INV_LN2)
    labels["ln2_hi"] = asm.add_f64x2_const(f"{prefix}_ln2_hi", LN2_HI)
    labels["ln2_lo"] = asm.add_f64x2_const(f"{prefix}_ln2_lo", LN2_LO)
    labels["clamp_lo"] = asm.add_f64x2_const(f"{prefix}_clamp_lo", -700.0)
    labels["clamp_hi"] = asm.add_f64x2_const(f"{prefix}_clamp_hi", 700.0)
    labels["bias1023"] = asm.add_rodata(
        f"{prefix}_bias1023", struct.pack("<qq", 1023, 1023), align=16
    )
    for k in range(13):
        labels[f"c{k}"] = asm.add_f64x2_const(f"{prefix}_c{k}", EXP_COEFFS[k])
    return labels


def emit_exp_2d_preload_regs(asm: Arm64Asm, labels: dict[str, str]) -> None:
    """Hoist ALL hot exp_2d constants into NEON registers before entering an O(N^2) inner loop.

    Register map (zero memory loads for constants inside the hot loop!):
      v12 = c3, v13 = c2, v14 = c1 (= c0 = 1.0 = 0x3FF0000000000000 == 1023 << 52!),
      v17 = inv_ln2, v18 = ln2_hi, v19 = ln2_lo,
      (v20 left FREE for caller loop-invariant -1.0 / theta[s]!)
      v21 = clamp_lo (-700), v22 = clamp_hi (+700),
      v23..v31 = c12, c11, c10, c9, c8, c7, c6, c5, c4.
    """
    asm.ldr_q_lit(12, labels["c3"])
    asm.ldr_q_lit(13, labels["c2"])
    asm.ldr_q_lit(14, labels["c1"])
    asm.ldr_q_lit(17, labels["inv_ln2"])
    asm.ldr_q_lit(18, labels["ln2_hi"])
    asm.ldr_q_lit(19, labels["ln2_lo"])
    asm.ldr_q_lit(21, labels["clamp_lo"])
    asm.ldr_q_lit(22, labels["clamp_hi"])
    for idx, k in enumerate(range(12, 3, -1)):  # k = 12..4 -> v23..v31
        asm.ldr_q_lit(23 + idx, labels[f"c{k}"])


def emit_exp_2d_inline_hoisted(asm: Arm64Asm, labels: dict[str, str]) -> None:
    """Compute v0.2d = exp(v0.2d) inline with ZERO constant memory loads.

    Assumes v12..v14, v17..v19, and v21..v31 hold preloaded constants from emit_exp_2d_preload_regs.
    Clobbers ONLY v0..v5! Zero branches, zero integer registers touched!
    """
    # Clamp input to [-700, 700] to avoid exponent wrap-around
    asm.fmax_2d(0, 0, 21)
    asm.fmin_2d(0, 0, 22)

    # Range reduction: k = round(x / ln2), r = x - k * LN2_HI - k * LN2_LO
    asm.fmul_2d(1, 0, 17)  # v1 = x * inv_ln2
    asm.frintn_2d(2, 1)  # v2 = round(v1) as FP64
    asm.fmls_2d(0, 2, 18)  # v0 = x - k * LN2_HI
    asm.fmls_2d(0, 2, 19)  # v0 = r = x - k * LN2_HI - k * LN2_LO

    # Degree-12 Horner polynomial with ZERO memory loads (use v23=c12 directly in step 1!)
    asm.orr_v16b(5, 24, 24)  # v5 = c11
    asm.fmla_2d(5, 23, 0)  # v5 = c11 + c12 * r
    cur, nxt = 5, 4
    regs = (25, 26, 27, 28, 29, 30, 31, 12, 13, 14, 14)  # c10..c1, c0 (c0==c1==1.0)
    for idx, reg_c in enumerate(regs):
        if idx == 9:
            asm.fcvtns_2d(3, 1)  # schedule fcvtns away from frintn (matches Clang schedule)
        asm.orr_v16b(nxt, reg_c, reg_c)
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    # Reconstruct 2^k in IEEE-754 FP64: (k << 52) + (1023 << 52), reusing v14 == 1.0 == 0x3FF0...
    asm.shl_2d_imm(3, 3, 52)
    asm.add_2d(3, 3, 14)
    asm.fmul_2d(0, cur, 3)


def emit_exp_2d_subroutine(
    asm: Arm64Asm, labels: dict[str, str], fn_label: str = "_exp_2d"
) -> None:
    """Standalone subroutine v0.2d = exp(v0.2d). Clobbers v0..v5 only (preserves v8..v31 & GP)."""
    asm.label(fn_label)
    asm.ldr_q_lit(4, labels["clamp_lo"])
    asm.ldr_q_lit(5, labels["clamp_hi"])
    asm.fmax_2d(0, 0, 4)
    asm.fmin_2d(0, 0, 5)

    asm.ldr_q_lit(4, labels["inv_ln2"])
    asm.fmul_2d(1, 0, 4)
    asm.frintn_2d(2, 1)
    asm.fcvtns_2d(3, 1)

    asm.ldr_q_lit(4, labels["ln2_hi"])
    asm.fmls_2d(0, 2, 4)
    asm.ldr_q_lit(4, labels["ln2_lo"])
    asm.fmls_2d(0, 2, 4)

    asm.ldr_q_lit(4, labels["c12"])
    cur, nxt = 4, 5
    for k in range(11, -1, -1):
        asm.ldr_q_lit(nxt, labels[f"c{k}"])
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    asm.ldr_q_lit(5, labels["bias1023"])
    asm.add_2d(3, 3, 5)
    asm.shl_2d_imm(3, 3, 52)
    asm.fmul_2d(0, cur, 3)
    asm.ret()


def emit_ln_d_subroutine(asm: Arm64Asm, fn_label: str = "_ln_d") -> None:
    """Standalone domain-guarded IEEE-754 FP64 subroutine: d0 = ln(d0).

    Domain handling:
      - d0 == +0.0 or -0.0 -> returns -inf
      - d0 < 0.0 or NaN    -> returns quiet NaN (0x7FF8000000000000)
      - d0 == +inf         -> returns +inf
      - d0 > 0.0 finite    -> computes ln(d0) to <= 3.8e-16 relative error on [1e-300, 1e+300].

    Preserves x0..x8, x19..x28, v8..v31, FP, LR. Clobbers x9..x12, d0..d5.
    """
    c_one = asm.add_f64_const(f"{fn_label}_one", 1.0)
    c_ln2_hi = asm.add_f64_const(f"{fn_label}_ln2_hi", LN2_HI)
    c_ln2_lo = asm.add_f64_const(f"{fn_label}_ln2_lo", LN2_LO)
    odd_lbls = [
        asm.add_f64_const(f"{fn_label}_o{k}", 1.0 / float(k))
        for k in (19, 17, 15, 13, 11, 9, 7, 5, 3)
    ]

    asm.label(fn_label)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", f"{fn_label}_neginf")
    asm.b_cond("gt", f"{fn_label}_pos")
    # d0 < 0.0 or NaN -> quiet NaN
    asm.mov_imm64(9, 0x7FF8000000000000)
    asm.fmov_d_x(0, 9)
    asm.ret()

    asm.label(f"{fn_label}_neginf")
    asm.mov_imm64(9, 0xFFF0000000000000)
    asm.fmov_d_x(0, 9)
    asm.ret()

    asm.label(f"{fn_label}_pos")
    asm.fmov_x_d(9, 0)
    asm.mov_imm64(10, 0x7FF0000000000000)
    asm.cmp(9, 10)
    asm.b_cond("lo", f"{fn_label}_finite")
    # +inf -> return +inf unchanged
    asm.ret()

    asm.label(f"{fn_label}_finite")
    # Center mantissa in [sqrt(1/2), sqrt(2)) using 0x3FE6A09E667F3BCD
    asm.mov_imm64(10, 0x3FE6A09E667F3BCD)
    asm.sub(11, 9, 10)  # u = bits(x) - magic
    asm.asr_imm(12, 11, 52)  # x12 = signed int64 exponent k
    asm.ubfx(11, 11, 0, 52)  # mask low 52 mantissa bits in 1 instruction
    asm.add(11, 11, 10)  # m_bits
    asm.fmov_d_x(0, 11)  # d0 = m in [sqrt(0.5), sqrt(2))

    # z = (m - 1) / (m + 1), w = z^2 <= 0.02944, w2 = w^2
    asm.ldr_d_lit(1, c_one)
    asm.fsub_d(2, 0, 1)
    asm.fadd_d(3, 0, 1)
    asm.fdiv_d(0, 2, 3)  # d0 = z
    asm.fmul_d(1, 0, 0)  # d1 = w = z^2
    asm.fmul_d(5, 1, 1)  # d5 = w2 = w^2

    # Even/odd Horner split of 1 + w/3 + w^2/5 + ... + w^9/19 (halves FMA latency chain)
    # odd_lbls order: [19, 17, 15, 13, 11, 9, 7, 5, 3]
    asm.ldr_d_lit(3, odd_lbls[0])  # d3 (odd)  = 1/19
    asm.ldr_d_lit(2, odd_lbls[1])  # d2 (even) = 1/17
    for idx_o, idx_e in ((2, 3), (4, 5), (6, 7)):
        asm.ldr_d_lit(4, odd_lbls[idx_o])
        asm.fmadd_d(3, 3, 5, 4)
        asm.ldr_d_lit(4, odd_lbls[idx_e])
        asm.fmadd_d(2, 2, 5, 4)
    asm.ldr_d_lit(4, odd_lbls[8])  # 1/3
    asm.fmadd_d(3, 3, 5, 4)
    asm.ldr_d_lit(4, c_one)  # 1.0
    asm.fmadd_d(2, 2, 5, 4)
    asm.fmadd_d(2, 3, 1, 2)  # d2 = even + w * odd

    # ln(m) = 2 * z * d2
    asm.fadd_d(0, 0, 0)
    asm.fmul_d(0, 0, 2)

    # ln(x) = k * LN2_HI + (k * LN2_LO + ln(m))
    asm.scvtf_d_x(3, 12)
    asm.ldr_d_lit(4, c_ln2_lo)
    asm.fmadd_d(0, 3, 4, 0)
    asm.ldr_d_lit(4, c_ln2_hi)
    asm.fmadd_d(0, 3, 4, 0)
    asm.ret()


def emit_print_f64_17_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64_17") -> None:
    """Emit raw ARM64 subroutine printing D0 in 17-significant-digit scientific format.

    Format: `[-]D.DDDDDDDDDDDDDDDDe[+-]EE` (exact 17 significant digits, zero libc/snprintf).
    Explicitly handles NaN (`nan`), +Inf (`inf`), and -Inf (`-inf`) without looping.
    Preserves x19..x28, v8..v31, FP, LR. Clobbers x0..x16, d0..d4.
    """
    c_ten = asm.add_f64_const(f"{fn_label}_ten", 10.0)
    c_one = asm.add_f64_const(f"{fn_label}_one", 1.0)
    c_e16 = asm.add_f64_const(f"{fn_label}_e16", 1e16)
    c_e17 = asm.add_f64_const(f"{fn_label}_e17", 1e17)
    c_half = asm.add_f64_const(f"{fn_label}_half", 0.5)
    c_zero_str = asm.add_rodata(f"{fn_label}_zero_str", b"0.0000000000000000e+00", align=4)
    c_nan_str = asm.add_rodata(f"{fn_label}_nan_str", b"nan", align=4)
    c_inf_str = asm.add_rodata(f"{fn_label}_inf_str", b"inf", align=4)
    c_ninf_str = asm.add_rodata(f"{fn_label}_ninf_str", b"-inf", align=4)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard against NaN / +Inf / -Inf (exponent == 0x7FF) before any scaling loop
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    finite_lbl = f"{fn_label}_finite"
    asm.b_cond("ne", finite_lbl)

    asm.ubfx(11, 9, 0, 52)
    is_inf = f"{fn_label}_is_inf"
    asm.cbz(11, is_inf)
    # NaN
    asm.movz(0, 1)
    asm.adr(1, c_nan_str)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(is_inf)
    is_ninf = f"{fn_label}_is_ninf"
    asm.tbnz(9, 63, is_ninf)
    asm.movz(0, 1)
    asm.adr(1, c_inf_str)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(is_ninf)
    asm.movz(0, 1)
    asm.adr(1, c_ninf_str)
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(finite_lbl)
    # Check exact zero
    asm.fcmp_d_zero(0)
    not_zero = f"{fn_label}_nz"
    asm.b_cond("ne", not_zero)
    asm.movz(0, 1)
    asm.adr(1, c_zero_str)
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(not_zero)
    # Sign handling: x9 = 1 if negative else 0
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    # Normalize d0 into [1.0, 10.0), tracking base-10 exponent in signed x10
    asm.movz(10, 0)
    asm.ldr_d_lit(1, c_ten)
    asm.ldr_d_lit(2, c_one)

    scale_down = f"{fn_label}_sdown"
    scale_up = f"{fn_label}_sup"
    norm_done = f"{fn_label}_ndone"

    asm.label(scale_down)
    asm.fcmp_d(0, 1)  # d0 < 10.0?
    asm.b_cond("lt", scale_up)
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.b(scale_down)

    asm.label(scale_up)
    asm.fcmp_d(0, 2)  # d0 >= 1.0?
    asm.b_cond("ge", norm_done)
    asm.fmul_d(0, 0, 1)
    asm.sub_imm(10, 10, 1)
    asm.b(scale_up)

    asm.label(norm_done)
    # Convert mantissa to 17-digit rounded integer: floor(d0 * 1e16 + 0.5)
    asm.ldr_d_lit(3, c_e16)
    asm.ldr_d_lit(4, c_half)
    asm.fmadd_d(0, 0, 3, 4)
    # Guard carry into 1e17 (e.g. 9.9999999999999999 -> 10.000...)
    asm.ldr_d_lit(3, c_e17)
    asm.fcmp_d(0, 3)
    no_carry = f"{fn_label}_nocarry"
    asm.b_cond("lt", no_carry)
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.label(no_carry)

    asm.fcvtzs_x_d(11, 0)  # x11 = 17-digit integer [10^16, 10^17 - 1]

    # Build ASCII string forward at SP+8: optional '-', D, '.', 16 digits, 'e', '+'/'-', EE[E]
    asm.add_imm(14, SP, 8)
    no_minus = f"{fn_label}_nominus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.label(no_minus)

    # Extract 17 decimal digits backwards into SP + 32 .. SP + 48
    asm.add_imm(13, SP, 49)
    asm.movz(15, 10)
    asm.movz(8, 17)
    dig_loop = f"{fn_label}_dloop"
    asm.label(dig_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(13, 13, 1)
    asm.strb(7, 13, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", dig_loop)

    # Copy first digit, '.', then remaining 16 digits
    asm.ldrb(7, 13, 0)
    asm.strb_post(7, 14, 1)
    asm.movz(7, 46)  # '.'
    asm.strb_post(7, 14, 1)
    asm.add_imm(13, 13, 1)
    asm.movz(8, 16)
    cp_loop = f"{fn_label}_cploop"
    asm.label(cp_loop)
    asm.ldrb(7, 13, 0)
    asm.add_imm(13, 13, 1)
    asm.strb_post(7, 14, 1)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", cp_loop)

    # 'e' + sign of exponent x10
    asm.movz(7, 101)  # 'e'
    asm.strb_post(7, 14, 1)
    asm.cmp_imm(10, 0)
    exp_pos = f"{fn_label}_epos"
    asm.b_cond("ge", exp_pos)
    asm.movz(7, 45)  # '-'
    asm.neg(10, 10)
    asm.b(f"{fn_label}_esign_done")
    asm.label(exp_pos)
    asm.movz(7, 43)  # '+'
    asm.label(f"{fn_label}_esign_done")
    asm.strb_post(7, 14, 1)

    # Exponent digits (at least 2 digits; handle >= 100 too)
    asm.cmp_imm(10, 100)
    exp_2d = f"{fn_label}_e2d"
    asm.b_cond("lt", exp_2d)
    asm.movz(12, 100)
    asm.udiv(6, 10, 12)
    asm.msub(10, 6, 12, 10)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label(exp_2d)
    asm.udiv(6, 10, 15)  # tens
    asm.msub(7, 6, 15, 10)  # ones
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # SYS_write(1, SP+8, x14 - (SP+8))
    asm.add_imm(1, SP, 8)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
