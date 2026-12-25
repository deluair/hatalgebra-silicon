"""Pure Raw ARM64 + 128-bit NEON Machine-Code Exact Hat Algebra Solver Emitter.

Emits a standalone, self-signed macOS ARM64 Mach-O executable (`build/silicon_hatalgebra`, <= 32 KiB)
directly from 32-bit AArch64 instruction words with zero compiler, zero assembler, zero linker,
zero libc, and zero libm:
  - 1-Sector Dekle-Eaton-Kortum (2008, IMF Staff Papers) with trade deficits & world-VA/ref numeraire
  - Multi-Sector Caliendo-Parro (2015, ReStud) with full country-specific I-O linkages (beta, gamma, alpha)
  - Batch multi-scenario tariff-grid sweeps (M >= 1 scenarios per file)
  - Hand-encoded 128-bit NEON 2-wide FP64 exp(x) (exact Cody-Waite + degree-12 Horner + IEEE-754 shl.2d #52,
    <= 3.2e-16 rel err) with constants hoisted in v12..v14, v17..v31 inside the O(N^2 S) inner loop
  - Domain-guarded IEEE-754 FP64 ln(x) (<= 3.8e-16 relative error across [1e-300, 1e+300])
  - Direct XNU kernel syscalls (svc #0x80) and Apple Silicon CNTVCT_EL0 cycle-counter timing
  - 17-significant-digit scientific stdout (with NaN/Inf guards) + optional binary FP64 output dump
"""

from __future__ import annotations

import pathlib

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.math_neon import (
    add_neon_exp_constants,
    emit_exp_2d_inline_hoisted,
    emit_exp_2d_preload_regs,
    emit_exp_2d_subroutine,
    emit_ln_d_subroutine,
    emit_print_f64_17_subroutine,
)
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Context block byte offsets relative to x19 (slab base)
CTX_N = 0
CTX_S = 8
CTX_M = 16
CTX_FLAGS = 24
CTX_REF_IDX = 32
CTX_MAX_ITER = 40
CTX_TOL = 48
CTX_DAMP = 56
CTX_WORLD_VA = 64
CTX_PTR_THETA = 72
CTX_PTR_VA = 80
CTX_PTR_DEFICIT = 88
CTX_PTR_ALPHA = 96
CTX_PTR_BETA = 104
CTX_PTR_GAMMA = 112
CTX_PTR_PI = 120
CTX_PTR_TAU_ALL = 128
CTX_PTR_W = 136
CTX_PTR_LN_W = 144
CTX_PTR_Y_NEW = 152
CTX_PTR_LN_P = 160
CTX_PTR_LN_C = 168
CTX_PTR_TMP_V = 176
CTX_PTR_LN_TAU = 184
CTX_PTR_PI_PRIME = 192
CTX_PTR_X = 200
CTX_PTR_X_NEW = 208
CTX_PTR_Y_SEC = 216
CTX_PTR_FD_TERM = 224
CTX_PTR_OUT_ALL = 232
CTX_PTR_OUT_PATH = 240
CTX_CUR_M = 248
CTX_T0_TICKS = 256
CTX_OUT_BYTES = 264
CTX_NXS = 272
CTX_SXNXN = 280
CTX_CUR_TAU_M = 288
CTX_CUR_ITERS = 296
CTX_CUR_MAX_RES = 304
CTX_ONE_MINUS_DAMP = 312
CTX_NONCONV = 320
CTX_HEADER_BYTES = 384  # 16-byte aligned reserve for context struct

MAGIC_HATALG01 = int.from_bytes(b"HATALG01", "little")
F64_ONE_BITS = 0x3FF0000000000000


def _emit_zero_f64_buf(asm: Arm64Asm, ptr_reg: int, count_reg: int, tag: str) -> None:
    """Zero `count_reg` FP64 elements starting at `ptr_reg` using 4x-unrolled 256-bit NEON stores.

    Clobbers x0, x1, v0. Preserves ptr_reg and count_reg.
    """
    asm.movi_2d_zero(0)
    asm.mov(0, ptr_reg)
    asm.mov(1, count_reg)
    l8 = f"{tag}_z8"
    l8e = f"{tag}_z8e"
    l2 = f"{tag}_z2"
    l2e = f"{tag}_z2e"
    ld = f"{tag}_zd"
    asm.subs_imm(1, 1, 8)
    asm.b_cond("lo", l8e)
    asm.label(l8)
    asm.stp_q(0, 0, 0, 0)
    asm.stp_q(0, 0, 0, 32)
    asm.add_imm(0, 0, 64)
    asm.subs_imm(1, 1, 8)
    asm.b_cond("hs", l8)
    asm.label(l8e)
    asm.add_imm(1, 1, 8)
    asm.subs_imm(1, 1, 2)
    asm.b_cond("lo", l2e)
    asm.label(l2)
    asm.str_q_post(0, 0, 16)
    asm.subs_imm(1, 1, 2)
    asm.b_cond("hs", l2)
    asm.label(l2e)
    asm.add_imm(1, 1, 2)
    asm.cbz(1, ld)
    asm.str_d(0, 0, 0)
    asm.label(ld)


def _emit_axpy_2d(
    asm: Arm64Asm,
    dst_reg: int,
    src_reg: int,
    count_reg: int,
    scale_vreg: int,
    tag: str,
) -> None:
    """NEON 4x-unrolled (8 doubles/iter) FP64 AXPY: dst[0..n-1] += scale * src[0..n-1].

    Clobbers x0, x1, x2, v0..v5, v8, v9. Preserves dst_reg, src_reg, count_reg, scale_vreg, v12..v31.
    """
    asm.mov(0, dst_reg)
    asm.mov(1, src_reg)
    asm.mov(2, count_reg)
    l8 = f"{tag}_a8"
    l8e = f"{tag}_a8e"
    l2 = f"{tag}_a2"
    l2e = f"{tag}_a2e"
    ld = f"{tag}_ad"
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", l8e)
    asm.label(l8)
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(2, 3, 0, 32)
    asm.ldp_q(4, 5, 1, 0)
    asm.ldp_q(8, 9, 1, 32)
    asm.add_imm(1, 1, 64)
    asm.fmla_2d(0, 4, scale_vreg)
    asm.fmla_2d(1, 5, scale_vreg)
    asm.fmla_2d(2, 8, scale_vreg)
    asm.fmla_2d(3, 9, scale_vreg)
    asm.stp_q(0, 1, 0, 0)
    asm.stp_q(2, 3, 0, 32)
    asm.add_imm(0, 0, 64)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", l8)
    asm.label(l8e)
    asm.add_imm(2, 2, 8)
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", l2)
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 4, scale_vreg)
    asm.fmla_2d(1, 5, scale_vreg)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.label(l2)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", l2e)
    asm.ldr_q(0, 0, 0)
    asm.ldr_q_post(1, 1, 16)
    asm.fmla_2d(0, 1, scale_vreg)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.label(l2e)
    asm.cbz(2, ld)
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(1, 1, 0)
    asm.fmadd_d(0, 1, scale_vreg, 0)
    asm.str_d(0, 0, 0)
    asm.label(ld)


def _emit_compute_ln_tau(asm: Arm64Asm) -> None:
    """Subroutine _compute_ln_tau: ln_tau[k] = ln(cur_tau_m[k]) with fast-path for tau == 1.0."""
    asm.label("_compute_ln_tau")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)

    asm.ldr(20, 19, CTX_CUR_TAU_M)  # src ptr
    asm.ldr(21, 19, CTX_PTR_LN_TAU)  # dst ptr
    asm.ldr(22, 19, CTX_SXNXN)  # count
    asm.mov_imm64(23, F64_ONE_BITS)

    loop = "_lntau_loop"
    do_ln = "_lntau_do"
    done = "_lntau_done"
    asm.label(loop)
    asm.cbz(22, done)
    asm.ldr(0, 20, 0)  # raw 64-bit IEEE-754 bits
    asm.add_imm(20, 20, 8)
    asm.cmp(0, 23)
    asm.b_cond("ne", do_ln)
    asm.movz(1, 0)
    asm.str(1, 21, 0)  # 0.0 bits
    asm.add_imm(21, 21, 8)
    asm.sub_imm(22, 22, 1)
    asm.b(loop)

    asm.label(do_ln)
    asm.fmov_d_x(0, 0)
    asm.bl("_ln_d")
    asm.str_d_post(0, 21, 8)
    asm.sub_imm(22, 22, 1)
    asm.b(loop)

    asm.label(done)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_compute_ln_w(asm: Arm64Asm) -> None:
    """Subroutine _compute_ln_w: ln_w[i] = ln(w[i]) for i = 0..N-1."""
    asm.label("_compute_ln_w")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)

    asm.ldr(20, 19, CTX_PTR_W)
    asm.ldr(21, 19, CTX_PTR_LN_W)
    asm.ldr(22, 19, CTX_N)
    asm.mov_imm64(23, F64_ONE_BITS)

    loop = "_lnw_loop"
    do_ln = "_lnw_do"
    done = "_lnw_done"
    asm.label(loop)
    asm.cbz(22, done)
    asm.ldr(0, 20, 0)
    asm.add_imm(20, 20, 8)
    asm.cmp(0, 23)
    asm.b_cond("ne", do_ln)
    asm.movz(1, 0)
    asm.str(1, 21, 0)
    asm.add_imm(21, 21, 8)
    asm.sub_imm(22, 22, 1)
    asm.b(loop)

    asm.label(do_ln)
    asm.fmov_d_x(0, 0)
    asm.bl("_ln_d")
    asm.str_d_post(0, 21, 8)
    asm.sub_imm(22, 22, 1)
    asm.b(loop)

    asm.label(done)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_update_wages_and_norm(asm: Arm64Asm) -> None:
    """Subroutine _update_wages_norm: damped update of w[0..N-1] from y_new[0..N-1] + numeraire."""
    asm.label("_update_wages_norm")
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldr(0, 19, CTX_PTR_W)
    asm.ldr(1, 19, CTX_PTR_Y_NEW)
    asm.ldr(2, 19, CTX_PTR_VA)
    asm.ldr(3, 19, CTX_N)
    asm.ldr_d(4, 19, CTX_DAMP)
    asm.ldr_d(5, 19, CTX_ONE_MINUS_DAMP)
    asm.movi_2d_zero(6)  # d6 = sum_wva

    asm.movz(4, 0)
    u_loop = "_uw_loop"
    u_done = "_uw_done"
    asm.label(u_loop)
    asm.cmp(4, 3)
    asm.b_cond("hs", u_done)
    asm.ldr_d_reg_lsl3(0, 0, 4)  # w[i]
    asm.ldr_d_reg_lsl3(1, 1, 4)  # y_new[i]
    asm.ldr_d_reg_lsl3(2, 2, 4)  # va[i]
    asm.fdiv_d(1, 1, 2)  # y_new[i] / va[i]
    asm.fmul_d(0, 0, 5)  # (1 - damp) * w[i]
    asm.fmadd_d(0, 1, 4, 0)  # w_new = (1-damp)*w + damp*(y_new/va)
    asm.str_d_reg_lsl3(0, 0, 4)
    asm.fmadd_d(6, 0, 2, 6)  # sum_wva += w_new * va[i]
    asm.add_imm(4, 4, 1)
    asm.b(u_loop)
    asm.label(u_done)

    # Check numeraire_mode (flags bit 1): 0 = world_va / sum_wva, 1 = 1.0 / w[ref_idx]
    asm.ldr(5, 19, CTX_FLAGS)
    asm.tbnz(5, 1, "_uw_ref_num")
    asm.ldr_d(7, 19, CTX_WORLD_VA)
    asm.fdiv_d(7, 7, 6)  # norm = world_va / sum_wva
    asm.b("_uw_apply_norm")

    asm.label("_uw_ref_num")
    asm.ldr(6, 19, CTX_REF_IDX)
    asm.ldr_d_reg_lsl3(6, 0, 6)  # w[ref_idx]
    asm.ldr_d_lit(7, "_c_one")
    asm.fdiv_d(7, 7, 6)  # norm = 1.0 / w[ref_idx]

    asm.label("_uw_apply_norm")
    asm.dup_2d_elem0(7, 7)
    asm.mov(4, 0)  # ptr = w
    asm.mov(5, 3)  # rem = N
    n2 = "_uw_n2"
    n1 = "_uw_n1"
    nd = "_uw_nd"
    asm.label(n2)
    asm.cmp_imm(5, 2)
    asm.b_cond("lo", n1)
    asm.ldr_q(0, 4, 0)
    asm.fmul_2d(0, 0, 7)
    asm.str_q_post(0, 4, 16)
    asm.sub_imm(5, 5, 2)
    asm.b(n2)
    asm.label(n1)
    asm.cbz(5, nd)
    asm.ldr_d(0, 4, 0)
    asm.fmul_d(0, 0, 7)
    asm.str_d(0, 4, 0)
    asm.label(nd)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_solve_dek_1s(asm: Arm64Asm, exp_lbls: dict[str, str]) -> None:
    """Subroutine _solve_dek_1s: 1-sector DEK (2008) exact solver with hoisted NEON exp_2d."""
    asm.label("_solve_dek_1s")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    # Preload NEON exp_2d constants into v17..v31 once for the entire scenario!
    emit_exp_2d_preload_regs(asm, exp_lbls)

    # Initialize w[0..N-1] = 1.0
    asm.ldr(20, 19, CTX_PTR_W)
    asm.ldr(21, 19, CTX_N)
    asm.ldr_d_lit(0, "_c_one")
    asm.movz(0, 0)
    winit = "_dek_winit"
    winit_done = "_dek_winit_done"
    asm.label(winit)
    asm.cmp(0, 21)
    asm.b_cond("hs", winit_done)
    asm.str_d_reg_lsl3(0, 20, 0)
    asm.add_imm(0, 0, 1)
    asm.b(winit)
    asm.label(winit_done)

    # Broadcast -theta[0] into v16.2d and hoist -1.0 / theta[0] into d20 ONCE!
    asm.ldr(0, 19, CTX_PTR_THETA)
    asm.ldr_d(16, 0, 0)  # d16 = theta
    asm.fneg_d(16, 16)  # d16 = -theta
    asm.dup_2d_elem0(16, 16)  # v16 = [-theta, -theta]
    asm.ldr_d_lit(20, "_c_one")
    asm.fdiv_d(20, 20, 16)  # d20 = -1.0 / theta[0] (hoisted out of j loop!)

    # Outer iteration counter x20 = 1..max_iter
    asm.movz(20, 1)
    asm.ldr(21, 19, CTX_MAX_ITER)

    outer = "_dek_outer"
    outer_done = "_dek_outer_done"
    asm.label(outer)
    asm.cmp(20, 21)
    asm.b_cond("hi", outer_done)
    asm.str(20, 19, CTX_CUR_ITERS)

    # ln_w = ln(w)
    asm.bl("_compute_ln_w")

    # Zero y_new[0..N-1]
    asm.ldr(22, 19, CTX_PTR_Y_NEW)
    asm.ldr(23, 19, CTX_N)
    _emit_zero_f64_buf(asm, 22, 23, "_dek_zy")

    # Loop j = 0 .. N-1 (x24 = j, x25 = N, x26 = pi_row, x27 = lt_row)
    asm.movz(24, 0)
    asm.ldr(25, 19, CTX_N)
    asm.ldr(26, 19, CTX_PTR_PI)
    asm.ldr(27, 19, CTX_PTR_LN_TAU)

    j_loop = "_dek_j_loop"
    j_done = "_dek_j_done"
    asm.label(j_loop)
    asm.cmp(24, 25)
    asm.b_cond("hs", j_done)

    # Inner NEON bottom-tested 2-wide exp_2d loop over i = 0..N-1 (compact loop-buffer fit)
    asm.ldr(0, 19, CTX_PTR_LN_W)  # x0 = ln_w ptr
    asm.mov(1, 27)  # x1 = lt_row ptr
    asm.mov(2, 26)  # x2 = pi_row ptr
    asm.ldr(3, 19, CTX_PTR_TMP_V)  # x3 = tmp_v ptr
    asm.mov(4, 25)  # x4 = rem = N
    asm.movi_2d_zero(6)  # v6 = phi accumulator

    i2 = "_dek_i2"
    i2e = "_dek_i2e"
    id_lbl = "_dek_id"
    asm.subs_imm(4, 4, 2)
    asm.b_cond("lo", i2e)
    asm.label(i2)
    asm.ldr_q_post(0, 0, 16)  # ln_w[i:i+2]
    asm.ldr_q_post(1, 1, 16)  # ln_tau[j, i:i+2]
    asm.fadd_2d(0, 0, 1)
    asm.fmul_2d(0, 0, 16)  # -theta * (ln_w + ln_tau)
    emit_exp_2d_inline_hoisted(asm, exp_lbls)  # v0 = exp(v0)
    asm.ldr_q_post(1, 2, 16)  # pi[j, i:i+2]
    asm.fmul_2d(0, 0, 1)  # v = pi * exp(...)
    asm.str_q_post(0, 3, 16)
    asm.fadd_2d(6, 6, 0)
    asm.subs_imm(4, 4, 2)
    asm.b_cond("hs", i2)

    asm.label(i2e)
    asm.add_imm(4, 4, 2)
    asm.faddp_d(6, 6)  # scalar d6 = phi so far
    asm.cbz(4, id_lbl)
    # Odd-N tail: compute lane 0 through hoisted exp_2d
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(1, 1, 0)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 16)
    asm.dup_2d_elem0(0, 0)
    emit_exp_2d_inline_hoisted(asm, exp_lbls)
    asm.ldr_d(1, 2, 0)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 3, 0)
    asm.fadd_d(6, 6, 0)

    asm.label(id_lbl)
    # d6 = Phi_j; compute ln_P[j] = (-1/theta) * ln(Phi_j) using hoisted d20!
    asm.fmov_d(0, 6)
    asm.bl("_ln_d")
    asm.fmul_d(0, 0, 20)
    asm.ldr(5, 19, CTX_PTR_LN_P)
    asm.str_d_reg_lsl3(0, 5, 24)  # ln_P[j]

    # scale = (w[j] * va[j] + deficit[j]) / Phi_j
    asm.ldr(5, 19, CTX_PTR_W)
    asm.ldr_d_reg_lsl3(0, 5, 24)
    asm.ldr(5, 19, CTX_PTR_VA)
    asm.ldr_d_reg_lsl3(1, 5, 24)
    asm.ldr(5, 19, CTX_PTR_DEFICIT)
    asm.ldr_d_reg_lsl3(2, 5, 24)
    asm.fmadd_d(0, 0, 1, 2)  # E'_j
    asm.fdiv_d(7, 0, 6)  # d7 = scale
    asm.dup_2d_elem0(7, 7)  # v7 = [scale, scale]

    # y_new[0..N-1] += scale * tmp_v[0..N-1]
    asm.ldr(5, 19, CTX_PTR_TMP_V)
    _emit_axpy_2d(asm, 22, 5, 25, 7, "_dek_yacc")

    # Advance pi_row and lt_row by N*8 bytes
    asm.add(26, 26, 25, shift_lsl=3)
    asm.add(27, 27, 25, shift_lsl=3)
    asm.add_imm(24, 24, 1)
    asm.b(j_loop)

    asm.label(j_done)
    # Compute max_res = max_i |y_new[i] - w[i]*va[i]| / va[i]
    asm.ldr(0, 19, CTX_PTR_Y_NEW)
    asm.ldr(1, 19, CTX_PTR_W)
    asm.ldr(2, 19, CTX_PTR_VA)
    asm.ldr(3, 19, CTX_N)
    asm.movi_2d_zero(6)  # d6 = max_res = 0.0
    asm.movz(4, 0)
    r_loop = "_dek_rloop"
    r_done = "_dek_rdone"
    asm.label(r_loop)
    asm.cmp(4, 3)
    asm.b_cond("hs", r_done)
    asm.ldr_d_reg_lsl3(0, 0, 4)  # y_new[i]
    asm.ldr_d_reg_lsl3(1, 1, 4)  # w[i]
    asm.ldr_d_reg_lsl3(2, 2, 4)  # va[i]
    asm.fmsub_d(0, 1, 2, 0)  # y_new[i] - w[i]*va[i]
    asm.fabs_d(0, 0)
    asm.fdiv_d(0, 0, 2)
    asm.fmax_d(6, 6, 0)  # IEEE-754 fmax propagates NaN!
    asm.add_imm(4, 4, 1)
    asm.b(r_loop)
    asm.label(r_done)

    asm.str_d(6, 19, CTX_CUR_MAX_RES)
    asm.ldr_d(7, 19, CTX_TOL)
    asm.fcmp_d(6, 7)
    asm.b_cond("mi", outer_done)  # strictly ordered d6 < tol (FALSE on NaN/Inf!)

    # Non-finite residual (NaN or +Inf) -> flag non-convergence and stop immediately
    asm.fmov_x_d(0, 6)
    asm.ubfx(0, 0, 52, 11)
    asm.cmp_imm(0, 0x7FF)
    asm.b_cond("eq", "_dek_nonconv")

    # Iteration cap reached without convergence -> keep w, ln_P, max_res synchronized!
    asm.cmp(20, 21)
    asm.b_cond("hs", "_dek_nonconv")

    asm.bl("_update_wages_norm")
    asm.add_imm(20, 20, 1)
    asm.b(outer)

    asm.label("_dek_nonconv")
    asm.movz(0, 1)
    asm.str(0, 19, CTX_NONCONV)

    asm.label(outer_done)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_compute_y_sec(asm: Arm64Asm) -> None:
    """Subroutine _compute_y_sec: Y_sec[s, i] = sum_j X[j, s] * pi_prime[s, j, i].

    Unit-stride NEON 2-wide AXPY over i = 0..N-1!
    Preserves x19, FP, LR. Clobbers x0..x12, v0..v7.
    """
    asm.label("_compute_y_sec")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    asm.ldr(20, 19, CTX_PTR_Y_SEC)
    asm.ldr(21, 19, CTX_NXS)
    _emit_zero_f64_buf(asm, 20, 21, "_ysec_z")

    asm.ldr(22, 19, CTX_S)  # S
    asm.ldr(23, 19, CTX_N)  # N
    asm.ldr(24, 19, CTX_PTR_PI_PRIME)  # advances by N*8 per (s, j)
    asm.ldr(25, 19, CTX_PTR_X)  # X[j * S + s]
    asm.movz(26, 0)  # s = 0

    s_loop = "_ysec_s"
    s_done = "_ysec_sd"
    asm.label(s_loop)
    asm.cmp(26, 22)
    asm.b_cond("hs", s_done)

    # x20 points to Y_sec[s, 0..N-1]
    asm.movz(27, 0)  # j = 0
    # x8 = &X[0 * S + s], advances by S * 8 per j
    asm.add(8, 25, 26, shift_lsl=3)

    j_loop = "_ysec_j"
    j_done = "_ysec_jd"
    asm.label(j_loop)
    asm.cmp(27, 23)
    asm.b_cond("hs", j_done)
    asm.ldr_d(7, 8, 0)  # X[j, s]
    asm.dup_2d_elem0(7, 7)
    _emit_axpy_2d(asm, 20, 24, 23, 7, "_ysec_ax")

    asm.add(8, 8, 22, shift_lsl=3)  # next j row in X
    asm.add(24, 24, 23, shift_lsl=3)  # next j row in pi_prime
    asm.add_imm(27, 27, 1)
    asm.b(j_loop)

    asm.label(j_done)
    asm.add(20, 20, 23, shift_lsl=3)  # next s row in Y_sec
    asm.add_imm(26, 26, 1)
    asm.b(s_loop)

    asm.label(s_done)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_solve_cp_io(asm: Arm64Asm, exp_lbls: dict[str, str]) -> None:
    """Subroutine _solve_cp_io: Multi-sector Caliendo-Parro (2015) with full I-O linkages."""
    c_two = asm.add_f64_const("_cp_two", 2.0)
    c_ptol = asm.add_f64_const("_cp_ptol", 1e-13)
    c_xtol = asm.add_f64_const("_cp_xtol", 1e-14)
    c_tiny = asm.add_f64_const("_cp_tiny", 1e-30)

    asm.label("_solve_cp_io")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 12, SP, -16)

    # Preload NEON exp_2d constants into v17..v31 once!
    emit_exp_2d_preload_regs(asm, exp_lbls)

    # 1. Initialize w[0..N-1] = 1.0, ln_P[0..N*S-1] = 0.0
    asm.ldr(0, 19, CTX_PTR_W)
    asm.ldr(1, 19, CTX_N)
    asm.ldr_d_lit(0, "_c_one")
    asm.movz(2, 0)
    asm.label("_cp_winit")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_cp_winit_d")
    asm.str_d_reg_lsl3(0, 0, 2)
    asm.add_imm(2, 2, 1)
    asm.b("_cp_winit")
    asm.label("_cp_winit_d")

    asm.ldr(20, 19, CTX_PTR_LN_P)
    asm.ldr(21, 19, CTX_NXS)
    _emit_zero_f64_buf(asm, 20, 21, "_cp_zlnp")

    # Initialize X[j, s] = alpha[j, s] * (va[j] + deficit[j]) * 2.0
    asm.ldr(20, 19, CTX_PTR_X)
    asm.ldr(21, 19, CTX_PTR_ALPHA)
    asm.ldr(22, 19, CTX_PTR_VA)
    asm.ldr(23, 19, CTX_PTR_DEFICIT)
    asm.ldr(24, 19, CTX_N)
    asm.ldr(25, 19, CTX_S)
    asm.ldr_d_lit(6, c_two)
    asm.movz(26, 0)  # j
    asm.label("_cp_xinit_j")
    asm.cmp(26, 24)
    asm.b_cond("hs", "_cp_xinit_d")
    asm.ldr_d_reg_lsl3(0, 22, 26)
    asm.ldr_d_reg_lsl3(1, 23, 26)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 6)  # 2 * I_base[j]
    asm.movz(27, 0)  # s
    asm.label("_cp_xinit_s")
    asm.cmp(27, 25)
    asm.b_cond("hs", "_cp_xinit_jn")
    asm.ldr_d_post(1, 21, 8)
    asm.fmul_d(1, 1, 0)
    asm.str_d_post(1, 20, 8)
    asm.add_imm(27, 27, 1)
    asm.b("_cp_xinit_s")
    asm.label("_cp_xinit_jn")
    asm.add_imm(26, 26, 1)
    asm.b("_cp_xinit_j")
    asm.label("_cp_xinit_d")

    # NOTE: Inside _cp_x_loop we use d14/d15, so reload v12..v14 before _cp_p_loop!
    # In _cp_p_loop we also avoid clobbering v12..v14 (only v0..v7, v15, v16 touched).
    # Outer wage loop: x28 = it (1..max_iter)
    asm.movz(28, 1)
    asm.label("_cp_outer")
    asm.ldr(0, 19, CTX_MAX_ITER)
    asm.cmp(28, 0)
    asm.b_cond("hi", "_cp_outer_done")
    asm.str(28, 19, CTX_CUR_ITERS)

    # ln_w = ln(w)
    asm.bl("_compute_ln_w")

    # Reload c3/c2/c1 into v12..v14 before price-cost loop (v14 was used in x_loop)
    asm.ldr_q_lit(12, exp_lbls["c3"])
    asm.ldr_q_lit(13, exp_lbls["c2"])
    asm.ldr_q_lit(14, exp_lbls["c1"])

    # ==========================================================
    # STEP 1: Inner price-cost fixed point (p_it = 0..199)
    # ==========================================================
    asm.movz(20, 0)  # p_it
    asm.label("_cp_p_loop")
    asm.cmp_imm(20, 200)
    asm.b_cond("hs", "_cp_p_done")

    # 1a. Compute ln_c[s * N + i] = beta[i, s] * ln_w[i] + sum_r gamma[i, s, r] * ln_P[i, r]
    asm.ldr(21, 19, CTX_N)  # N
    asm.ldr(22, 19, CTX_S)  # S
    asm.ldr(23, 19, CTX_PTR_BETA)  # beta[i*S + s]
    asm.ldr(24, 19, CTX_PTR_GAMMA)  # gamma[(i*S + s)*S + r]
    asm.ldr(25, 19, CTX_PTR_LN_P)  # ln_P[i*S + r]
    asm.movz(26, 0)  # i = 0

    asm.label("_cp_lnc_i")
    asm.cmp(26, 21)
    asm.b_cond("hs", "_cp_lnc_done")
    asm.ldr(0, 19, CTX_PTR_LN_W)
    asm.ldr_d_reg_lsl3(7, 0, 26)  # d7 = ln_w[i]
    asm.ldr(8, 19, CTX_PTR_LN_C)
    asm.add(8, 8, 26, shift_lsl=3)  # x8 = &ln_c[0 * N + i], advances by N*8 per s

    asm.mov(27, 22)  # rem_s = S (>= 1)
    asm.label("_cp_lnc_s")
    asm.ldr_d_post(6, 23, 8)  # beta[i, s]
    asm.fmul_d(6, 6, 7)  # d6 = beta[i, s] * ln_w[i]

    # Unit-stride NEON 4x-unrolled (8 doubles/iter, 4 FMA accumulators) dot product over r = 0..S-1
    # x24 advances continuously across gamma[i, s, 0..S-1] -> gamma[i, s+1, 0]!
    asm.mov(1, 25)  # lp_row = &ln_P[i, 0]
    asm.mov(2, 22)  # rem = S
    asm.movi_2d_zero(3)  # acc0
    asm.movi_2d_zero(4)  # acc1
    asm.movi_2d_zero(5)  # acc2
    asm.movi_2d_zero(8)  # acc3
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", "_cp_dot8_end")
    asm.label("_cp_dot8")
    asm.ldp_q(0, 1, 24, 0)
    asm.ldp_q(2, 9, 1, 0)
    asm.fmla_2d(3, 0, 2)
    asm.fmla_2d(4, 1, 9)
    asm.ldp_q(10, 11, 24, 32)
    asm.ldp_q(0, 1, 1, 32)
    asm.add_imm(24, 24, 64)
    asm.add_imm(1, 1, 64)
    asm.fmla_2d(5, 10, 0)
    asm.fmla_2d(8, 11, 1)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", "_cp_dot8")
    asm.label("_cp_dot8_end")
    asm.add_imm(2, 2, 8)
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_cp_dot4_end")
    asm.ldp_q_post(0, 1, 24, 32)
    asm.ldp_q_post(2, 9, 1, 32)
    asm.fmla_2d(3, 0, 2)
    asm.fmla_2d(4, 1, 9)
    asm.sub_imm(2, 2, 4)
    asm.label("_cp_dot4_end")
    asm.fadd_2d(3, 3, 4)
    asm.fadd_2d(5, 5, 8)
    asm.fadd_2d(3, 3, 5)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_cp_dot2_end")
    asm.ldr_q_post(0, 24, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.fmla_2d(3, 0, 1)
    asm.sub_imm(2, 2, 2)
    asm.label("_cp_dot2_end")
    asm.faddp_d(3, 3)
    asm.cbz(2, "_cp_dotd")
    asm.ldr_d_post(0, 24, 8)
    asm.ldr_d(1, 1, 0)
    asm.fmadd_d(3, 0, 1, 3)
    asm.label("_cp_dotd")
    asm.fadd_d(6, 6, 3)
    asm.str_d(6, 8, 0)  # ln_c[s * N + i] = acc

    asm.add(8, 8, 21, shift_lsl=3)  # next s in ln_c (+N*8)
    asm.subs_imm(27, 27, 1)
    asm.b_cond("ne", "_cp_lnc_s")

    asm.add(25, 25, 22, shift_lsl=3)  # next i row in ln_P (+S*8)
    asm.add_imm(26, 26, 1)
    asm.b("_cp_lnc_i")
    asm.label("_cp_lnc_done")

    # 1b. Update Phi[s, j], pi_prime[s, j, i], ln_P[j, s] with hoisted NEON exp_2d
    asm.movi_2d_zero(15)  # d15 = max_pdiff = 0.0 (preserved across _ln_d!)
    asm.ldr(21, 19, CTX_N)  # N
    asm.ldr(22, 19, CTX_S)  # S
    asm.ldr(23, 19, CTX_PTR_PI)  # advances by N*8 per (s, j)
    asm.ldr(24, 19, CTX_PTR_LN_TAU)  # advances by N*8 per (s, j)
    asm.ldr(25, 19, CTX_PTR_PI_PRIME)  # advances by N*8 per (s, j)
    asm.movz(26, 0)  # s = 0

    asm.label("_cp_ps_loop")
    asm.cmp(26, 22)
    asm.b_cond("hs", "_cp_ps_done")

    # Load -theta[s] into v16.2d and hoist -1.0 / theta[s] into d20 ONCE per sector s!
    asm.ldr(0, 19, CTX_PTR_THETA)
    asm.ldr_d_reg_lsl3(16, 0, 26)
    asm.fneg_d(16, 16)
    asm.dup_2d_elem0(16, 16)
    asm.ldr_d_lit(20, "_c_one")
    asm.fdiv_d(20, 20, 16)  # d20 = -1.0 / theta[s]

    # Hoist x14 = &ln_c[s * N] and x13 = &fd_term[s * N] (both untouched by _ln_d!)
    asm.mul(14, 26, 21)
    asm.ldr(0, 19, CTX_PTR_FD_TERM)
    asm.add(13, 0, 14, shift_lsl=3)  # x13 = &fd_term[s * N]
    asm.ldr(0, 19, CTX_PTR_LN_C)
    asm.add(14, 0, 14, shift_lsl=3)  # x14 = &ln_c[s * N]

    asm.movz(27, 0)  # j = 0
    # x15 = &ln_P[0 * S + s], advances by S*8 per j (x15 untouched by _ln_d!)
    asm.ldr(15, 19, CTX_PTR_LN_P)
    asm.add(15, 15, 26, shift_lsl=3)

    asm.label("_cp_pj_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_cp_pj_done")

    # Inner NEON bottom-tested 2-wide exp_2d loop over i = 0..N-1 (compact loop-buffer fit)
    asm.mov(0, 14)  # ln_c_s ptr
    asm.mov(1, 24)  # lt_row ptr
    asm.mov(2, 23)  # pi_row ptr
    asm.mov(3, 25)  # pp_row ptr
    asm.mov(4, 21)  # rem = N
    asm.movi_2d_zero(6)  # v6 = phi accum

    asm.subs_imm(4, 4, 2)
    asm.b_cond("lo", "_cp_pi2e")
    asm.label("_cp_pi2")
    asm.ldr_q_post(0, 0, 16)  # ln_c[s, i:i+2]
    asm.ldr_q_post(1, 1, 16)  # ln_tau[s, j, i:i+2]
    asm.fadd_2d(0, 0, 1)
    asm.fmul_2d(0, 0, 16)
    emit_exp_2d_inline_hoisted(asm, exp_lbls)
    asm.ldr_q_post(1, 2, 16)  # pi[s, j, i:i+2]
    asm.fmul_2d(0, 0, 1)
    asm.str_q_post(0, 3, 16)
    asm.fadd_2d(6, 6, 0)
    asm.subs_imm(4, 4, 2)
    asm.b_cond("hs", "_cp_pi2")

    asm.label("_cp_pi2e")
    asm.add_imm(4, 4, 2)
    asm.faddp_d(6, 6)  # d6 = Phi
    asm.cbz(4, "_cp_pid")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(1, 1, 0)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 16)
    asm.dup_2d_elem0(0, 0)
    emit_exp_2d_inline_hoisted(asm, exp_lbls)
    asm.ldr_d(1, 2, 0)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 3, 0)
    asm.fadd_d(6, 6, 0)

    # Save inv_phi = 1.0 / Phi into fd_term[s * N + j] via hoisted post-inc x13!
    asm.label("_cp_pid")
    asm.ldr_d_lit(7, "_c_one")
    asm.fdiv_d(7, 7, 6)
    asm.str_d_post(7, 13, 8)

    # ln_P_new = (-1/theta[s]) * ln(Phi) using hoisted d20; update max_pdiff in d15
    asm.fmov_d(0, 6)
    asm.bl("_ln_d")
    asm.fmul_d(0, 0, 20)  # d0 = ln_P_new
    asm.ldr_d(1, 15, 0)  # old ln_P[j, s]
    asm.fsub_d(1, 0, 1)
    asm.fabs_d(1, 1)
    asm.fmax_d(15, 15, 1)  # propagate NaN!
    asm.str_d(0, 15, 0)

    asm.add(15, 15, 22, shift_lsl=3)  # next j in ln_P (+S*8)
    asm.add(23, 23, 21, shift_lsl=3)  # next j in pi (+N*8)
    asm.add(24, 24, 21, shift_lsl=3)  # next j in ln_tau (+N*8)
    asm.add(25, 25, 21, shift_lsl=3)  # next j in pi_prime (+N*8)
    asm.add_imm(27, 27, 1)
    asm.b("_cp_pj_loop")

    asm.label("_cp_pj_done")
    asm.add_imm(26, 26, 1)
    asm.b("_cp_ps_loop")

    asm.label("_cp_ps_done")
    asm.ldr_d_lit(0, c_ptol)
    asm.fcmp_d(15, 0)
    asm.b_cond("mi", "_cp_p_done")  # ordered < (FALSE on NaN!)
    # If non-finite, break early instead of burning 200 inner iterations
    asm.fmov_x_d(0, 15)
    asm.ubfx(0, 0, 52, 11)
    asm.cmp_imm(0, 0x7FF)
    asm.b_cond("eq", "_cp_p_done")
    asm.add_imm(20, 20, 1)
    asm.b("_cp_p_loop")
    asm.label("_cp_p_done")

    # Normalize pi_prime ONCE after p_loop converges using saved inv_phi in fd_term[0..S*N-1]!
    asm.ldr(21, 19, CTX_N)
    asm.ldr(22, 19, CTX_NXS)  # total rows = S * N
    asm.ldr(23, 19, CTX_PTR_FD_TERM)  # inv_phi[row]
    asm.ldr(24, 19, CTX_PTR_PI_PRIME)  # pi_prime[row * N + i]
    asm.movz(25, 0)
    asm.label("_cp_npp_row")
    asm.cmp(25, 22)
    asm.b_cond("hs", "_cp_npp_all_done")
    asm.ldr_d_post(7, 23, 8)
    asm.dup_2d_elem0(7, 7)
    asm.mov(3, 24)
    asm.mov(4, 21)
    asm.subs_imm(4, 4, 8)
    asm.b_cond("lo", "_cp_npp8e")
    asm.label("_cp_npp8")
    asm.ldp_q(0, 1, 3, 0)
    asm.ldp_q(2, 3, 3, 32)
    asm.fmul_2d(0, 0, 7)
    asm.fmul_2d(1, 1, 7)
    asm.fmul_2d(2, 2, 7)
    asm.fmul_2d(3, 3, 7)
    asm.stp_q(0, 1, 3, 0)
    asm.stp_q(2, 3, 3, 32)
    asm.add_imm(3, 3, 64)
    asm.subs_imm(4, 4, 8)
    asm.b_cond("hs", "_cp_npp8")
    asm.label("_cp_npp8e")
    asm.add_imm(4, 4, 8)
    asm.subs_imm(4, 4, 2)
    asm.b_cond("lo", "_cp_npp2e")
    asm.label("_cp_npp2")
    asm.ldr_q(0, 3, 0)
    asm.fmul_2d(0, 0, 7)
    asm.str_q_post(0, 3, 16)
    asm.subs_imm(4, 4, 2)
    asm.b_cond("hs", "_cp_npp2")
    asm.label("_cp_npp2e")
    asm.add_imm(4, 4, 2)
    asm.cbz(4, "_cp_nppd")
    asm.ldr_d(0, 3, 0)
    asm.fmul_d(0, 0, 7)
    asm.str_d(0, 3, 0)
    asm.label("_cp_nppd")
    asm.add(24, 24, 21, shift_lsl=3)
    asm.add_imm(25, 25, 1)
    asm.b("_cp_npp_row")
    asm.label("_cp_npp_all_done")

    # ==========================================================
    # STEP 2: Inner I-O goods market clearing (x_it = 0..299)
    # ==========================================================
    # Precompute fd_term[j, s] = alpha[j, s] * (w[j]*va[j] + deficit[j])
    asm.ldr(20, 19, CTX_PTR_FD_TERM)
    asm.ldr(21, 19, CTX_PTR_ALPHA)
    asm.ldr(22, 19, CTX_PTR_W)
    asm.ldr(23, 19, CTX_PTR_VA)
    asm.ldr(24, 19, CTX_PTR_DEFICIT)
    asm.ldr(25, 19, CTX_N)
    asm.ldr(26, 19, CTX_S)
    asm.movz(27, 0)  # j
    asm.label("_cp_fd_j")
    asm.cmp(27, 25)
    asm.b_cond("hs", "_cp_fd_done")
    asm.ldr_d_reg_lsl3(0, 22, 27)
    asm.ldr_d_reg_lsl3(1, 23, 27)
    asm.ldr_d_reg_lsl3(2, 24, 27)
    asm.fmadd_d(0, 0, 1, 2)  # I'_j
    asm.dup_2d_elem0(0, 0)
    asm.mov(3, 26)  # rem = S
    asm.label("_cp_fd2")
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_cp_fd1")
    asm.ldr_q_post(1, 21, 16)
    asm.fmul_2d(1, 1, 0)
    asm.str_q_post(1, 20, 16)
    asm.sub_imm(3, 3, 2)
    asm.b("_cp_fd2")
    asm.label("_cp_fd1")
    asm.cbz(3, "_cp_fd_jn")
    asm.ldr_d_post(1, 21, 8)
    asm.fmul_d(1, 1, 0)
    asm.str_d_post(1, 20, 8)
    asm.label("_cp_fd_jn")
    asm.add_imm(27, 27, 1)
    asm.b("_cp_fd_j")
    asm.label("_cp_fd_done")

    # Goods-clearing fixed-point loop: x20 = x_it (0..299)
    asm.movz(20, 0)
    asm.label("_cp_x_loop")
    asm.cmp_imm(20, 300)
    asm.b_cond("hs", "_cp_x_done")

    asm.bl("_compute_y_sec")

    # X_new[j, r] = fd_term[j, r] + sum_s Y_sec[s, j] * gamma[j, s, r]
    asm.movi_2d_zero(14)  # d14 = max_xdiff = 0.0
    asm.ldr_d_lit(15, c_tiny)  # d15 = max_xval = 1e-30
    asm.ldr(21, 19, CTX_N)  # N
    asm.ldr(22, 19, CTX_S)  # S
    asm.ldr(23, 19, CTX_PTR_FD_TERM)  # advances by S*8 per j
    asm.ldr(24, 19, CTX_PTR_X_NEW)  # advances by S*8 per j
    asm.ldr(25, 19, CTX_PTR_X)  # advances by S*8 per j
    asm.ldr(26, 19, CTX_PTR_GAMMA)  # advances by S*8 per (j, s)
    asm.movz(27, 0)  # j = 0

    asm.label("_cp_xj_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_cp_xj_done")

    # Copy fd_term[j, 0..S-1] -> X_new[j, 0..S-1] (4x unrolled ldp_q/stp_q)
    asm.mov(0, 23)
    asm.mov(1, 24)
    asm.mov(2, 22)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", "_cp_xc8e")
    asm.label("_cp_xc8")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 0, 32)
    asm.stp_q_post(0, 1, 1, 32)
    asm.stp_q_post(2, 3, 1, 32)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", "_cp_xc8")
    asm.label("_cp_xc8e")
    asm.add_imm(2, 2, 8)
    asm.subs_imm(2, 2, 2)
    asm.b_cond("lo", "_cp_xc2e")
    asm.label("_cp_xc2")
    asm.ldr_q_post(0, 0, 16)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 2)
    asm.b_cond("hs", "_cp_xc2")
    asm.label("_cp_xc2e")
    asm.add_imm(2, 2, 2)
    asm.cbz(2, "_cp_xcd")
    asm.ldr_d(0, 0, 0)
    asm.str_d(0, 1, 0)
    asm.label("_cp_xcd")

    # Accumulate over s = 0..S-1: X_new[j, r] += Y_sec[s * N + j] * gamma[j, s, r]
    asm.ldr(8, 19, CTX_PTR_Y_SEC)
    asm.add(8, 8, 27, shift_lsl=3)  # x8 = &Y_sec[0 * N + j], advances by N*8 per s
    asm.movz(9, 0)  # s = 0
    asm.label("_cp_xs_loop")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_cp_xs_done")
    asm.ldr_d(7, 8, 0)  # Y_sec[s, j]
    asm.dup_2d_elem0(7, 7)
    _emit_axpy_2d(asm, 24, 26, 22, 7, "_cp_xax")
    asm.add(8, 8, 21, shift_lsl=3)
    asm.add(26, 26, 22, shift_lsl=3)
    asm.add_imm(9, 9, 1)
    asm.b("_cp_xs_loop")
    asm.label("_cp_xs_done")

    # Diff & copy X_new[j, 0..S-1] -> X[j, 0..S-1]
    asm.mov(0, 24)  # X_new row
    asm.mov(1, 25)  # X row
    asm.mov(2, 22)  # rem = S
    asm.label("_cp_xdiff_l")
    asm.cbz(2, "_cp_xdiff_d")
    asm.ldr_d_post(0, 0, 8)  # xn
    asm.ldr_d(1, 1, 0)  # x_old
    asm.fsub_d(1, 0, 1)
    asm.fabs_d(1, 1)
    asm.fmax_d(14, 14, 1)  # propagate NaN!
    asm.fmax_d(15, 15, 0)  # propagate NaN!
    asm.str_d_post(0, 1, 8)
    asm.sub_imm(2, 2, 1)
    asm.b("_cp_xdiff_l")
    asm.label("_cp_xdiff_d")

    asm.add(23, 23, 22, shift_lsl=3)
    asm.add(24, 24, 22, shift_lsl=3)
    asm.add(25, 25, 22, shift_lsl=3)
    asm.add_imm(27, 27, 1)
    asm.b("_cp_xj_loop")

    asm.label("_cp_xj_done")
    asm.ldr_d_lit(0, c_xtol)
    asm.fmul_d(0, 0, 15)  # 1e-14 * max_xval
    asm.fcmp_d(14, 0)
    asm.b_cond("mi", "_cp_x_done")  # ordered < (FALSE on NaN!)
    asm.fmov_x_d(0, 14)
    asm.ubfx(0, 0, 52, 11)
    asm.cmp_imm(0, 0x7FF)
    asm.b_cond("eq", "_cp_x_done")
    asm.add_imm(20, 20, 1)
    asm.b("_cp_x_loop")
    asm.label("_cp_x_done")

    # ==========================================================
    # STEP 3: Labor market clearing & outer wage update
    # ==========================================================
    asm.bl("_compute_y_sec")

    asm.ldr(20, 19, CTX_N)  # N
    asm.ldr(21, 19, CTX_S)  # S
    asm.ldr(22, 19, CTX_PTR_BETA)  # beta[i*S + s]
    asm.ldr(23, 19, CTX_PTR_Y_NEW)  # y_new[i]
    asm.ldr(24, 19, CTX_PTR_W)
    asm.ldr(25, 19, CTX_PTR_VA)
    asm.movi_2d_zero(15)  # d15 = max_res = 0.0
    asm.movz(26, 0)  # i = 0

    asm.label("_cp_lab_i")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_cp_lab_done")
    asm.movi_2d_zero(6)  # d6 = va_new = 0.0
    asm.ldr(8, 19, CTX_PTR_Y_SEC)
    asm.add(8, 8, 26, shift_lsl=3)  # &Y_sec[0 * N + i]
    asm.movz(27, 0)  # s = 0
    asm.label("_cp_lab_s")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_cp_lab_sn")
    asm.ldr_d_post(0, 22, 8)  # beta[i, s]
    asm.ldr_d(1, 8, 0)  # Y_sec[s, i]
    asm.fmadd_d(6, 0, 1, 6)
    asm.add(8, 8, 20, shift_lsl=3)
    asm.add_imm(27, 27, 1)
    asm.b("_cp_lab_s")

    asm.label("_cp_lab_sn")
    asm.str_d_reg_lsl3(6, 23, 26)  # y_new[i] = va_new
    asm.ldr_d_reg_lsl3(1, 24, 26)  # w[i]
    asm.ldr_d_reg_lsl3(2, 25, 26)  # va[i]
    asm.fmsub_d(0, 1, 2, 6)  # va_new - w[i]*va[i]
    asm.fabs_d(0, 0)
    asm.fdiv_d(0, 0, 2)
    asm.fmax_d(15, 15, 0)  # propagate NaN!
    asm.add_imm(26, 26, 1)
    asm.b("_cp_lab_i")

    asm.label("_cp_lab_done")
    asm.str_d(15, 19, CTX_CUR_MAX_RES)
    asm.ldr_d(0, 19, CTX_TOL)
    asm.fcmp_d(15, 0)
    asm.b_cond("mi", "_cp_outer_done")  # strictly ordered < (FALSE on NaN/Inf!)

    # Non-finite residual -> flag non-convergence and stop immediately
    asm.fmov_x_d(0, 15)
    asm.ubfx(0, 0, 52, 11)
    asm.cmp_imm(0, 0x7FF)
    asm.b_cond("eq", "_cp_nonconv")

    # Iteration cap reached without convergence -> keep w, ln_P, max_res synchronized!
    asm.ldr(0, 19, CTX_MAX_ITER)
    asm.cmp(28, 0)
    asm.b_cond("hs", "_cp_nonconv")

    asm.bl("_update_wages_norm")
    asm.add_imm(28, 28, 1)
    asm.b("_cp_outer")

    asm.label("_cp_nonconv")
    asm.movz(0, 1)
    asm.str(0, 19, CTX_NONCONV)

    asm.label("_cp_outer_done")
    asm.ldp_post(28, 12, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_store_scenario_output(asm: Arm64Asm) -> None:
    """Subroutine _store_scen_out: populate out_all[m] = [iters, max_res, (w, P, W_wage, W_exp)*N]."""
    asm.label("_store_scen_out")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    asm.ldr(20, 19, CTX_N)
    asm.ldr(21, 19, CTX_S)
    asm.ldr(22, 19, CTX_CUR_M)
    # stride = 4 * N + 2 doubles
    asm.lsl_imm(0, 20, 2)
    asm.add_imm(0, 0, 2)
    asm.mul(0, 22, 0)
    asm.ldr(23, 19, CTX_PTR_OUT_ALL)
    asm.add(23, 23, 0, shift_lsl=3)  # x23 = slot ptr

    # slot[0] = (double)iters, slot[1] = max_res
    asm.ldr(0, 19, CTX_CUR_ITERS)
    asm.ucvtf_d_x(0, 0)
    asm.str_d_post(0, 23, 8)
    asm.ldr_d(0, 19, CTX_CUR_MAX_RES)
    asm.str_d_post(0, 23, 8)

    asm.ldr(24, 19, CTX_PTR_ALPHA)
    asm.ldr(25, 19, CTX_PTR_LN_P)
    asm.movz(26, 0)  # i = 0

    asm.label("_sout_i")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_sout_done")

    # ln_P_agg = sum_s alpha[i, s] * ln_P[i, s]
    asm.movi_2d_zero(6)
    asm.movz(27, 0)
    asm.label("_sout_s")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_sout_sd")
    asm.ldr_d_post(0, 24, 8)
    asm.ldr_d_post(1, 25, 8)
    asm.fmadd_d(6, 0, 1, 6)
    asm.add_imm(27, 27, 1)
    asm.b("_sout_s")
    asm.label("_sout_sd")

    # hat_P = exp(ln_P_agg) via _exp_2d
    asm.dup_2d_elem0(0, 6)
    asm.bl("_exp_2d")
    asm.fmov_d(6, 0)  # d6 = hat_P

    asm.ldr(0, 19, CTX_PTR_W)
    asm.ldr_d_reg_lsl3(1, 0, 26)  # w[i]
    asm.ldr(0, 19, CTX_PTR_VA)
    asm.ldr_d_reg_lsl3(2, 0, 26)  # va[i]
    asm.ldr(0, 19, CTX_PTR_DEFICIT)
    asm.ldr_d_reg_lsl3(3, 0, 26)  # deficit[i]

    asm.fadd_d(4, 2, 3)  # I_base = va + deficit
    asm.fmadd_d(5, 1, 2, 3)  # I_prime = w*va + deficit
    asm.fdiv_d(2, 1, 6)  # W_wage = w / hat_P
    asm.fdiv_d(5, 5, 4)  # I_prime / I_base
    asm.fdiv_d(5, 5, 6)  # W_exp = (I_prime / I_base) / hat_P

    asm.str_d_post(1, 23, 8)  # hat_w
    asm.str_d_post(6, 23, 8)  # hat_P
    asm.str_d_post(2, 23, 8)  # W_wage
    asm.str_d_post(5, 23, 8)  # W_exp

    asm.add_imm(26, 26, 1)
    asm.b("_sout_i")

    asm.label("_sout_done")
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_hatalgebra_binary(out_path: pathlib.Path) -> dict:
    """Assemble and emit signed standalone `silicon_hatalgebra` ARM64 Mach-O binary."""
    asm = Arm64Asm()
    asm.add_f64_const("_c_one", 1.0)
    asm.add_f64_const("_c_1000", 1000.0)
    exp_lbls = add_neon_exp_constants(asm, prefix="_exp")

    # =========================================================================
    # ENTRY POINT _start (macOS arm64 LC_MAIN: x0 = argc, x1 = argv)
    # =========================================================================
    asm.label("_start")
    asm.cmp_imm(0, 2)
    asm.b_cond("hs", "_argc_ok")
    emit_write_literal(asm, "_usage_str", b"Usage: silicon_hatalgebra <dataset.bin> [out.bin]\n")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.mov(20, 0)  # x20 = argc
    asm.mov(21, 1)  # x21 = argv
    asm.ldr(0, 21, 8)  # x0 = argv[1] (input path)
    asm.movz(1, 64)  # min_size = 64 bytes
    asm.bl("_open_mmap_ro")
    asm.mov(22, 0)  # x22 = mapped input file base ptr
    asm.mov(23, 1)  # x23 = input file size

    # Validate 8-byte magic == "HATALG01"
    asm.ldr(0, 22, 0)
    asm.mov_imm64(1, MAGIC_HATALG01)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_write_literal(asm, "_badmagic_str", b"ERROR: Invalid HATALG01 magic header\n")
    emit_exit(asm, 2)

    asm.label("_magic_ok")
    # Load header integers: N(8), S(12), M(16), flags(20), ref_idx(24), max_iter(28)
    asm.ldr_w(24, 22, 8)  # x24 = N
    asm.ldr_w(25, 22, 12)  # x25 = S
    asm.ldr_w(26, 22, 16)  # x26 = M
    asm.ldr_w(27, 22, 20)  # x27 = flags

    # Validate header dimensions & parameters before any pointer math or allocation
    # Bounds (1 <= N,S <= 10000; 1 <= M <= 100000) prevent 64-bit size overflow:
    # max payload bytes = 64 + 8*(1+M)*S*N*N <= 8.01e17 < 2^63.
    asm.cbz(24, "_bad_input")
    asm.cbz(25, "_bad_input")
    asm.cbz(26, "_bad_input")
    asm.mov_imm64(0, 10000)
    asm.cmp(24, 0)
    asm.b_cond("hi", "_bad_input")
    asm.cmp(25, 0)
    asm.b_cond("hi", "_bad_input")
    asm.mov_imm64(0, 100000)
    asm.cmp(26, 0)
    asm.b_cond("hi", "_bad_input")
    asm.cmp_imm(27, 7)
    asm.b_cond("hi", "_bad_input")

    # Validate 0 <= ref_idx < N and max_iter >= 1
    asm.ldr_w(0, 22, 24)
    asm.cmp(0, 24)
    asm.b_cond("hs", "_bad_input")
    asm.ldr_w(0, 22, 28)
    asm.cbz(0, "_bad_input")

    # Validate tol: finite and > 0.0
    asm.ldr_d(0, 22, 32)
    asm.fmov_x_d(0, 0)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 0x7FF)
    asm.b_cond("eq", "_bad_input")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_tol_ok")
    asm.b("_bad_input")
    asm.label("_tol_ok")

    # Validate damp: finite and 0.0 < damp <= 1.0
    asm.ldr_d(1, 22, 40)
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_damp_pos")
    asm.b("_bad_input")
    asm.label("_damp_pos")
    asm.ldr_d_lit(2, "_c_one")
    asm.fcmp_d(1, 2)
    asm.b_cond("ls", "_damp_ok")  # ordered <= (FALSE on NaN!)
    asm.b("_bad_input")
    asm.label("_damp_ok")

    # Compute exact required payload size in bytes and validate file_size >= required_bytes
    asm.mul(8, 24, 25)  # x8 = N * S
    asm.mul(9, 8, 24)  # x9 = S * N * N

    asm.add(12, 25, 24, shift_lsl=1)  # S + 2*N
    asm.add(12, 12, 8, shift_lsl=1)  # + 2*N*S
    asm.tbz(27, 0, "_exp_no_gamma")
    asm.mul(13, 8, 25)  # N * S * S
    asm.add(12, 12, 13)
    asm.label("_exp_no_gamma")
    asm.add_imm(13, 26, 1)  # 1 + M
    asm.mul(13, 13, 9)  # (1 + M) * S * N * N
    asm.add(12, 12, 13)
    asm.lsl_imm(12, 12, 3)  # * 8 bytes
    asm.add_imm(12, 12, 64)  # + 64-byte header
    asm.cmp(23, 12)
    asm.b_cond("hs", "_payload_ok")

    asm.label("_bad_input")
    emit_write_literal(asm, "_badinput_str", b"ERROR: Invalid or truncated HATALG01 input\n")
    emit_exit(asm, 2)

    asm.label("_payload_ok")
    # Compute total scratchpad slab size (in bytes):
    #   CTX_HEADER_BYTES (384)
    #   + 4 * N * 8             (w, ln_w, y_new, tmp_v)
    #   + 2 * N * S * 8         (ln_P, ln_c)
    #   + S * N * N * 8         (ln_tau)
    #   + has_io * (S*N*N*8 + 4*N*S*8)  (pi_prime, X, X_new, Y_sec, fd_term)
    #   + M * (4*N + 2) * 8     (out_all)
    #   + 4096 safety padding
    asm.movz(10, CTX_HEADER_BYTES)
    asm.add(10, 10, 24, shift_lsl=5)  # + 4*N*8
    asm.add(10, 10, 8, shift_lsl=4)  # + 2*N*S*8
    asm.add(10, 10, 9, shift_lsl=3)  # + S*N*N*8

    asm.tbz(27, 0, "_sz_no_io")
    asm.add(10, 10, 9, shift_lsl=3)  # + pi_prime (S*N*N*8)
    asm.add(10, 10, 8, shift_lsl=5)  # + 4*N*S*8 (X, X_new, Y_sec, fd_term)
    asm.label("_sz_no_io")

    asm.lsl_imm(11, 24, 2)  # 4*N
    asm.add_imm(11, 11, 2)  # 4*N + 2
    asm.mul(11, 11, 26)  # M * (4*N + 2)
    asm.lsl_imm(11, 11, 3)  # out_all_bytes
    asm.add(10, 10, 11)
    asm.add_imm(10, 10, 1, shift12=True)  # +4096 padding

    # Save x8 (N*S), x9 (S*N*N), x11 (out_all_bytes) in callee-saved? Use stack!
    asm.stp_pre(8, 9, SP, -16)
    asm.stp_pre(11, 12, SP, -16)
    emit_mmap_anon(asm, 10, 19)  # x19 = scratch slab base!
    asm.ldp_post(11, 12, SP, 16)
    asm.ldp_post(8, 9, SP, 16)

    # Populate Context Block at [x19, #...]
    asm.str(24, 19, CTX_N)
    asm.str(25, 19, CTX_S)
    asm.str(26, 19, CTX_M)
    asm.str(27, 19, CTX_FLAGS)
    asm.ldr_w(0, 22, 24)
    asm.str(0, 19, CTX_REF_IDX)
    asm.ldr_w(0, 22, 28)
    asm.str(0, 19, CTX_MAX_ITER)
    asm.ldr_d(0, 22, 32)  # tol
    asm.str_d(0, 19, CTX_TOL)
    asm.ldr_d(1, 22, 40)  # damp
    asm.str_d(1, 19, CTX_DAMP)
    asm.ldr_d_lit(2, "_c_one")
    asm.fsub_d(2, 2, 1)  # 1.0 - damp
    asm.str_d(2, 19, CTX_ONE_MINUS_DAMP)
    asm.str(8, 19, CTX_NXS)
    asm.str(9, 19, CTX_SXNXN)
    asm.str(11, 19, CTX_OUT_BYTES)
    asm.movz(0, 0)
    asm.str(0, 19, CTX_NONCONV)

    # Optional argv[2] out path
    asm.movz(0, 0)
    asm.cmp_imm(20, 3)
    asm.b_cond("lo", "_no_out_arg")
    asm.ldr(0, 21, 16)
    asm.label("_no_out_arg")
    asm.str(0, 19, CTX_PTR_OUT_PATH)

    # Walk input file pointers starting at x22 + 64
    asm.add_imm(0, 22, 64)
    asm.str(0, 19, CTX_PTR_THETA)
    asm.add(0, 0, 25, shift_lsl=3)  # + S*8
    asm.str(0, 19, CTX_PTR_VA)
    asm.add(0, 0, 24, shift_lsl=3)  # + N*8
    asm.str(0, 19, CTX_PTR_DEFICIT)
    asm.add(0, 0, 24, shift_lsl=3)  # + N*8
    asm.str(0, 19, CTX_PTR_ALPHA)
    asm.add(0, 0, 8, shift_lsl=3)  # + N*S*8
    asm.str(0, 19, CTX_PTR_BETA)
    asm.add(0, 0, 8, shift_lsl=3)  # + N*S*8

    asm.movz(1, 0)
    asm.tbz(27, 0, "_in_no_gamma")
    asm.mov(1, 0)
    asm.mul(2, 8, 25)  # N * S * S
    asm.add(0, 0, 2, shift_lsl=3)
    asm.label("_in_no_gamma")
    asm.str(1, 19, CTX_PTR_GAMMA)
    asm.str(0, 19, CTX_PTR_PI)
    asm.add(0, 0, 9, shift_lsl=3)  # + S*N*N*8
    asm.str(0, 19, CTX_PTR_TAU_ALL)

    # Carve scratch pointers starting at x19 + CTX_HEADER_BYTES
    asm.add_imm(0, 19, CTX_HEADER_BYTES)
    asm.str(0, 19, CTX_PTR_W)
    asm.add(0, 0, 24, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_LN_W)
    asm.add(0, 0, 24, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_Y_NEW)
    asm.add(0, 0, 24, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_TMP_V)
    asm.add(0, 0, 24, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_LN_P)
    asm.add(0, 0, 8, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_LN_C)
    asm.add(0, 0, 8, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_LN_TAU)
    asm.add(0, 0, 9, shift_lsl=3)

    asm.tbz(27, 0, "_sc_no_io")
    asm.str(0, 19, CTX_PTR_PI_PRIME)
    asm.add(0, 0, 9, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_X)
    asm.add(0, 0, 8, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_X_NEW)
    asm.add(0, 0, 8, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_Y_SEC)
    asm.add(0, 0, 8, shift_lsl=3)
    asm.str(0, 19, CTX_PTR_FD_TERM)
    asm.add(0, 0, 8, shift_lsl=3)
    asm.label("_sc_no_io")
    asm.str(0, 19, CTX_PTR_OUT_ALL)

    # Validate theta[0..S-1] > 0 & finite, and va[0..N-1] > 0 & va[i]+deficit[i] > 0 & finite,
    # while computing world_va = sum_i va[i]
    asm.ldr(0, 19, CTX_PTR_THETA)
    asm.movz(1, 0)
    asm.label("_chk_th_loop")
    asm.cmp(1, 25)
    asm.b_cond("hs", "_chk_th_done")
    asm.ldr_d_reg_lsl3(0, 0, 1)
    asm.fmov_x_d(2, 0)
    asm.ubfx(2, 2, 52, 11)
    asm.cmp_imm(2, 0x7FF)
    asm.b_cond("eq", "_bad_input")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_chk_th_ok")
    asm.b("_bad_input")
    asm.label("_chk_th_ok")
    asm.add_imm(1, 1, 1)
    asm.b("_chk_th_loop")
    asm.label("_chk_th_done")

    asm.ldr(0, 19, CTX_PTR_VA)
    asm.ldr(3, 19, CTX_PTR_DEFICIT)
    asm.movi_2d_zero(6)
    asm.movz(1, 0)
    asm.label("_wva_loop")
    asm.cmp(1, 24)
    asm.b_cond("hs", "_wva_done")
    asm.ldr_d_reg_lsl3(0, 0, 1)  # va[i]
    asm.fmov_x_d(2, 0)
    asm.ubfx(2, 2, 52, 11)
    asm.cmp_imm(2, 0x7FF)
    asm.b_cond("eq", "_bad_input")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_va_pos_ok")
    asm.b("_bad_input")
    asm.label("_va_pos_ok")
    asm.ldr_d_reg_lsl3(1, 3, 1)  # deficit[i]
    asm.fadd_d(1, 0, 1)  # I_base[i] = va[i] + deficit[i]
    asm.fmov_x_d(2, 1)
    asm.ubfx(2, 2, 52, 11)
    asm.cmp_imm(2, 0x7FF)
    asm.b_cond("eq", "_bad_input")
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_ib_pos_ok")
    asm.b("_bad_input")
    asm.label("_ib_pos_ok")
    asm.fadd_d(6, 6, 0)
    asm.add_imm(1, 1, 1)
    asm.b("_wva_loop")
    asm.label("_wva_done")
    asm.str_d(6, 19, CTX_WORLD_VA)

    # Start Apple Silicon hardware cycle-counter timer
    asm.mrs_cntvct(0)
    asm.str(0, 19, CTX_T0_TICKS)

    # Loop over all scenarios m = 0 .. M-1
    asm.movz(20, 0)  # m = 0
    asm.ldr(21, 19, CTX_M)
    asm.ldr(22, 19, CTX_PTR_TAU_ALL)
    asm.ldr(23, 19, CTX_SXNXN)
    asm.ldr(24, 19, CTX_FLAGS)

    asm.label("_scen_loop")
    asm.cmp(20, 21)
    asm.b_cond("hs", "_scen_done")
    asm.str(20, 19, CTX_CUR_M)
    asm.str(22, 19, CTX_CUR_TAU_M)

    asm.bl("_compute_ln_tau")

    asm.tbnz(24, 0, "_run_cp")
    asm.bl("_solve_dek_1s")
    asm.b("_scen_store")
    asm.label("_run_cp")
    asm.bl("_solve_cp_io")

    asm.label("_scen_store")
    asm.bl("_store_scen_out")

    asm.add(22, 22, 23, shift_lsl=3)  # next scenario tau block
    asm.add_imm(20, 20, 1)
    asm.b("_scen_loop")

    asm.label("_scen_done")
    # Stop hardware timer and compute COMPUTE_MS = (t1 - t0) * 1000.0 / freq
    asm.mrs_cntvct(0)
    asm.ldr(1, 19, CTX_T0_TICKS)
    asm.sub(0, 0, 1)
    asm.mrs_cntfrq(2)
    asm.ucvtf_d_x(0, 0)
    asm.ucvtf_d_x(1, 2)
    asm.ldr_d_lit(2, "_c_1000")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(8, 0, 1)  # d8 = compute_ms

    # Print COMPUTE_MS & SCENARIOS
    emit_write_literal(asm, "_lbl_cms", b"COMPUTE_MS=")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64_17")
    emit_print_newline(asm, "_nl1")

    emit_write_literal(asm, "_lbl_sc", b"SCENARIOS=")
    asm.ldr(0, 19, CTX_M)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_nl2")

    emit_write_literal(asm, "_lbl_conv", b"CONVERGED=")
    asm.ldr(0, 19, CTX_NONCONV)
    asm.cmp_imm(0, 0)
    asm.cset(0, "eq")
    asm.bl("_print_u64")
    emit_print_newline(asm, "_nl2b")

    # Print up to 5 scenarios summary at 17 significant digits
    asm.ldr(21, 19, CTX_M)
    asm.cmp_imm(21, 5)
    asm.b_cond("ls", "_pm_ok")
    asm.movz(21, 5)
    asm.label("_pm_ok")

    asm.ldr(22, 19, CTX_PTR_OUT_ALL)
    asm.ldr(23, 19, CTX_N)
    asm.lsl_imm(23, 23, 2)
    asm.add_imm(23, 23, 2)  # slot stride in doubles
    asm.movz(20, 0)

    asm.label("_p_loop")
    asm.cmp(20, 21)
    asm.b_cond("hs", "_p_done")
    emit_write_literal(asm, "_lbl_s", b"SCENARIO=")
    asm.mov(0, 20)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_lbl_it", b" ITERS=")
    asm.ldr_d(0, 22, 0)
    asm.fcvtzs_x_d(0, 0)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_lbl_mr", b" MAX_RESIDUAL=")
    asm.ldr_d(0, 22, 8)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_hw0", b" HAT_W_0=")
    asm.ldr_d(0, 22, 16)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_we0", b" WELFARE_EXP_0=")
    asm.ldr_d(0, 22, 40)
    asm.bl("_print_f64_17")
    emit_print_newline(asm, "_nl3")

    asm.add(22, 22, 23, shift_lsl=3)
    asm.add_imm(20, 20, 1)
    asm.b("_p_loop")
    asm.label("_p_done")

    # Write optional binary output file if argv[2] was provided
    asm.ldr(0, 19, CTX_PTR_OUT_PATH)
    asm.cbz(0, "_exit_ok")
    asm.ldr(1, 19, CTX_PTR_OUT_ALL)
    asm.ldr(2, 19, CTX_OUT_BYTES)
    asm.bl("_write_file")

    asm.label("_exit_ok")
    asm.ldr(0, 19, CTX_NONCONV)
    asm.cbz(0, "_exit_zero")
    emit_exit(asm, 6)
    asm.label("_exit_zero")
    emit_exit(asm, 0)

    # =========================================================================
    # SUBROUTINES (all zero-libc, zero-libm)
    # =========================================================================
    _emit_compute_ln_tau(asm)
    _emit_compute_ln_w(asm)
    _emit_update_wages_and_norm(asm)
    _emit_solve_dek_1s(asm, exp_lbls)
    _emit_compute_y_sec(asm)
    _emit_solve_cp_io(asm, exp_lbls)
    _emit_store_scenario_output(asm)
    emit_exp_2d_subroutine(asm, exp_lbls, "_exp_2d")
    emit_ln_d_subroutine(asm, "_ln_d")
    emit_print_f64_17_subroutine(asm, "_print_f64_17")
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_write_file_subroutine(asm, "_write_file")

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(
        machine_bytes=machine_bytes,
        code_len=code_len,
        out_path=out_path,
        identifier="silicon_hatalgebra",
    )


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_path = repo_root / "build" / "silicon_hatalgebra"
    info = build_hatalgebra_binary(out_path)
    print(
        f"Emitted {info['binary']}: {info['total_bytes']:,} bytes "
        f"({info['total_bytes'] / 1024:.2f} KiB, {info['instruction_count']:,} instrs, "
        f"{info['rodata_bytes']} B rodata, sha256={info['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
