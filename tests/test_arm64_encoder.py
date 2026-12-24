"""Verify raw ARM64 & 128-bit NEON instruction encodings against Apple's otool -tv."""

from __future__ import annotations

import pathlib
import re
import subprocess

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_hatalgebra"

INVALID_PATTERNS = (
    re.compile(r"\.long\b"),
    re.compile(r"\.word\b"),
    re.compile(r"<unknown>", re.IGNORECASE),
    re.compile(r"\budf\b", re.IGNORECASE),
    re.compile(r"\bunimplemented\b", re.IGNORECASE),
    re.compile(r"\?\?\?"),
)
MOV_SP_RE = re.compile(r"\bmov\s+x\d+,\s*sp\b", re.IGNORECASE)


def _disassemble(path: pathlib.Path) -> str:
    proc = subprocess.run(["otool", "-tv", str(path)], capture_output=True, text=True, check=True)
    return proc.stdout


def test_hatalgebra_opcodes_all_valid_and_zero_mov_sp() -> None:
    assert BINARY.is_file(), f"Missing binary {BINARY}; emit with silicon/kernel_hatalgebra.py"
    disasm = _disassemble(BINARY)
    lines = [line for line in disasm.splitlines() if line.startswith("0000000")]
    assert len(lines) >= 800, f"Expected >= 800 instructions, got {len(lines)}"
    for line in lines:
        for pat in INVALID_PATTERNS:
            assert not pat.search(line), f"Invalid/unrecognized opcode in binary: {line}"
        assert not MOV_SP_RE.search(line), f"Forbidden mov x*, sp instruction detected: {line}"


def test_neon_transcendental_and_timer_opcodes_decode_cleanly(tmp_path: pathlib.Path) -> None:
    asm = Arm64Asm()
    asm.add_f64x2_const("v_one", 1.0, 2.0)
    asm.label("_start")
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldr_q_lit(0, "v_one")
    asm.frintn_2d(1, 0)
    asm.fcvtns_2d(2, 0)
    asm.add_2d(3, 2, 2)
    asm.shl_2d_imm(3, 3, 52)
    asm.fmax_2d(4, 0, 1)
    asm.fmin_2d(5, 4, 1)
    asm.fmla_2d(5, 4, 0)
    asm.fmls_2d(5, 4, 0)
    asm.fmax_d(6, 5, 4)
    asm.fmaxnm_d(7, 5, 4)
    asm.mrs_cntvct(8)
    asm.mrs_cntfrq(9)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    raw, code_len = asm.assemble()
    sample = tmp_path / "isa_sample"
    emit_macho_arm64(raw, code_len, sample, identifier="isa_sample")
    disasm = _disassemble(sample)

    for expected in (
        "frintn.2d",
        "fcvtns.2d",
        "add.2d",
        "shl.2d",
        "fmax.2d",
        "fmin.2d",
        "fmla.2d",
        "fmls.2d",
        "fmax\td6",
        "fmaxnm",
        "CNTVCT_EL0",
        "CNTFRQ_EL0",
    ):
        assert expected in disasm, f"Missing expected decoded mnemonic {expected!r}:\n{disasm}"
    for line in disasm.splitlines():
        if line.startswith("0000000"):
            for pat in INVALID_PATTERNS:
                assert not pat.search(line), f"Invalid opcode in ISA sample: {line}"
