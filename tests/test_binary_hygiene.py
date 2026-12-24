"""Binary size, code signature, zero-symbol linkage, disassembly, CI-local, privacy & manifest tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_hatalgebra"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
GITATTRIBUTES_PATH = REPO_ROOT / ".gitattributes"
MAX_BINARY_BYTES = 32768  # 32 KiB
ALLOWED_DYLIB = "/usr/lib/libSystem.B.dylib"
HOME_PATH_LEAK_RE = re.compile(r"(?:/Users/|/home/|C:\\\\Users\\\\)[A-Za-z0-9._-]+")
PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|icloud|protonmail|live)\.com\b",
    re.IGNORECASE,
)
INVALID_OPCODE_PATTERNS = (
    re.compile(r"\.long\b"),
    re.compile(r"\.word\b"),
    re.compile(r"<unknown>", re.IGNORECASE),
    re.compile(r"\budf\b", re.IGNORECASE),
    re.compile(r"\bunimplemented\b", re.IGNORECASE),
    re.compile(r"\?\?\?"),
)
MOV_SP_RE = re.compile(r"\bmov\s+x\d+,\s*sp\b", re.IGNORECASE)
EXT_MATH_CALL_RE = re.compile(r"\bbl\s+_(?:exp|log|pow|simd_exp)\b", re.IGNORECASE)


def test_binary_size_within_32kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    size = BINARY.stat().st_size
    assert size <= MAX_BINARY_BYTES, f"Binary too large: {size} bytes > {MAX_BINARY_BYTES} bytes"


def test_binary_codesign_valid() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed: {proc.stderr.strip()}"


def test_binary_zero_undefined_symbols() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u failed ({proc.returncode}): {proc.stderr.strip()}"
    assert proc.stdout.strip() == "", f"Unexpected undefined symbols: {proc.stdout!r}"


def test_binary_full_disassembly_hygiene() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-tv", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"otool -tv failed: {proc.stderr.strip()}"
    inst_lines = [line for line in proc.stdout.splitlines() if line.startswith("0000000")]
    assert len(inst_lines) >= 1000, f"Unexpectedly small instruction stream: {len(inst_lines)}"
    for line in inst_lines:
        for pat in INVALID_OPCODE_PATTERNS:
            assert not pat.search(line), f"Invalid opcode in disassembly: {line}"
        assert not MOV_SP_RE.search(line), f"Forbidden mov x*, sp in disassembly: {line}"
        assert not EXT_MATH_CALL_RE.search(line), f"Forbidden external math call: {line}"


def test_binary_zero_third_party_libraries() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    deps = [line.split(" (", 1)[0] for line in lines[1:]]
    assert deps == [ALLOWED_DYLIB], f"Unexpected linked libraries: {deps}"


def test_no_github_workflows_directory() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), f"Forbidden hosted CI directory exists: {workflows_dir}"


def test_gitattributes_pins_lf_and_binary() -> None:
    assert GITATTRIBUTES_PATH.is_file(), "Missing .gitattributes to pin LF/binary line endings"
    txt = GITATTRIBUTES_PATH.read_text(encoding="utf-8")
    assert "*.json text eol=lf" in txt
    assert "*.bin binary" in txt


def test_zero_local_home_paths_or_personal_emails_in_tracked_text_files() -> None:
    scan_dirs = ("silicon", "baselines", "benchmarks", "scripts", "tests")
    scan_files = [REPO_ROOT / "README.md", REPO_ROOT / "pyproject.toml", GITATTRIBUTES_PATH]
    scan_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt"}
    for d in scan_dirs:
        p = REPO_ROOT / d
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and f.suffix in scan_exts:
                    scan_files.append(f)
    for f in scan_files:
        if f.is_file():
            txt = f.read_text(encoding="utf-8", errors="ignore")
            m_path = HOME_PATH_LEAK_RE.search(txt)
            assert m_path is None, f"Local home path leak {m_path.group(0)!r} in {f.relative_to(REPO_ROOT)}"
            m_email = PERSONAL_EMAIL_RE.search(txt)
            assert m_email is None, (
                f"Personal email leak {m_email.group(0)!r} in {f.relative_to(REPO_ROOT)}"
            )


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert len(files) >= 4, "Manifest missing expected dataset entries"
    for entry in files:
        rel_path = entry["file"]
        target = REPO_ROOT / rel_path
        assert target.is_file(), f"Manifest file missing on disk: {target}"
        actual_size = target.stat().st_size
        assert actual_size == entry["size_bytes"], (
            f"Size mismatch for {rel_path}: actual={actual_size}, expected={entry['size_bytes']}"
        )
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == entry["sha256"], (
            f"SHA-256 mismatch for {rel_path}: actual={digest}, expected={entry['sha256']}"
        )
