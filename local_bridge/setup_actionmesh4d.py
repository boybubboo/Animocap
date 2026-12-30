#!/usr/bin/env python3
"""ActionRig Studio - ActionMesh v2 4D One-Click Windows Setup.

Installs Visual Studio 2022 C++ Build Tools and NVIDIA CUDA Toolkit (if missing),
loads vcvars64 + CUDA environment cleanly inside Python (zero CMD quote bugs),
compiles diso & gsplat for the detected GPU architecture, and verifies imports.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REPOS_DIR = Path(__file__).resolve().parent / "repos"
ACTIONMESH_DIR = REPOS_DIR / "ActionMeshV2"
LOG_PATH = ROOT_DIR / "setup_actionmesh4d.log"

_log_fp = None


def log_print(msg: str = "") -> None:
    print(msg, flush=True)
    if _log_fp is not None:
        _log_fp.write(msg + "\n")
        _log_fp.flush()


def _disable_windows_quickedit() -> None:
    """Disable Windows Console QuickEdit Mode so clicking inside the CMD window never freezes the build."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            enable_quick_edit = 0x0040
            enable_extended_flags = 0x0080
            new_mode = (mode.value & ~enable_quick_edit) | enable_extended_flags
            kernel32.SetConsoleMode(handle, new_mode)
    except Exception:
        pass


def _count_obj_files(build_dir: Path | None) -> int:
    if build_dir is None or not build_dir.exists():
        return 0
    try:
        return sum(1 for _ in build_dir.rglob("*.obj"))
    except OSError:
        return 0


def run_stream(
    cmd: list[str] | str,
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    shell: bool = False,
    heartbeat_obj_dir: Path | None = None,
) -> int:
    shown = cmd if isinstance(cmd, str) else " ".join(cmd)
    if _log_fp is not None:
        _log_fp.write(f"\n>>> {shown}\n")
        _log_fp.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else str(ROOT_DIR),
        env=env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    lines_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        try:
            for raw in proc.stdout:  # type: ignore[union-attr]
                lines_q.put(raw)
        finally:
            lines_q.put(None)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    start_ts = time.monotonic()
    last_out_ts = start_ts
    exit_seen_ts: float | None = None
    eof = False

    while not eof:
        try:
            item = lines_q.get(timeout=1.0)
        except queue.Empty:
            now = time.monotonic()
            if proc.poll() is not None:
                if exit_seen_ts is None:
                    exit_seen_ts = now
                elif now - exit_seen_ts >= 3.0:
                    # Avoid hanging forever if an orphaned child process holds the pipe open
                    break
            elif heartbeat_obj_dir is not None and now - last_out_ts >= 25.0:
                elapsed = int(now - start_ts)
                mins, secs = divmod(elapsed, 60)
                obj_count = _count_obj_files(heartbeat_obj_dir)
                msg = f"  ... still compiling ({obj_count} .obj files built, {mins}m {secs:02d}s elapsed)"
                print(msg, flush=True)
                if _log_fp is not None:
                    _log_fp.write(msg + "\n")
                    _log_fp.flush()
                last_out_ts = now
            continue

        if item is None:
            eof = True
            break
        last_out_ts = time.monotonic()
        clean = item.rstrip("\r\n")
        print(clean, flush=True)
        if _log_fp is not None:
            _log_fp.write(clean + "\n")
            _log_fp.flush()

    return proc.wait()


def _find_compatible_msvc(max_minor: int = 49) -> tuple[Path, str | None] | None:
    """Find a VS installation with MSVC 14.3x/14.4x (compatible with CUDA 12.6 cudafe++).

    Returns (vcvarsall_or_vcvars64_path, vcvars_ver_or_None).
    """
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates: list[Path] = [
        Path(pf86) / "Microsoft Visual Studio" / "2022" / "BuildTools",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Community",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Professional",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Enterprise",
        Path(pf86) / "Microsoft Visual Studio" / "18" / "BuildTools",
        Path(pf) / "Microsoft Visual Studio" / "18" / "Community",
        Path(pf) / "Microsoft Visual Studio" / "18" / "Professional",
        Path(pf) / "Microsoft Visual Studio" / "18" / "Enterprise",
    ]
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        try:
            out = subprocess.check_output(
                [
                    str(vswhere),
                    "-all",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                p = Path(line.strip())
                if p.exists() and p not in candidates:
                    candidates.append(p)
        except Exception:
            pass

    for root in candidates:
        msvc_dir = root / "VC" / "Tools" / "MSVC"
        vcvarsall = root / "VC" / "Auxiliary" / "Build" / "vcvarsall.bat"
        if not msvc_dir.exists() or not vcvarsall.exists():
            continue
        compat_vers: list[tuple[tuple[int, ...], str]] = []
        for d in msvc_dir.iterdir():
            if not d.is_dir() or not d.name.startswith("14."):
                continue
            parts = d.name.split(".")
            try:
                minor = int(parts[1])
                nums = tuple(int(x) for x in parts)
            except (ValueError, IndexError):
                continue
            if minor <= max_minor and (d / "bin" / "Hostx64" / "x64" / "cl.exe").exists():
                compat_vers.append((nums, d.name))
        if compat_vers:
            compat_vers.sort(reverse=True)
            return vcvarsall, compat_vers[0][1]
    return None


def find_vcvars64() -> tuple[Path, str | None] | None:
    compat = _find_compatible_msvc(max_minor=49)
    if compat is not None:
        return compat
    return None


def print_recent_compiler_errors(start_marker: str) -> None:
    try:
        lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    idx = 0
    for i, line in enumerate(lines):
        if start_marker in line:
            idx = i
    error_tokens = (
        "cudafe++",
        "ACCESS_VIOLATION",
        "nvcc error",
        "nvcc fatal",
        "fatal error",
        "error C",
        "error D",
        "error:",
        "#error",
        "No such file",
        "FAILED:",
    )
    shown: list[str] = []
    seen: set[str] = set()
    for i in range(idx, len(lines)):
        line = lines[i]
        if any(tok in line for tok in error_tokens):
            clean = line.strip()[:220]
            if clean not in seen:
                seen.add(clean)
                shown.append(clean)
            if len(shown) >= 20:
                break
    if shown:
        log_print("\n--- Key compiler errors ---")
        for h in shown:
            log_print("  " + h)
        log_print("---------------------------")


def _try_install_gsplat_wheel(torch_ver: str, cuda_mm: str, env: dict[str, str]) -> bool:
    """Fast path: try official prebuilt gsplat wheel index matching torch & CUDA."""
    ver_parts = torch_ver.split("+")[0].split(".")
    if len(ver_parts) < 2:
        return False
    pt_tag = f"pt{ver_parts[0]}{ver_parts[1]}"
    cu_tag = f"cu{cuda_mm.replace('.', '')}"
    index_url = f"https://docs.gsplat.studio/whl/{pt_tag}{cu_tag}"
    log_print(f"  - Checking for prebuilt gsplat wheel ({pt_tag}{cu_tag})...")
    rc = run_stream(
        [sys.executable, "-m", "pip", "install", "--only-binary", "gsplat", "gsplat", "--index-url", index_url],
        env=env,
    )
    if rc == 0:
        check = subprocess.call(
            [sys.executable, "-c", "import gsplat"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if check == 0:
            log_print(f"  [OK] Installed prebuilt gsplat wheel from {index_url}!")
            return True
    log_print("  - No matching prebuilt wheel for this PyTorch/CUDA version; building from source.")
    return False


def _patch_gsplat_for_windows_cpp20(gsplat_dir: Path) -> bool:
    """Patch C++17 flags to C++20 across all gsplat build scripts (PyTorch 2.7+ headers require C++20).

    Returns True if any build file was modified.
    """
    patched_files: list[str] = []
    targets: list[Path] = []
    for candidate in (
        gsplat_dir / "setup.py",
        gsplat_dir / "pyproject.toml",
        gsplat_dir / "gsplat" / "cuda" / "build.py",
        gsplat_dir / "gsplat" / "cuda" / "_backend.py",
    ):
        if candidate.exists():
            targets.append(candidate)
    # Catch any additional helper .py files under gsplat/cuda
    cuda_py_dir = gsplat_dir / "gsplat" / "cuda"
    if cuda_py_dir.exists():
        for py in cuda_py_dir.glob("*.py"):
            if py not in targets:
                targets.append(py)

    for path in targets:
        try:
            txt = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        new_txt = re.sub(r"c\+\+17", "c++20", txt, flags=re.IGNORECASE)
        # Strip GCC-only -Wno-attributes if present inside Windows build flags
        if "Wno-attributes" in new_txt and path.name in ("setup.py", "build.py", "_backend.py"):
            new_txt = re.sub(r'["\']-Wno-attributes["\']\s*,?', "", new_txt)
        if new_txt != txt:
            path.write_text(new_txt, encoding="utf-8")
            patched_files.append(str(path.relative_to(gsplat_dir)))

    if patched_files:
        log_print(f"  [OK] Patched C++17 -> C++20 in: {', '.join(patched_files)}")
        return True
    log_print("  [OK] No C++17 flags remaining in gsplat build scripts.")
    return False


_CEIL_DIV_COMPAT_HEADER = """#pragma once
// ActionRig Studio CUDA/MSVC C++20 compatibility helpers:
//  1) cuda::ceil_div polyfill for CUDA < 12.8 / CCCL < 2.8
//  2) Device-safe IEEE-754 isfinite/isnan/isinf avoiding MSVC C++20 host-only templates
#include <cmath>
#include <cuda_runtime.h>
#include <type_traits>

#if !defined(ACTIONRIG_CUDA_CEIL_DIV_POLYFILL) && (!defined(CUDART_VERSION) || (CUDART_VERSION < 12080))
#define ACTIONRIG_CUDA_CEIL_DIV_POLYFILL
namespace cuda {
template <typename T, typename U>
[[nodiscard]] __host__ __device__ constexpr std::common_type_t<T, U>
ceil_div(T value, U divisor) noexcept {
    using R = std::common_type_t<T, U>;
    const R a = static_cast<R>(value);
    const R b = static_cast<R>(divisor);
    if (a == static_cast<R>(0)) {
        return static_cast<R>(0);
    }
    return (a - static_cast<R>(1)) / b + static_cast<R>(1);
}
} // namespace cuda
#endif

#ifndef ACTIONRIG_CUDA_MATH_PREDICATES
#define ACTIONRIG_CUDA_MATH_PREDICATES
__host__ __device__ inline bool actionrig_isfinite(float x) noexcept {
#ifdef __CUDA_ARCH__
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
#else
    return std::isfinite(x);
#endif
}
__host__ __device__ inline bool actionrig_isfinite(double x) noexcept {
#ifdef __CUDA_ARCH__
    return (static_cast<unsigned long long>(__double_as_longlong(x)) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
#else
    return std::isfinite(x);
#endif
}
__host__ __device__ inline bool actionrig_isnan(float x) noexcept {
#ifdef __CUDA_ARCH__
    const unsigned int b = __float_as_uint(x);
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u;
#else
    return std::isnan(x);
#endif
}
__host__ __device__ inline bool actionrig_isnan(double x) noexcept {
#ifdef __CUDA_ARCH__
    const unsigned long long b = static_cast<unsigned long long>(__double_as_longlong(x));
    return (b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL && (b & 0x000FFFFFFFFFFFFFULL) != 0ULL;
#else
    return std::isnan(x);
#endif
}
__host__ __device__ inline bool actionrig_isinf(float x) noexcept {
#ifdef __CUDA_ARCH__
    const unsigned int b = __float_as_uint(x);
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) == 0u;
#else
    return std::isinf(x);
#endif
}
__host__ __device__ inline bool actionrig_isinf(double x) noexcept {
#ifdef __CUDA_ARCH__
    const unsigned long long b = static_cast<unsigned long long>(__double_as_longlong(x));
    return (b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL && (b & 0x000FFFFFFFFFFFFFULL) == 0ULL;
#else
    return std::isinf(x);
#endif
}
#endif
"""

_MATH_PRED_RE = re.compile(r"(?<![\w.:])(?:(?:cuda::)?std::|::)?(isfinite|isnan|isinf)(\s*\()")


def _patch_gsplat_cuda_ceil_div(gsplat_dir: Path) -> None:
    """Inject CUDA 12.6 / MSVC C++20 compat helpers (cuda::ceil_div + device isfinite/isnan/isinf)."""
    inc_dir = gsplat_dir / "gsplat" / "cuda" / "include"
    csrc_dir = gsplat_dir / "gsplat" / "cuda" / "csrc"
    if not inc_dir.exists() or not csrc_dir.exists():
        return

    compat_header = inc_dir / "actionrig_cuda_compat.h"
    if not compat_header.exists() or compat_header.read_text(encoding="utf-8", errors="replace") != _CEIL_DIV_COMPAT_HEADER:
        compat_header.write_text(_CEIL_DIV_COMPAT_HEADER, encoding="utf-8")

    include_line = '#include "actionrig_cuda_compat.h"\n'
    patched_ceil: list[str] = []
    patched_math: list[str] = []
    for ext in ("*.cu", "*.cuh", "*.h", "*.cpp"):
        for root in (csrc_dir, inc_dir):
            for path in root.rglob(ext):
                if path == compat_header or "third_party" in path.parts:
                    continue
                try:
                    txt = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue

                lines = txt.splitlines(keepends=True)
                changed_math = False
                is_cuda_file = path.suffix in (".cu", ".cuh")
                if is_cuda_file:
                    new_lines: list[str] = []
                    for line in lines:
                        stripped = line.lstrip()
                        if stripped.startswith("//") or stripped.startswith("#"):
                            new_lines.append(line)
                            continue
                        replaced = _MATH_PRED_RE.sub(lambda m: f"actionrig_{m.group(1)}{m.group(2)}", line)
                        if replaced != line:
                            changed_math = True
                        new_lines.append(replaced)
                    lines = new_lines

                needs_include = ("ceil_div" in txt or changed_math) and "actionrig_cuda_compat.h" not in txt
                if needs_include:
                    insert_idx = 0
                    for idx, line in enumerate(lines):
                        stripped = line.lstrip()
                        if stripped.startswith("#include"):
                            if "<cuda/cmath>" in stripped:
                                insert_idx = idx + 1
                                break
                            insert_idx = idx
                            break
                        if stripped.startswith("#pragma once"):
                            insert_idx = idx + 1
                    lines.insert(insert_idx, include_line)

                new_txt = "".join(lines)
                if new_txt != txt:
                    path.write_text(new_txt, encoding="utf-8")
                    rel = str(path.relative_to(gsplat_dir))
                    if "ceil_div" in txt and needs_include:
                        patched_ceil.append(rel)
                    if changed_math:
                        patched_math.append(rel)

    if patched_ceil:
        log_print(f"  [OK] Added CUDA 12.6 cuda::ceil_div polyfill to: {', '.join(patched_ceil)}")
    if patched_math:
        log_print(f"  [OK] Patched device-safe isfinite/isnan/isinf in: {', '.join(patched_math)}")
    if not patched_ceil and not patched_math:
        log_print("  [OK] CUDA 12.6 / MSVC C++20 compat patches already applied.")


_MSVC_BUILTINS_HEADER = """#pragma once
// ActionRig Studio: GCC bit-builtin helpers for Windows MSVC host compilation.
#ifdef _MSC_VER
#include <intrin.h>
#endif

#ifndef ACTIONRIG_MSVC_BIT_BUILTINS
#define ACTIONRIG_MSVC_BIT_BUILTINS
__host__ __device__ inline int actionrig_clzll(unsigned long long x) noexcept {
#ifdef __CUDA_ARCH__
    return __clzll(static_cast<long long>(x));
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    return _BitScanReverse64(&idx, x) ? static_cast<int>(63 - idx) : 64;
#else
    return x ? __builtin_clzll(x) : 64;
#endif
}
__host__ __device__ inline int actionrig_clz(unsigned int x) noexcept {
#ifdef __CUDA_ARCH__
    return __clz(static_cast<int>(x));
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    return _BitScanReverse(&idx, x) ? static_cast<int>(31 - idx) : 32;
#else
    return x ? __builtin_clz(x) : 32;
#endif
}
__host__ __device__ inline int actionrig_ctzll(unsigned long long x) noexcept {
#ifdef __CUDA_ARCH__
    return x ? (__ffsll(static_cast<long long>(x)) - 1) : 64;
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    return _BitScanForward64(&idx, x) ? static_cast<int>(idx) : 64;
#else
    return x ? __builtin_ctzll(x) : 64;
#endif
}
__host__ __device__ inline int actionrig_ctz(unsigned int x) noexcept {
#ifdef __CUDA_ARCH__
    return x ? (__ffs(static_cast<int>(x)) - 1) : 32;
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    return _BitScanForward(&idx, x) ? static_cast<int>(idx) : 32;
#else
    return x ? __builtin_ctz(x) : 32;
#endif
}
__host__ __device__ inline int actionrig_popcountll(unsigned long long x) noexcept {
#ifdef __CUDA_ARCH__
    return __popcll(x);
#elif defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}
__host__ __device__ inline int actionrig_popcount(unsigned int x) noexcept {
#ifdef __CUDA_ARCH__
    return __popc(x);
#elif defined(_MSC_VER)
    return static_cast<int>(__popcnt(x));
#else
    return __builtin_popcount(x);
#endif
}
#endif
"""

_BUILTIN_RE = re.compile(r"\b__builtin_(clzll|clz|ctzll|ctz|popcountll|popcount)(\s*\()")


def _patch_gsplat_msvc_builtins(gsplat_dir: Path) -> None:
    """Replace GCC __builtin_* bit intrinsics with MSVC/CUDA-safe helpers in a separate header."""
    inc_dir = gsplat_dir / "gsplat" / "cuda" / "include"
    csrc_dir = gsplat_dir / "gsplat" / "cuda" / "csrc"
    if not inc_dir.exists() or not csrc_dir.exists():
        return

    builtins_header = inc_dir / "actionrig_msvc_builtins.h"
    if not builtins_header.exists() or builtins_header.read_text(encoding="utf-8", errors="replace") != _MSVC_BUILTINS_HEADER:
        builtins_header.write_text(_MSVC_BUILTINS_HEADER, encoding="utf-8")

    include_line = '#include "actionrig_msvc_builtins.h"\n'
    patched: list[str] = []
    for ext in ("*.cu", "*.cuh", "*.h", "*.cpp"):
        for root in (csrc_dir, inc_dir):
            for path in root.rglob(ext):
                if path.name.startswith("actionrig_") or "third_party" in path.parts:
                    continue
                try:
                    txt = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if "__builtin_" not in txt:
                    continue

                lines = txt.splitlines(keepends=True)
                changed = False
                new_lines: list[str] = []
                for line in lines:
                    stripped = line.lstrip()
                    if stripped.startswith("//") or stripped.startswith("#"):
                        new_lines.append(line)
                        continue
                    replaced = _BUILTIN_RE.sub(lambda m: f"actionrig_{m.group(1)}{m.group(2)}", line)
                    if replaced != line:
                        changed = True
                    new_lines.append(replaced)

                if changed and "actionrig_msvc_builtins.h" not in txt:
                    insert_idx = 0
                    for idx, line in enumerate(new_lines):
                        stripped = line.lstrip()
                        if stripped.startswith("#include"):
                            insert_idx = idx
                            break
                        if stripped.startswith("#pragma once"):
                            insert_idx = idx + 1
                    new_lines.insert(insert_idx, include_line)

                new_txt = "".join(new_lines)
                if new_txt != txt:
                    path.write_text(new_txt, encoding="utf-8")
                    patched.append(str(path.relative_to(gsplat_dir)))

    if patched:
        log_print(f"  [OK] Patched MSVC-safe bit builtins in: {', '.join(patched)}")
    else:
        log_print("  [OK] MSVC bit-builtin patches already applied.")



def find_cuda_bin(preferred_mm: str) -> Path | None:
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    cuda_root = Path(pf) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if preferred_mm:
        exact = cuda_root / f"v{preferred_mm}" / "bin"
        if (exact / "nvcc.exe").exists():
            return exact

    if cuda_root.exists():
        dirs = sorted(
            (d for d in cuda_root.iterdir() if d.is_dir() and d.name.startswith("v")),
            key=lambda d: d.name,
            reverse=True,
        )
        for d in dirs:
            cand = d / "bin"
            if (cand / "nvcc.exe").exists():
                return cand

    nvcc_on_path = shutil.which("nvcc")
    if nvcc_on_path:
        return Path(nvcc_on_path).parent
    return None


def load_vcvars_env(vcvars: Path, vcvars_ver: str | None = None) -> dict[str, str]:
    bat = ROOT_DIR / ".run_vcvars_tmp.bat"
    tmp_env = ROOT_DIR / ".vcvars_env_tmp.txt"
    tmp_err = ROOT_DIR / ".vcvars_err_tmp.txt"
    call_line = (
        f'call "{vcvars}" x64 -vcvars_ver={vcvars_ver} > "{tmp_err}" 2>&1'
        if vcvars_ver
        else f'call "{vcvars}" > "{tmp_err}" 2>&1'
    )
    try:
        bat.write_text(
            f'@echo off\r\n{call_line}\r\nset > "{tmp_env}"\r\n',
            encoding="utf-8",
        )
        subprocess.call(["cmd.exe", "/c", str(bat)])
        err_text = tmp_err.read_text(encoding="utf-8", errors="replace").strip() if tmp_err.exists() else ""
        if err_text and _log_fp is not None:
            _log_fp.write("\n--- vcvars64 output ---\n" + err_text + "\n")
            _log_fp.flush()
        out = tmp_env.read_text(encoding="utf-8", errors="replace") if tmp_env.exists() else ""
    finally:
        for p in (bat, tmp_env, tmp_err):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    # Merge case-insensitively on Windows so cmd's "Path" overrides Python's "PATH"
    upper_map: dict[str, str] = {}
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        uk = k.upper()
        upper_map[uk] = k
        env[k] = v
    for line in out.splitlines():
        if "=" in line and not line.startswith("="):
            k, v = line.split("=", 1)
            if not k:
                continue
            uk = k.upper()
            if uk in upper_map and upper_map[uk] != k:
                env.pop(upper_map[uk], None)
            upper_map[uk] = k
            env[k] = v

    # Normalize a single uppercase PATH key for subprocess & shutil.which
    path_key = upper_map.get("PATH")
    if path_key and path_key != "PATH":
        env["PATH"] = env.pop(path_key)
    return env


def main() -> int:
    global _log_fp
    _disable_windows_quickedit()
    _log_fp = LOG_PATH.open("w", encoding="utf-8", errors="replace")

    log_print("=" * 64)
    log_print("  ActionRig Studio - ActionMesh v2 4D One-Click Setup")
    log_print("=" * 64)
    log_print()
    log_print("This installs Visual Studio C++ Build Tools and the NVIDIA CUDA")
    log_print("Toolkit (if missing), then compiles diso and gsplat for 4D mesh")
    log_print("generation on your GPU.")
    log_print("Note: Expect a large download and 10-20 minutes total.")
    log_print("      Windows may ask for Administrator permission once or twice.")
    log_print()

    # [1/6] Detect PyTorch CUDA & GPU capability
    log_print("[1/6] Detecting PyTorch CUDA version and GPU compute capability...")
    try:
        import torch  # type: ignore
    except Exception as exc:
        log_print(f"[ERROR] PyTorch could not be imported: {exc}")
        log_print("Run Switch_To_Python312.bat first.")
        return 1

    torch_cuda = torch.version.cuda or ""
    if not torch.cuda.is_available() or not torch_cuda:
        log_print(f"[ERROR] PyTorch CUDA is not active (torch.version.cuda={torch_cuda!r}, cuda_available={torch.cuda.is_available()}).")
        log_print("Run Switch_To_Python312.bat first.")
        return 1

    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    gpu_arch = f"{cc_major}.{cc_minor}"
    cuda_mm = ".".join(torch_cuda.split(".")[:2])
    log_print(f"  Python       : {sys.version.split()[0]}")
    log_print(f"  GPU          : {gpu_name}")
    log_print(f"  PyTorch CUDA : {torch_cuda}")
    log_print(f"  GPU Arch     : {gpu_arch}")

    # [2/6] Check / Install Visual Studio 2022 C++ Build Tools (MSVC 14.3x/14.4x for CUDA 12.6)
    log_print()
    log_print("[2/6] Checking CUDA 12.6-compatible MSVC toolset (14.3x / 14.4x)...")
    found_vc = find_vcvars64()
    if found_vc is None:
        if shutil.which("winget") is None:
            log_print("[ERROR] winget not found. Install Visual Studio 2022 Build Tools (MSVC 14.4x, Desktop development with C++) manually.")
            return 1
        log_print("  Only VS 18 (MSVC 14.5x) or no MSVC found - CUDA 12.6's cudafe++ crashes on MSVC 14.5x.")
        log_print("  Installing Visual Studio 2022 Build Tools (MSVC 14.4x) side-by-side via winget...")
        log_print("  (This leaves VS 18 untouched. A Visual Studio progress window may appear; please wait.)")
        rc = run_stream(
            [
                "winget",
                "install",
                "-e",
                "--id",
                "Microsoft.VisualStudio.2022.BuildTools",
                "--accept-package-agreements",
                "--accept-source-agreements",
                "--override",
                "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended",
            ]
        )
        log_print(f"  winget VS 2022 Build Tools exit code: {rc}")
        found_vc = find_vcvars64()
        if found_vc is None:
            log_print("[ERROR] CUDA 12.6-compatible MSVC (14.3x/14.4x) was not detected after install.")
            log_print("In Visual Studio Installer, ensure 'Visual Studio Build Tools 2022' has 'Desktop development with C++' checked.")
            return 1
    vcvars, vcvars_ver = found_vc
    log_print(f"  [OK] Found compatible MSVC {vcvars_ver or 'default'}: {vcvars}")

    # [3/6] Check / Install NVIDIA CUDA Toolkit
    log_print()
    log_print("[3/6] Checking NVIDIA CUDA Toolkit (nvcc.exe)...")
    cuda_bin = find_cuda_bin(cuda_mm)
    if cuda_bin is None:
        if shutil.which("winget") is None:
            log_print(f"[ERROR] winget not found. Install NVIDIA CUDA Toolkit {cuda_mm} manually.")
            return 1
        log_print(f"  Not found - installing NVIDIA CUDA Toolkit {cuda_mm} via winget...")
        log_print("  (Large download; please leave this window open.)")
        rc = run_stream(
            [
                "winget",
                "install",
                "-e",
                "--id",
                "Nvidia.CUDA",
                "-v",
                cuda_mm,
                "--accept-package-agreements",
                "--accept-source-agreements",
            ]
        )
        if rc != 0:
            log_print(f"  Exact version {cuda_mm} not matched in winget - trying latest Nvidia.CUDA...")
            run_stream(
                [
                    "winget",
                    "install",
                    "-e",
                    "--id",
                    "Nvidia.CUDA",
                    "--accept-package-agreements",
                    "--accept-source-agreements",
                ]
            )
        cuda_bin = find_cuda_bin(cuda_mm)
        if cuda_bin is None:
            log_print(f"[ERROR] NVIDIA CUDA Toolkit {cuda_mm} was not found after install.")
            log_print("Close this window and run Setup_ActionMesh4D.bat once more (or install CUDA Toolkit from developer.nvidia.com/cuda-downloads).")
            return 1
    log_print(f"  [OK] Found CUDA bin: {cuda_bin}")

    # [4/6] Load MSVC + CUDA environment
    log_print()
    log_print("[4/6] Loading MSVC + CUDA build environment...")
    env = load_vcvars_env(vcvars, vcvars_ver)
    cuda_home = str(cuda_bin.parent)
    env["CUDA_HOME"] = cuda_home
    env["CUDA_PATH"] = cuda_home
    env["PATH"] = f"{cuda_bin};{env.get('PATH', '')}"
    env["TORCH_CUDA_ARCH_LIST"] = gpu_arch
    env["DISTUTILS_USE_SDK"] = "1"
    env["MSSDK"] = "1"
    env["USE_NINJA"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    cl_path = shutil.which("cl", path=env.get("PATH"))
    if cl_path is None:
        log_print("[ERROR] vcvarsall.bat loaded but cl.exe is not on PATH.")
        log_print("Make sure the 'C++ x64/x86 build tools' component is checked inside Visual Studio Installer, or check setup_actionmesh4d.log.")
        return 1
    log_print(f"  [OK] cl.exe: {cl_path}")
    if shutil.which("nvcc", path=env.get("PATH")) is None:
        log_print("[ERROR] CUDA bin found but nvcc.exe is not runnable.")
        return 1
    run_stream(["nvcc", "--version"], env=env)
    log_print("  [OK] cl.exe and nvcc.exe are ready!")

    # [5/6] Ensure ActionMeshV2 repo & build helpers
    log_print()
    log_print("[5/6] Preparing ActionMeshV2 repo and build helpers (ninja, wheel, setuptools)...")
    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    if not ACTIONMESH_DIR.exists():
        if shutil.which("git") is None:
            log_print("[ERROR] Git not found. Install Git for Windows and retry.")
            return 1
        rc = run_stream(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/ActionMeshV2.git", str(ACTIONMESH_DIR)], env=env)
        if rc != 0:
            log_print("[ERROR] Could not clone ActionMeshV2 repo.")
            return 1

    if (ACTIONMESH_DIR / ".git").exists():
        run_stream(["git", "submodule", "update", "--init", "--recursive"], env=env, cwd=ACTIONMESH_DIR)

    run_stream([sys.executable, "-m", "pip", "install", "--upgrade", "ninja", "wheel", "setuptools", "packaging"], env=env)
    req_file = ACTIONMESH_DIR / "requirements.txt"
    if req_file.exists():
        run_stream([sys.executable, "-m", "pip", "install", "-r", str(req_file)], env=env)
        run_stream([sys.executable, "-m", "pip", "install", "--no-deps", "-e", str(ACTIONMESH_DIR)], env=env)

    # [6/6] Compile diso and gsplat
    log_print()
    log_print(f"[6/6] Compiling CUDA extensions: diso and gsplat (arch {gpu_arch})...")
    diso_check = subprocess.call([sys.executable, "-c", "import diso"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if diso_check == 0:
        log_print("  [OK] diso is already installed - skipping rebuild.")
    else:
        log_print("  - Building diso (usually 1-3 minutes)...")
        rc = run_stream([sys.executable, "-m", "pip", "install", "diso", "--no-build-isolation"], env=env)
        if rc != 0:
            print_recent_compiler_errors("Building diso")
            log_print("[ERROR] Building diso failed. Full details are in setup_actionmesh4d.log.")
            return 1
        log_print("  [OK] diso compiled and installed!")

    log_print()
    gsplat_ok = subprocess.call(
        [sys.executable, "-c", "import gsplat; import pathlib; p = pathlib.Path(gsplat.__file__).parent; assert any(p.rglob('*.pyd')), 'no compiled pyd'"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if gsplat_ok == 0:
        log_print("  [OK] gsplat (with compiled CUDA extension) is already installed - skipping rebuild.")
    else:
        run_stream([sys.executable, "-m", "pip", "install", "--quiet", "jaxtyping", "rich", "numpy", "ninja", "nvtx"], env=env)

        gsplat_dir = REPOS_DIR / "gsplat"
        installed_gsplat = False
        if not gsplat_dir.exists():
            installed_gsplat = _try_install_gsplat_wheel(torch.__version__, cuda_mm, env)
        if not installed_gsplat:
            log_print("  - Building gsplat with C++20 + CUDA 12.6 patches (live progress)...")
            if not gsplat_dir.exists():
                rc = run_stream(["git", "clone", "--recursive", "--depth", "1", "https://github.com/nerfstudio-project/gsplat.git", str(gsplat_dir)], env=env)
                if rc != 0:
                    log_print("[ERROR] Could not clone gsplat repository.")
                    return 1
            if (gsplat_dir / ".git").exists():
                run_stream(["git", "submodule", "update", "--init", "--recursive"], env=env, cwd=gsplat_dir)

            # Verify glm submodule header exists
            glm_hpp = gsplat_dir / "gsplat" / "cuda" / "csrc" / "third_party" / "glm" / "glm" / "glm.hpp"
            if not glm_hpp.exists():
                log_print("  [WARN] glm submodule missing - retrying submodule update...")
                run_stream(["git", "submodule", "sync", "--recursive"], env=env, cwd=gsplat_dir)
                run_stream(["git", "submodule", "update", "--init", "--recursive", "--force"], env=env, cwd=gsplat_dir)

            cpp20_changed = _patch_gsplat_for_windows_cpp20(gsplat_dir)
            _patch_gsplat_cuda_ceil_div(gsplat_dir)
            _patch_gsplat_msvc_builtins(gsplat_dir)

            # Clear stale build artifacts only if C++ standard flags changed
            if cpp20_changed:
                for stale in (gsplat_dir / "build", gsplat_dir / "gsplat.egg-info"):
                    if stale.exists():
                        shutil.rmtree(stale, ignore_errors=True)

            build_dir = gsplat_dir / "build"
            existing_objs = _count_obj_files(build_dir)
            if existing_objs > 0:
                log_print(f"  [OK] Resuming build ({existing_objs} .obj files already compiled).")

            env["MAX_JOBS"] = "1"
            env["BUILD_NO_CUDA"] = "0"
            env["NVCC_FLAGS"] = "--std=c++20"
            env["FORCE_CUDA"] = "1"

            # Run setup.py build_ext directly with heartbeat so progress always stays visible
            rc = run_stream(
                [sys.executable, "setup.py", "build_ext", "--inplace"],
                env=env,
                cwd=gsplat_dir,
                heartbeat_obj_dir=build_dir,
            )
            if rc != 0:
                print_recent_compiler_errors("Building gsplat")
                log_print("[ERROR] Building gsplat failed. Full details are in setup_actionmesh4d.log.")
                return 1

            # Register editable package without recompiling the already-built .pyd
            reg_env = dict(env, BUILD_NO_CUDA="1")
            rc = run_stream([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(gsplat_dir)], env=reg_env)
            if rc != 0:
                log_print("[ERROR] Registering compiled gsplat package failed. Full details are in setup_actionmesh4d.log.")
                return 1
            log_print("  [OK] gsplat compiled and installed!")

    log_print()
    log_print("Verifying ActionMesh 4D imports...")
    rc = run_stream(
        [
            sys.executable,
            "-c",
            "import diso, gsplat, pathlib; p = pathlib.Path(gsplat.__file__).parent; pyds = list(p.rglob('*.pyd')); assert pyds, 'gsplat compiled .pyd missing'; print('[OK] diso and gsplat ready! CUDA extension:', pyds[0].name)",
        ],
        env=env,
    )
    if rc != 0:
        log_print("[ERROR] diso or gsplat failed to verify.")
        return 1

    log_print()
    log_print("=" * 64)
    log_print("  SUCCESS! ActionMesh v2 4D is READY on your RTX GPU!")
    log_print("  Restart ActionRig Studio (Shut Down Studio + taskbar icon),")
    log_print("  then open the 4D Mesh tab to generate animated 3D meshes.")
    log_print("  Full log saved to setup_actionmesh4d.log")
    log_print("=" * 64)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        log_print()
        log_print("[ERROR] Unexpected error during ActionMesh 4D setup:")
        log_print(traceback.format_exc())
        code = 1
    finally:
        if _log_fp is not None:
            _log_fp.close()
    sys.exit(code)
