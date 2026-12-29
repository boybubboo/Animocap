#!/usr/bin/env python3
"""ActionRig Studio - ActionMesh v2 4D One-Click Windows Setup.

Installs Visual Studio 2022 C++ Build Tools and NVIDIA CUDA Toolkit (if missing),
loads vcvars64 + CUDA environment cleanly inside Python (zero CMD quote bugs),
compiles diso & gsplat for the detected GPU architecture, and verifies imports.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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


def run_stream(cmd: list[str] | str, *, env: dict[str, str] | None = None, cwd: Path | None = None, shell: bool = False) -> int:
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
    for line in proc.stdout:
        clean = line.rstrip("\r\n")
        print(clean, flush=True)
        if _log_fp is not None:
            _log_fp.write(clean + "\n")
            _log_fp.flush()
    return proc.wait()


def find_vcvars64() -> Path | None:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")

    # Prefer VS 2022 (officially supported by CUDA 12.x) over newer VS versions (e.g. 18/2026)
    preferred = [
        Path(pf86) / "Microsoft Visual Studio" / "2022" / "BuildTools" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Community" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Professional" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
        Path(pf) / "Microsoft Visual Studio" / "2022" / "Enterprise" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat",
    ]
    for p in preferred:
        if p.exists():
            return p

    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        try:
            out = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cand = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return cand
        except Exception:
            pass
    return None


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


def load_vcvars_env(vcvars: Path) -> dict[str, str]:
    bat = ROOT_DIR / ".run_vcvars_tmp.bat"
    tmp_env = ROOT_DIR / ".vcvars_env_tmp.txt"
    tmp_err = ROOT_DIR / ".vcvars_err_tmp.txt"
    try:
        bat.write_text(
            f'@echo off\r\ncall "{vcvars}" > "{tmp_err}" 2>&1\r\nset > "{tmp_env}"\r\n',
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

    # [2/6] Check / Install Visual Studio 2022 C++ Build Tools
    log_print()
    log_print("[2/6] Checking Visual Studio C++ Build Tools (cl.exe / vcvars64.bat)...")
    vcvars = find_vcvars64()
    if vcvars is None:
        if shutil.which("winget") is None:
            log_print("[ERROR] winget not found. Install Visual Studio 2022 Build Tools (Desktop development with C++) manually.")
            return 1
        log_print("  Not found - installing Visual Studio 2022 C++ Build Tools via winget...")
        log_print("  (A Visual Studio installer progress window may appear; please wait.)")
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
        log_print(f"  winget VS Build Tools exit code: {rc}")
        vcvars = find_vcvars64()
        if vcvars is None:
            log_print("[ERROR] Visual Studio C++ Build Tools was not detected after install.")
            log_print("Check setup_actionmesh4d.log or install 'Desktop development with C++' manually.")
            return 1
    log_print(f"  [OK] Found MSVC: {vcvars}")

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
    env = load_vcvars_env(vcvars)
    cuda_home = str(cuda_bin.parent)
    env["CUDA_HOME"] = cuda_home
    env["CUDA_PATH"] = cuda_home
    env["PATH"] = f"{cuda_bin};{env.get('PATH', '')}"
    env["TORCH_CUDA_ARCH_LIST"] = gpu_arch
    env["DISTUTILS_USE_SDK"] = "1"
    env["MSSDK"] = "1"
    env["USE_NINJA"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    # CUDA 12.6 officially targets MSVC up to VS 2022; allow newer VS (e.g. \18\) cleanly
    if "\\18\\" in str(vcvars):
        log_print("  [INFO] Using VS 18 with CUDA 12.6 - enabling -allow-unsupported-compiler for nvcc.")
        prev_flags = env.get("NVCC_APPEND_FLAGS", "").strip()
        if "-allow-unsupported-compiler" not in prev_flags:
            env["NVCC_APPEND_FLAGS"] = f"{prev_flags} -allow-unsupported-compiler".strip()

    cl_path = shutil.which("cl", path=env.get("PATH"))
    if cl_path is None:
        log_print("[ERROR] vcvars64.bat loaded but cl.exe is not on PATH.")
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
    log_print("  - Building diso (usually 1-3 minutes)...")
    rc = run_stream([sys.executable, "-m", "pip", "install", "diso", "--no-build-isolation"], env=env)
    if rc != 0:
        log_print("[ERROR] Building diso failed. Full details are in setup_actionmesh4d.log.")
        return 1
    log_print("  [OK] diso compiled and installed!")

    log_print()
    log_print("  - Building gsplat (usually 3-8 minutes)...")
    rc = run_stream([sys.executable, "-m", "pip", "install", "gsplat", "--no-binary", "gsplat", "--no-build-isolation"], env=env)
    if rc != 0:
        log_print("[ERROR] Building gsplat failed. Full details are in setup_actionmesh4d.log.")
        return 1
    log_print("  [OK] gsplat compiled and installed!")

    log_print()
    log_print("Verifying ActionMesh 4D imports...")
    rc = run_stream([sys.executable, "-c", "import diso, gsplat; print('[OK] diso and gsplat imported cleanly!')"], env=env)
    if rc != 0:
        log_print("[ERROR] diso or gsplat failed to import.")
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
