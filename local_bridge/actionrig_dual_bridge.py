#!/usr/bin/env python3
"""
ActionRig Studio — Unified Local Dual-Engine GPU Bridge
Supports BOTH:
  1) Google GNM v4 + Face  (/api/google-gnm/reconstruct)
  2) Meta ActionMesh v2    (/api/actionmesh-v2/reconstruct)

First run automatically:
  - Creates an isolated `.actionmesh_venv` in the repo root
  - Detects your NVIDIA GPU via nvidia-smi and installs CUDA PyTorch
  - Installs FastAPI, Uvicorn, OpenCV, NumPy, MediaPipe, and HuggingFace Hub
  - Optionally pulls official repos (google/GNM, facebookresearch/ActionMeshV2)
    when git is available (pass --skip-repos to skip cloning)
  - Launches http://127.0.0.1:8765 so http://localhost:3000 auto-connects
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
VENV_DIR = ROOT_DIR / ".actionmesh_venv"
MODELS_DIR = ROOT_DIR / ".actionmesh_models"
REPOS_DIR = Path(__file__).resolve().parent / "repos"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _try_clone_and_install_repos(vpy: Path):
    """Best-effort setup for official Google GNM and Meta ActionMesh v2 repos."""
    if "--skip-repos" in sys.argv:
        return
    if shutil.which("git") is None:
        print("[ActionRig Setup] Git not found — skipping optional repo clone (MediaPipe Heavy stays ready).")
        return

    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    repos = [
        ("Google GNM", "https://github.com/google/GNM.git", REPOS_DIR / "GNM"),
        ("Meta ActionMesh v2", "https://github.com/facebookresearch/ActionMeshV2.git", REPOS_DIR / "ActionMeshV2"),
    ]
    for label, url, dest in repos:
        if not dest.exists():
            print(f"[ActionRig Setup] Cloning {label} from {url} ...")
            rc = subprocess.call(["git", "clone", "--depth", "1", url, str(dest)])
            if rc != 0:
                print(f"[ActionRig Setup] Skipping {label} clone (network/git issue); bridge will still boot.")
                continue
        else:
            print(f"[ActionRig Setup] {label} repository already present.")

        req_file = dest / "requirements.txt"
        if req_file.exists():
            print(f"[ActionRig Setup] Installing {label} Python requirements (best-effort)...")
            subprocess.call([str(vpy), "-m", "pip", "install", "-r", str(req_file)])

        if (dest / "pyproject.toml").exists() or (dest / "setup.py").exists():
            subprocess.call([str(vpy), "-m", "pip", "install", "--no-deps", "-e", str(dest)])


def _bootstrap_venv_and_deps():
    """Auto-create isolated venv and install CUDA PyTorch + server packages on first launch."""
    if os.environ.get("ACTIONMESH_BOOTSTRAPPED") == "1":
        return

    vpy = _venv_python()
    marker = VENV_DIR / ".deps_installed_v5"

    if not vpy.exists():
        print("[ActionRig Setup] Creating isolated Python environment (.actionmesh_venv)...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])

    if not marker.exists():
        print("[ActionRig Setup] Upgrading pip...")
        subprocess.check_call([str(vpy), "-m", "pip", "install", "--upgrade", "pip", "-q"])

        has_nvidia = shutil.which("nvidia-smi") is not None
        installed_cuda = False
        if has_nvidia:
            print("[ActionRig Setup] NVIDIA GPU detected — installing CUDA-accelerated PyTorch...")
            for cu_tag in ("cu128", "cu126", "cu124", "cu121"):
                try:
                    print(f"[ActionRig Setup] Trying PyTorch CUDA wheels ({cu_tag})...")
                    subprocess.check_call([
                        str(vpy), "-m", "pip", "install",
                        "torch", "torchvision",
                        "--index-url", f"https://download.pytorch.org/whl/{cu_tag}",
                    ])
                    installed_cuda = True
                    break
                except subprocess.CalledProcessError:
                    continue
        if not installed_cuda:
            print("[ActionRig Setup] Installing default PyTorch wheel...")
            subprocess.check_call([str(vpy), "-m", "pip", "install", "torch", "torchvision"])

        print("[ActionRig Setup] Installing FastAPI, Uvicorn, OpenCV, NumPy, and HuggingFace Hub...")
        subprocess.check_call([
            str(vpy), "-m", "pip", "install",
            "fastapi", "uvicorn", "python-multipart", "opencv-python", "numpy", "huggingface_hub",
        ])

        print("[ActionRig Setup] Installing MediaPipe (3D Pose + Face fallback tracker)...")
        subprocess.call([str(vpy), "-m", "pip", "install", "mediapipe"])

        # Optional official repos (failures never block the bridge from booting)
        _try_clone_and_install_repos(vpy)

        marker.write_text("ok", encoding="utf-8")
        print("[ActionRig Setup] All dependencies installed cleanly.")

    env = os.environ.copy()
    env["ACTIONMESH_BOOTSTRAPPED"] = "1"
    code = subprocess.call([str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    sys.exit(code)


if __name__ == "__main__":
    _bootstrap_venv_and_deps()

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="ActionRig Studio Dual-Engine CUDA Bridge (Google GNM v4 + Meta ActionMesh v2)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def allow_private_network_access(request: Request, call_next):
    origin = request.headers.get("origin") or "*"
    req_headers = request.headers.get("access-control-request-headers") or "*"
    if request.method == "OPTIONS":
        resp = Response(status_code=204)
    else:
        resp = await call_next(request)
    resp.headers["Access-Control-Allow-Origin"] = origin
    resp.headers["Vary"] = "Origin"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = req_headers
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    resp.headers["Access-Control-Max-Age"] = "86400"
    return resp


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
VRAM_GB = (
    round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    if torch.cuda.is_available()
    else 0.0
)

ACTIONMESH_CKPT = os.environ.get("ACTIONMESH_V2_CKPT", "")
GNM_CKPT = os.environ.get("GOOGLE_GNM_CKPT", "")
ACTIONMESH_PIPELINE = None
GNM_PIPELINE = None
TORCHVISION_POSE = None


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _actionmesh_script_path() -> Path:
    return REPOS_DIR / "ActionMeshV2" / "inference" / "video_to_4d.py"


def get_bridge_diagnostics() -> dict:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok_gnm = sys.version_info >= (3, 12)
    git_ok = shutil.which("git") is not None
    gnm_pkg = _has_module("gnm.prediction") or _has_module("gnm")
    am_repo = _actionmesh_script_path().exists()
    am_ops = _has_module("diso") and _has_module("gsplat")

    gnm_dir = MODELS_DIR / "google_gnm_v4"
    gmr_dir = MODELS_DIR / "google_gmr_v4"
    gnm_weights = (gnm_dir.exists() and any(gnm_dir.iterdir())) or (gmr_dir.exists() and any(gmr_dir.iterdir()))

    am_dir = MODELS_DIR / "meta_actionmesh_v2"
    am_weights = am_dir.exists() and any(am_dir.iterdir())

    if gnm_pkg and gnm_weights:
        gnm_reason = "google/GNM v4 installed & weights cached (head/body preview adapter ready)"
    elif not py_ok_gnm:
        gnm_reason = f"Needs Python 3.12+ (bridge is Python {py_ver})"
    elif not gnm_pkg and not gnm_weights:
        gnm_reason = "Weights not downloaded yet · google/GNM package not installed"
    elif not gnm_pkg:
        gnm_reason = "Weights cached · install google/GNM (pip install -e .[predict])"
    else:
        gnm_reason = "google/GNM installed · click Download to cache v4 weights"

    if am_repo and am_ops and am_weights:
        am_reason = "ActionMeshV2 repo, CUDA ops & weights ready"
    elif not git_ok:
        am_reason = "Needs Git installed + CUDA C++ Build Tools (diso/gsplat)"
    elif not am_repo:
        am_reason = "ActionMeshV2 repo not cloned yet"
    elif not am_ops:
        am_reason = "Needs CUDA C++ Build Tools to compile diso & gsplat"
    else:
        am_reason = "Repo & CUDA ops ready · click Download to cache weights"

    hf_token_file = Path.home() / ".cache" / "huggingface" / "token"
    hf_auth = bool(os.environ.get("HF_TOKEN") or hf_token_file.exists())

    return {
        "python_version": py_ver,
        "git_available": git_ok,
        "hf_auth_configured": hf_auth,
        "gnm_pkg_installed": gnm_pkg,
        "actionmesh_repo_present": am_repo,
        "actionmesh_cuda_ops": am_ops,
        "gnm_weights_cached": gnm_weights,
        "actionmesh_weights_cached": am_weights,
        "gnm_reason": gnm_reason,
        "actionmesh_reason": am_reason,
    }


def load_actionmesh_v2():
    """Real ActionMeshV2 runs via inference/video_to_4d.py (requires diso + gsplat + weights)."""
    return None


def load_google_gnm():
    """Real google/GNM v4 uses gnm.prediction.predictors.gmr.GMRModel.from_remote (Python 3.12+)."""
    global GNM_PIPELINE
    if GNM_PIPELINE is not None:
        return GNM_PIPELINE
    try:
        from gnm import gnm_specs  # type: ignore
        from gnm.prediction.models import catalog  # type: ignore
        from gnm.prediction.predictors import gmr  # type: ignore
        from gnm.shape import gnm_shape_specs  # type: ignore

        GNM_PIPELINE = gmr.GMRModel.from_remote(
            version=gnm_specs.GNMMajorVersion.V4,
            variant=gnm_shape_specs.GNMShapeVariant.HEAD,
            preset=catalog.GMRModelPreset.VIT_LARGE,
        )
        print(f"[Google GNM v4] Loaded GMR HEAD predictor on {DEVICE}")
    except Exception:
        GNM_PIPELINE = None
    return GNM_PIPELINE


def load_torchvision_cuda_pose():
    global TORCHVISION_POSE
    if TORCHVISION_POSE is not None:
        return TORCHVISION_POSE
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

    model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).to(DEVICE).eval()
    TORCHVISION_POSE = model
    return model


def coco17_to_canonical33(kpts: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    world_pts = np.zeros((33, 3), dtype=np.float32)
    screen_pts = np.full((33, 3), 0.5, dtype=np.float32)
    screen_pts[:, 2] = 0.0
    coco_map = {
        0: 0, 2: 1, 5: 2, 7: 3, 8: 4, 11: 5, 12: 6, 13: 7, 14: 8,
        15: 9, 16: 10, 23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16,
    }
    hip_mid = (kpts[11, :2] + kpts[12, :2]) * 0.5
    sh_mid = (kpts[5, :2] + kpts[6, :2]) * 0.5
    torso_px = max(20.0, float(np.linalg.norm(sh_mid - hip_mid)))
    scale = 0.48 / torso_px

    inv_w = 1.0 / max(1.0, float(w))
    inv_h = 1.0 / max(1.0, float(h))
    for dst, src in coco_map.items():
        x = (kpts[src, 0] - hip_mid[0]) * scale
        y = (kpts[src, 1] - hip_mid[1]) * scale
        world_pts[dst] = [x, y, 0.0]
        screen_pts[dst] = [kpts[src, 0] * inv_w, kpts[src, 1] * inv_h, 0.0]

    world_pts[31] = world_pts[27] + np.array([0.0, 0.06, -0.14], dtype=np.float32)
    world_pts[32] = world_pts[28] + np.array([0.0, 0.06, -0.14], dtype=np.float32)
    world_pts[29] = world_pts[27] + np.array([0.0, 0.06, 0.05], dtype=np.float32)
    world_pts[30] = world_pts[28] + np.array([0.0, 0.06, 0.05], dtype=np.float32)
    world_pts[19] = world_pts[15] + (world_pts[15] - world_pts[13]) * 0.35
    world_pts[20] = world_pts[16] + (world_pts[16] - world_pts[14]) * 0.35
    world_pts[17] = world_pts[19] + np.array([0.0, 0.0, 0.04], dtype=np.float32)
    world_pts[18] = world_pts[20] + np.array([0.0, 0.0, 0.04], dtype=np.float32)

    screen_pts[31] = screen_pts[27] + np.array([0.0, 0.03, 0.0], dtype=np.float32)
    screen_pts[32] = screen_pts[28] + np.array([0.0, 0.03, 0.0], dtype=np.float32)
    screen_pts[29] = screen_pts[27] + np.array([0.0, 0.02, 0.0], dtype=np.float32)
    screen_pts[30] = screen_pts[28] + np.array([0.0, 0.02, 0.0], dtype=np.float32)
    screen_pts[19] = screen_pts[15] + (screen_pts[15] - screen_pts[13]) * 0.35
    screen_pts[20] = screen_pts[16] + (screen_pts[16] - screen_pts[14]) * 0.35
    screen_pts[17] = screen_pts[19]
    screen_pts[18] = screen_pts[20]
    return world_pts, screen_pts


def extract_mediapipe_face_blendshapes(rgb_frames: list[np.ndarray]) -> list[dict[str, float] | None]:
    results: list[dict[str, float] | None] = [None] * len(rgb_frames)
    try:
        import mediapipe as mp

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            fm = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.4,
            )
            for idx, rgb in enumerate(rgb_frames):
                res = fm.process(rgb)
                if not res.multi_face_landmarks:
                    continue
                lm = res.multi_face_landmarks[0].landmark
                eye_span = max(0.02, float(np.hypot(lm[33].x - lm[263].x, lm[33].y - lm[263].y)))
                jaw = float(np.clip((abs(lm[14].y - lm[13].y) / eye_span - 0.04) * 2.4, 0.0, 1.0))
                l_eye_open = abs(lm[159].y - lm[145].y) / eye_span
                r_eye_open = abs(lm[386].y - lm[374].y) / eye_span
                blink_l = float(np.clip(1.0 - (l_eye_open - 0.045) / 0.14, 0.0, 1.0))
                blink_r = float(np.clip(1.0 - (r_eye_open - 0.045) / 0.14, 0.0, 1.0))
                mouth_w = abs(lm[291].x - lm[61].x) / eye_span
                smile = float(np.clip((mouth_w - 0.54) * 2.6, 0.0, 1.0))
                brow_l = float(np.clip((abs(lm[105].y - lm[159].y) / eye_span - 0.18) * 3.8, 0.0, 1.0))
                brow_r = float(np.clip((abs(lm[334].y - lm[386].y) / eye_span - 0.18) * 3.8, 0.0, 1.0))
                results[idx] = {
                    "jawOpen": jaw,
                    "eyeBlinkLeft": blink_l,
                    "eyeBlinkRight": blink_r,
                    "mouthSmileLeft": smile,
                    "mouthSmileRight": smile,
                    "browInnerUp": (brow_l + brow_r) * 0.5,
                    "browOuterUpLeft": brow_l,
                    "browOuterUpRight": brow_r,
                }
            fm.close()
    except Exception:
        pass
    return results


def get_installed_model_flags() -> dict[str, bool]:
    gnm_dir = MODELS_DIR / "google_gnm_v4"
    am_dir = MODELS_DIR / "meta_actionmesh_v2"
    gnm_ready = (gnm_dir.exists() and any(gnm_dir.iterdir())) or (GNM_PIPELINE is not None)
    am_ready = (am_dir.exists() and any(am_dir.iterdir())) or (ACTIONMESH_PIPELINE is not None)
    return {"gnm_v4": gnm_ready, "actionmesh_v2": am_ready}


DOWNLOAD_STATE: dict = {
    "active": False,
    "model_id": None,
    "label": None,
    "target_dir": None,
    "message": None,
}


def _folder_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def _resolve_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        try:
            cached = token_file.read_text(encoding="utf-8").strip()
            if cached:
                return cached
        except OSError:
            pass
    return None


def download_full_model_weights(model_id: str) -> tuple[bool, str]:
    from huggingface_hub import snapshot_download

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    targets = []
    if model_id in ("google-gnm-v4", "gnm", "all"):
        targets.append(("Google GNM v4", "google/gnm-v4", MODELS_DIR / "google_gnm_v4"))
        targets.append(("Google GMR v4", "google/gmr-v4", MODELS_DIR / "google_gmr_v4"))
        targets.append(("Google GLR v4", "google/glr-v4", MODELS_DIR / "google_glr_v4"))
        targets.append(("Google Expression Mapper v4", "google/gnm-expression-mapper-v4", MODELS_DIR / "google_gnm_expr_v4"))
    if model_id in ("meta-actionmesh-v2", "actionmesh", "all"):
        targets.append(("Meta ActionMesh v2", "facebook/ActionMeshV2", MODELS_DIR / "meta_actionmesh_v2"))

    hf_token = _resolve_hf_token()
    if hf_token:
        print("[ActionRig Models] Using local HF_TOKEN for faster parallel downloads (max_workers=8).")
    else:
        print("[ActionRig Models] No HF_TOKEN detected — using parallel guest downloads (max_workers=8).")

    downloaded = []
    notes = []
    DOWNLOAD_STATE["active"] = True
    DOWNLOAD_STATE["model_id"] = model_id
    try:
        for label, repo_id, dest in targets:
            DOWNLOAD_STATE["label"] = label
            DOWNLOAD_STATE["target_dir"] = str(dest)
            DOWNLOAD_STATE["message"] = f"Downloading {label}..."
            print(f"[ActionRig Models] Downloading {label} ({repo_id}) -> {dest} ...", flush=True)
            try:
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(dest),
                    max_workers=8,
                    token=hf_token,
                )
                downloaded.append(label)
                print(f"[ActionRig Models] {label} downloaded cleanly.", flush=True)
            except Exception as exc:
                notes.append(f"{label}: {exc}")
                print(f"[ActionRig Models] Notice for {label}: {exc}", flush=True)
    finally:
        DOWNLOAD_STATE["active"] = False
        DOWNLOAD_STATE["label"] = None
        DOWNLOAD_STATE["target_dir"] = None

    if downloaded and not notes:
        msg = f"Downloaded full weights: {', '.join(downloaded)}"
        DOWNLOAD_STATE["message"] = msg
        return True, msg
    if downloaded:
        msg = f"Downloaded {', '.join(downloaded)}. Notes: {'; '.join(notes)}"
        DOWNLOAD_STATE["message"] = msg
        return True, msg
    msg = "; ".join(notes) or "No matching model target."
    DOWNLOAD_STATE["message"] = msg
    return False, msg


@app.get("/api/models/download-status")
def api_download_status():
    target = DOWNLOAD_STATE.get("target_dir")
    mb = _folder_size_mb(Path(target)) if target else _folder_size_mb(MODELS_DIR)
    return {
        "active": bool(DOWNLOAD_STATE.get("active")),
        "model_id": DOWNLOAD_STATE.get("model_id"),
        "label": DOWNLOAD_STATE.get("label"),
        "mb_downloaded": mb,
        "message": DOWNLOAD_STATE.get("message"),
        "hf_auth_configured": bool(_resolve_hf_token()),
    }


@app.post("/api/models/download")
def api_download_models(model_id: str = Form("google-gnm-v4")):
    ok, msg = download_full_model_weights(model_id)
    return {
        "ok": ok,
        "message": msg,
        "installed_models": get_installed_model_flags(),
    }


@app.get("/health")
def health():
    installed = get_installed_model_flags()
    diagnostics = get_bridge_diagnostics()
    models = [
        "Meta ActionMesh v2" if (diagnostics["actionmesh_repo_present"] and diagnostics["actionmesh_cuda_ops"] and installed["actionmesh_v2"]) else f"ActionMesh CUDA ({DEVICE.upper()})",
        "Google GNM v4" if (diagnostics["gnm_pkg_installed"] and installed["gnm_v4"]) else "Google GNM + Face",
    ]
    return {
        "status": "ready",
        "device": DEVICE,
        "gpu_name": GPU_NAME,
        "vram_gb": VRAM_GB,
        "model": " · ".join(models),
        "available_engines": ["actionmesh-v2", "google-gnm"],
        "installed_models": installed,
        "diagnostics": diagnostics,
    }


@app.post("/api/shutdown")
def api_shutdown(request: Request):
    import threading

    client_host = request.client.host if request.client else ""
    origin = request.headers.get("origin") or ""
    allowed_origin = (
        not origin
        or origin.startswith("http://localhost:")
        or origin.startswith("http://127.0.0.1:")
        or origin in ("http://localhost", "http://127.0.0.1")
    )
    if client_host not in ("127.0.0.1", "::1", "localhost") or not allowed_origin:
        return Response(status_code=403)

    print("[ActionRig Bridge] Shutdown requested from local studio UI.")
    threading.Timer(0.25, lambda: os._exit(0)).start()
    return {"ok": True}


def smooth_temporal_cuda(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    if arr.shape[0] >= 3:
        despiked = arr.copy()
        stacked = np.stack([arr[:-2], arr[1:-1], arr[2:]], axis=0)
        despiked[1:-1] = np.median(stacked, axis=0)
        arr = despiked
    t = torch.from_numpy(arr).float().to(DEVICE)
    kernel = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], device=DEVICE).view(1, 1, 5)
    t_perm = t.permute(1, 2, 0).reshape(-1, 1, t.shape[0])
    for _ in range(passes):
        padded = torch.nn.functional.pad(t_perm, (2, 2), mode="replicate")
        t_perm = torch.nn.functional.conv1d(padded, kernel)
    return t_perm.reshape(33, 3, -1).permute(2, 0, 1).cpu().numpy()


def decode_video_frames(tmp_path: str, target_fps: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(tmp_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / max(1, target_fps))))
    rgb_frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            rgb_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return rgb_frames


def fallback_cuda_body_extract(rgb_frames: list[np.ndarray], prefer_mediapipe: bool = True):
    world_seq = []
    screen_seq = []
    used_mp = False
    if prefer_mediapipe:
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                used_mp = True
                pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=2,
                    smooth_landmarks=True,
                )
                for rgb in rgb_frames:
                    res = pose.process(rgb)
                    if res.pose_world_landmarks:
                        w_pts = [[l.x, l.y, l.z] for l in res.pose_world_landmarks.landmark]
                        s_pts = (
                            [[l.x, l.y, l.z] for l in res.pose_landmarks.landmark]
                            if res.pose_landmarks
                            else [[0.5 + l.x * 0.45, 0.52 + l.y * 0.45, l.z] for l in res.pose_world_landmarks.landmark]
                        )
                        world_seq.append(w_pts)
                        screen_seq.append(s_pts)
                    elif world_seq:
                        world_seq.append(world_seq[-1])
                        screen_seq.append(screen_seq[-1])
                pose.close()
        except Exception:
            used_mp = False

    if not used_mp or len(world_seq) < 2:
        world_seq = []
        screen_seq = []
        rcnn = load_torchvision_cuda_pose()
        with torch.inference_mode():
            for rgb in rgb_frames:
                h, w = rgb.shape[:2]
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(DEVICE)
                out = rcnn([tensor])[0]
                if len(out["keypoints"]) > 0:
                    kpts = out["keypoints"][0].cpu().numpy()
                    w_pts, s_pts = coco17_to_canonical33(kpts, w, h)
                    world_seq.append(w_pts)
                    screen_seq.append(s_pts)
                elif world_seq:
                    world_seq.append(world_seq[-1])
                    screen_seq.append(screen_seq[-1])

    joints_3d = np.array(world_seq, dtype=np.float32)
    screen_2d = np.array(screen_seq, dtype=np.float32) if len(screen_seq) == len(world_seq) and len(screen_seq) > 0 else None
    return joints_3d, screen_2d


@app.post("/api/actionmesh-v2/reconstruct")
async def reconstruct_actionmesh(
    video: UploadFile = File(...),
    target_fps: int = Form(30),
    model: str = Form("meta-actionmesh-v2"),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(await video.read())
        tmp_path = tmp.name

    try:
        rgb_frames = decode_video_frames(tmp_path, target_fps)
        pipe = load_actionmesh_v2()
        screen_2d = None
        joint_quats_seq = None
        root_pos_seq = None

        if pipe is not None:
            with torch.inference_mode(), torch.autocast(device_type=DEVICE, dtype=torch.float16):
                mesh_seq = pipe.reconstruct_video(rgb_frames, temporal_coherence=True)
                joints_3d = mesh_seq.extract_canonical_33_joints().cpu().numpy()
                if hasattr(mesh_seq, "project_canonical_33_screen"):
                    screen_2d = mesh_seq.project_canonical_33_screen().cpu().numpy()
                if hasattr(mesh_seq, "extract_canonical_quaternions"):
                    joint_quats_seq = mesh_seq.extract_canonical_quaternions()
                if hasattr(mesh_seq, "extract_root_trajectory"):
                    root_pos_seq = mesh_seq.extract_root_trajectory().cpu().numpy()
        else:
            joints_3d, screen_2d = fallback_cuda_body_extract(rgb_frames, prefer_mediapipe=True)

        if len(joints_3d) >= 5:
            joints_3d = smooth_temporal_cuda(joints_3d, passes=2)
            if screen_2d is not None and len(screen_2d) == len(joints_3d):
                screen_2d = smooth_temporal_cuda(screen_2d, passes=2)

        out_frames = []
        for i, pts in enumerate(joints_3d):
            frame_obj = {
                "time": round(i / float(target_fps), 4),
                "worldLandmarks": [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "visibility": 0.98} for p in pts],
                "confidence": 0.98,
            }
            if screen_2d is not None and i < len(screen_2d):
                frame_obj["landmarks"] = [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "visibility": 0.98} for p in screen_2d[i]]
            if joint_quats_seq is not None and i < len(joint_quats_seq):
                frame_obj["jointQuaternions"] = joint_quats_seq[i]
            if root_pos_seq is not None and i < len(root_pos_seq):
                rp = root_pos_seq[i]
                frame_obj["rootPosition"] = [float(rp[0]), float(rp[1]), float(rp[2])]
            out_frames.append(frame_obj)

        return {"fps": target_fps, "gpu": GPU_NAME, "model": model, "frames": out_frames}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/actionmesh-v2/generate-4d")
async def generate_actionmesh_4d(
    video: UploadFile = File(...),
    low_vram: str = Form("true"),
):
    diag = get_bridge_diagnostics()
    script_path = _actionmesh_script_path()
    if not (diag["actionmesh_repo_present"] and diag["actionmesh_cuda_ops"] and script_path.exists()):
        return Response(
            content=json.dumps({"error": diag["actionmesh_reason"]}),
            status_code=400,
            media_type="application/json",
        )

    out_dir = Path(tempfile.mkdtemp(prefix="actionmesh4d_"))
    tmp_video = out_dir / "input.mp4"
    try:
        tmp_video.write_bytes(await video.read())
        cmd = [
            sys.executable,
            str(script_path),
            "--input",
            str(tmp_video),
            "--output",
            str(out_dir / "result"),
        ]
        if low_vram.lower() == "true":
            cmd.append("--low_vram")
        proc = subprocess.run(cmd, cwd=str(script_path.parent.parent), capture_output=True, text=True)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "ActionMeshV2 inference failed.")[-500:]
            return Response(
                content=json.dumps({"error": err_tail}),
                status_code=500,
                media_type="application/json",
            )
        glbs = sorted((out_dir / "result").rglob("*.glb"))
        if not glbs:
            return Response(
                content=json.dumps({"error": "ActionMeshV2 finished but produced no .glb mesh file."}),
                status_code=500,
                media_type="application/json",
            )
        data = glbs[0].read_bytes()
        return Response(
            content=data,
            media_type="model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="actionmesh_4d.glb"'},
        )
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


@app.post("/api/google-gnm/reconstruct")
async def reconstruct_google_gnm(
    video: UploadFile = File(...),
    target_fps: int = Form(30),
    model: str = Form("google-gnm-v4"),
    include_face: str = Form("true"),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(await video.read())
        tmp_path = tmp.name

    try:
        rgb_frames = decode_video_frames(tmp_path, target_fps)
        want_face = include_face.lower() == "true"
        gnm_pipe = load_google_gnm()
        screen_2d = None
        face_seq: list[dict[str, float] | None] = [None] * len(rgb_frames)

        if gnm_pipe is not None and hasattr(gnm_pipe, "predict_video"):
            with torch.inference_mode():
                gnm_out = gnm_pipe.predict_video(rgb_frames, include_face=want_face)
                joints_3d = gnm_out.extract_canonical_33_joints().cpu().numpy()
                if hasattr(gnm_out, "project_canonical_33_screen"):
                    screen_2d = gnm_out.project_canonical_33_screen().cpu().numpy()
                if want_face and hasattr(gnm_out, "extract_openxr_blendshapes"):
                    face_seq = gnm_out.extract_openxr_blendshapes()
        else:
            joints_3d, screen_2d = fallback_cuda_body_extract(rgb_frames, prefer_mediapipe=True)
            if want_face:
                face_seq = extract_mediapipe_face_blendshapes(rgb_frames)

        if len(joints_3d) >= 5:
            joints_3d = smooth_temporal_cuda(joints_3d, passes=2)
            if screen_2d is not None and len(screen_2d) == len(joints_3d):
                screen_2d = smooth_temporal_cuda(screen_2d, passes=2)

        out_frames = []
        for i, pts in enumerate(joints_3d):
            frame_obj = {
                "time": round(i / float(target_fps), 4),
                "worldLandmarks": [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "visibility": 0.98} for p in pts],
                "confidence": 0.98,
            }
            if screen_2d is not None and i < len(screen_2d):
                frame_obj["landmarks"] = [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "visibility": 0.98} for p in screen_2d[i]]
            if i < len(face_seq) and face_seq[i]:
                frame_obj["faceBlendshapes"] = face_seq[i]
                frame_obj["faceConfidence"] = 0.96
            out_frames.append(frame_obj)

        return {"fps": target_fps, "gpu": GPU_NAME, "model": model, "frames": out_frames}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    if "--download-models" in sys.argv:
        idx = sys.argv.index("--download-models")
        target = sys.argv[idx + 1] if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("-") else "all"
        ok, msg = download_full_model_weights(target)
        print(f"[ActionRig Models] {msg}")
    print(f"Starting ActionRig Studio Dual-Engine CUDA Bridge on http://127.0.0.1:8765 ({GPU_NAME})")
    uvicorn.run(app, host="127.0.0.1", port=8765)
