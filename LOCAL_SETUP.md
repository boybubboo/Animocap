# Animocap — One-Click Local Setup (RTX GPU)

Running ActionRig Studio locally at `http://localhost:3000` removes every Chrome HTTPS block and tunnel so both **Google GNM v4** and **Meta ActionMesh v2** auto-connect cleanly.

## One-Time Setup
1. Make sure you have **Node.js (LTS)**, **Python 3.10+**, and **Git** installed.
2. Clone your repo:
   ```bash
   git clone https://github.com/boybubboo/Animocap.git
   cd Animocap
   ```
3. Double-click **`start_actionrig.bat`** (Windows) or run **`./start_actionrig.sh`** (macOS/Linux).
   - First run automatically runs `npm install`, creates `.actionmesh_venv`, installs CUDA PyTorch + dependencies, attempts to clone `google/GNM` and `facebookresearch/ActionMeshV2`, starts both servers, and opens Chrome to `http://localhost:3000`.
   - ActionRig auto-connects to your RTX bridge silently the moment it boots—no Test button needed.

## Every Time After That
Just double-click **`start_actionrig.bat`** (pin a shortcut to your desktop for one-click launch).

## Downloading Full Model Weights
Once the studio opens and connects locally, open **Engines & Solver → Optional Local Bridge** and click **Download Full GNM v4** or **Download ActionMesh v2** to pull official weights into `.actionmesh_models/`.
*(For compiling ActionMesh v2's optional CUDA extensions `diso` and `gsplat` on Windows, install Microsoft C++ Build Tools once.)*
