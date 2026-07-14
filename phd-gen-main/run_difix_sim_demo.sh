#!/usr/bin/env bash
# One-click demo: render original HUGSIM sim video, then Difix-enhanced video.
# Intended for a CUDA GPU EC2 / cloud box.
#
# Usage:
#   cd phd-gen-main
#   bash run_difix_sim_demo.sh
#
# Optional env:
#   DATA_ROOT=/path/to/data          # default: ./data_difix_demo
#   MAX_FRAMES=40                    # sim frames (default 40)
#   SCENE_ID=scene-0383              # HF scene zip name
#   SKIP_DOWNLOAD=1                  # skip HF download if data already exists
#   SKIP_SIM=1                       # only run Difix on existing frames
#   FRAMES_DIR=/path/to/xxx_frames   # used with SKIP_SIM=1
#   PYTHON_BIN=python3

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIFIX_ROOT="$(cd "${ROOT}/.." && pwd)"
cd "${ROOT}"

DATA_ROOT="${DATA_ROOT:-${ROOT}/data_difix_demo}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/difix_compare}"
SCENE_ID="${SCENE_ID:-scene-0383}"
MAX_FRAMES="${MAX_FRAMES:-40}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HF_REPO="XDimLab/HUGSIM"
CAR_ID="${CAR_ID:-2024_06_04_15_45_41}"

SCENE_DIR="${DATA_ROOT}/scenes/${SCENE_ID}"
REALCAR_DIR="${DATA_ROOT}/3DRealCar"
OUTPUT_DIR="${OUT_ROOT}/sim_raw"
FINAL_DIR="${OUT_ROOT}/final"

mkdir -p "${DATA_ROOT}" "${OUT_ROOT}" "${FINAL_DIR}" "${REALCAR_DIR}"

echo "============================================================"
echo " Difix x HUGSIM one-click demo"
echo " ROOT=${ROOT}"
echo " DATA_ROOT=${DATA_ROOT}"
echo " OUT_ROOT=${OUT_ROOT}"
echo " SCENE=${SCENE_ID}  MAX_FRAMES=${MAX_FRAMES}"
echo "============================================================"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "[error] missing command: $1"
    exit 1
  }
}

need_cmd "${PYTHON_BIN}"
need_cmd curl
need_cmd unzip

if ! "${PYTHON_BIN}" - <<'PY'
import torch, sys
ok = torch.cuda.is_available()
print(f"torch={torch.__version__} cuda={ok}")
sys.exit(0 if ok else 1)
PY
then
  echo "[error] CUDA GPU + PyTorch CUDA build required."
  echo "        Install a CUDA torch first, then re-run."
  exit 1
fi

# ---------- 1) Python deps for Difix post-process ----------
echo "[1/5] Installing Difix / video python deps ..."
"${PYTHON_BIN}" -m pip install -q --upgrade pip
"${PYTHON_BIN}" -m pip install -q \
  "diffusers==0.25.1" \
  "transformers==4.38.0" \
  "huggingface-hub==0.25.1" \
  "peft==0.9.0" \
  "einops" \
  "accelerate" \
  "safetensors" \
  "Pillow" \
  "tqdm" \
  "numpy" \
  "omegaconf" \
  "moviepy>=2.0.0" \
  "imageio[ffmpeg]"

# Also try installing Difix repo requirements if present
if [[ -f "${DIFIX_ROOT}/requirements.txt" ]]; then
  "${PYTHON_BIN}" -m pip install -q -r "${DIFIX_ROOT}/requirements.txt" || true
fi

# ---------- 2) Download scene + one car from HuggingFace ----------
download_hf() {
  local repo_path="$1"
  local local_path="$2"
  if [[ -e "${local_path}" ]]; then
    echo "[skip] exists: ${local_path}"
    return 0
  fi
  mkdir -p "$(dirname "${local_path}")"
  echo "[download] ${HF_REPO}:${repo_path} -> ${local_path}"
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${HF_REPO}" "${repo_path}" \
      --repo-type dataset --local-dir "${DATA_ROOT}/_hf_cache" --local-dir-use-symlinks False
    # locate downloaded file
    local found
    found="$(find "${DATA_ROOT}/_hf_cache" -path "*/${repo_path}" | head -n 1 || true)"
    if [[ -z "${found}" ]]; then
      echo "[warn] huggingface-cli layout unexpected, falling back to curl"
    else
      mkdir -p "$(dirname "${local_path}")"
      cp -a "${found}" "${local_path}"
      return 0
    fi
  fi
  # curl fallback (follows redirects)
  curl -L --fail --retry 3 \
    "https://huggingface.co/datasets/${HF_REPO}/resolve/main/${repo_path}" \
    -o "${local_path}"
}

if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
  echo "[2/5] Downloading scene + car assets ..."
  ZIP_PATH="${DATA_ROOT}/scenes/${SCENE_ID}.zip"
  download_hf "scenes/nuscenes/${SCENE_ID}.zip" "${ZIP_PATH}"
  if [[ ! -d "${SCENE_DIR}" ]]; then
    echo "[unzip] ${ZIP_PATH}"
    mkdir -p "${DATA_ROOT}/scenes"
    unzip -qo "${ZIP_PATH}" -d "${DATA_ROOT}/scenes"
    # zip may contain scene-0383/ or flat files
    if [[ ! -d "${SCENE_DIR}" ]]; then
      # try to find scene.pth
      found_scene="$(find "${DATA_ROOT}/scenes" -type f -name scene.pth | head -n 1 || true)"
      if [[ -n "${found_scene}" ]]; then
        parent="$(dirname "${found_scene}")"
        if [[ "$(basename "${parent}")" != "${SCENE_ID}" ]]; then
          mkdir -p "${SCENE_DIR}"
          cp -a "${parent}/." "${SCENE_DIR}/"
        fi
      fi
    fi
  fi
  if [[ ! -f "${SCENE_DIR}/scene.pth" ]]; then
    echo "[error] ${SCENE_DIR}/scene.pth missing after download/unzip"
    exit 1
  fi
  # rewrite model_path inside cfg.yaml if present
  if [[ -f "${SCENE_DIR}/cfg.yaml" ]]; then
    "${PYTHON_BIN}" - <<PY
from omegaconf import OmegaConf
from pathlib import Path
p = Path("${SCENE_DIR}/cfg.yaml")
cfg = OmegaConf.load(p)
cfg.model_path = str(Path("${SCENE_DIR}").resolve())
OmegaConf.save(cfg, p)
print("[ok] patched cfg.model_path ->", cfg.model_path)
PY
  fi

  mkdir -p "${REALCAR_DIR}/${CAR_ID}"
  download_hf "3DRealCar/${CAR_ID}/gs.pth" "${REALCAR_DIR}/${CAR_ID}/gs.pth"
  download_hf "3DRealCar/${CAR_ID}/wlh.json" "${REALCAR_DIR}/${CAR_ID}/wlh.json"
else
  echo "[2/5] SKIP_DOWNLOAD=1"
fi

# ---------- 3) Write local configs + demo trajectory ----------
echo "[3/5] Preparing configs + demo trajectory ..."
BASE_CFG="${ROOT}/configs/sim/difix_demo_base.local.yaml"
cat > "${BASE_CFG}" <<EOF
realcar_path: ${REALCAR_DIR}
model_base: ${DATA_ROOT}/scenes
uniad_path: /dev/null
vad_path: /dev/null
ltf_path: /dev/null
output_dir: ${OUTPUT_DIR}/
HD_map:
  path: /tmp
  version: unused
EOF

TRAJ_JSON="${DATA_ROOT}/demo_traj_${SCENE_ID}.json"
"${PYTHON_BIN}" eval_render/make_demo_trajectory.py \
  --out "${TRAJ_JSON}" \
  --num_frames "${MAX_FRAMES}" \
  --x0 3.5 --y0 0 --phi 0 --speed 3.0 \
  --load_car_name "${CAR_ID}"

SCENARIO_CFG="${ROOT}/configs/benchmark/nuscenes/scene-0383-difix-demo.yaml"
# ensure scene_name matches
sed -i.bak "s/^scene_name:.*/scene_name: ${SCENE_ID}/" "${SCENARIO_CFG}" || true

# ---------- 4) Run render-only simulation ----------
FRAMES_DIR="${FRAMES_DIR:-}"
if [[ "${SKIP_SIM:-0}" != "1" ]]; then
  echo "[4/5] Running render-only simulation (no AD) ..."
  export REALCAR_PATH="${REALCAR_DIR}"
  export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

  # Prefer pixi if available (HUGSIM native env), else current python
  RUNNER=("${PYTHON_BIN}")
  if command -v pixi >/dev/null 2>&1; then
    if [[ -f "${ROOT}/pixi.toml" ]]; then
      echo "[info] pixi detected. Trying 'pixi run' (may take long on first install)."
      echo "[info] If pixi install fails on hardcoded CUDA paths, use an already-built HUGSIM env and set PYTHON_BIN."
      # Best-effort: don't auto pixi install here (too heavy / machine-specific).
      if pixi run python -c "import hugsim_env, torch; print('pixi ok', torch.cuda.is_available())" >/dev/null 2>&1; then
        RUNNER=(pixi run python)
      else
        echo "[warn] pixi env not ready; falling back to ${PYTHON_BIN}"
      fi
    fi
  fi

  set +e
  "${RUNNER[@]}" closed_loop.py \
    --scenario_path "${SCENARIO_CFG}" \
    --base_path "${BASE_CFG}" \
    --camera_path "${ROOT}/configs/sim/nuscenes_camera.yaml" \
    --kinematic_path "${ROOT}/configs/sim/kinematic.yaml" \
    --scene_json_pth "${TRAJ_JSON}" \
    --ad demo \
    --render_only \
    --max_frames "${MAX_FRAMES}" \
    --realcar_path "${REALCAR_DIR}" \
    --save_frames
  SIM_RC=$?
  set -e
  if [[ ${SIM_RC} -ne 0 ]]; then
    echo "[error] Simulation failed (exit=${SIM_RC})."
    echo "        This step needs the HUGSIM/phd-gen CUDA stack (gsplat fork, hugsim_env, etc)."
    echo "        Fix: enter a working HUGSIM env then re-run, or set SKIP_SIM=1 after manually producing frames."
    exit ${SIM_RC}
  fi

  MARKER="$(find "${OUTPUT_DIR}" -name LAST_FRAMES_DIR.txt | head -n 1 || true)"
  if [[ -n "${MARKER}" ]]; then
    FRAMES_DIR="$(cat "${MARKER}" | tr -d '\r' | head -n 1)"
  else
    FRAMES_DIR="$(find "${OUTPUT_DIR}" -type d -name '*_frames' | head -n 1 || true)"
  fi
else
  echo "[4/5] SKIP_SIM=1"
fi

if [[ -z "${FRAMES_DIR}" || ! -d "${FRAMES_DIR}" ]]; then
  echo "[error] frames dir not found. Set FRAMES_DIR=/path/to/xxx_frames"
  exit 1
fi
echo "[info] using frames: ${FRAMES_DIR}"

# ---------- 5) Difix post-process ----------
echo "[5/5] Running Difix post-process on CAM_FRONT ..."
"${PYTHON_BIN}" eval_render/apply_difix_to_sim.py \
  --frames_dir "${FRAMES_DIR}" \
  --output_dir "${FINAL_DIR}" \
  --cameras CAM_FRONT \
  --device cuda \
  --max_frames "${MAX_FRAMES}"

# Collect stable result copies
cp -f "${FINAL_DIR}/original_sim.mp4" "${FINAL_DIR}/original_sim.mp4" 2>/dev/null || true
# Also copy the closed_loop native mp4 if present
NATIVE_MP4="$(find "${OUTPUT_DIR}" -type f -name '*.mp4' | head -n 1 || true)"
if [[ -n "${NATIVE_MP4}" ]]; then
  cp -f "${NATIVE_MP4}" "${FINAL_DIR}/closed_loop_native.mp4"
fi

echo "============================================================"
echo " DONE. Results in: ${FINAL_DIR}"
echo "  - original_sim.mp4   (raw sim frames video)"
echo "  - difix_sim.mp4      (Difix-enhanced)"
echo "  - compare_sim.mp4    (left original / right Difix, CAM_FRONT)"
echo "============================================================"
ls -lh "${FINAL_DIR}"/*.mp4 2>/dev/null || true
