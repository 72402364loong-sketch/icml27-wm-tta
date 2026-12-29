#!/usr/bin/env bash
# Fast (~2 min) Colab Linux x86_64 + CUDA + MuJoCo 2.10 + uv setup for ALRA / AdaJEPA.
# Run on T4/L4 first to verify before burning A100 compute units!
set -euo pipefail

ENV_DIR="${ENV_DIR:-/content/.venv_wmtta}"
PY_BIN="${ENV_DIR}/bin/python"
MUJOCO_DIR="${HOME}/.mujoco"

echo "=== [1/5] System libraries for headless MuJoCo (Ubuntu 22/24 compatible) ==="
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    build-essential \
    patchelf \
    libosmesa6-dev \
    libgl1 \
    libglx-mesa0 \
    libegl1 \
    libglfw3 \
    libglew-dev \
    xvfb \
    ffmpeg \
    wget \
    unzip >/dev/null

echo "=== [2/5] MuJoCo 2.10 binary (cached in ${MUJOCO_DIR}) ==="
if [ ! -d "${MUJOCO_DIR}/mujoco210" ]; then
    mkdir -p "${MUJOCO_DIR}"
    wget -q https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz -O /tmp/mujoco210.tar.gz
    tar -xzf /tmp/mujoco210.tar.gz -C "${MUJOCO_DIR}"
    rm -f /tmp/mujoco210.tar.gz
fi

export LD_LIBRARY_PATH="${MUJOCO_DIR}/mujoco210/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_DIR}/mujoco210"
export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export CFLAGS="-Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration"

echo "=== [3/5] Install uv and create Python 3.10 venv (DINOv2 main needs PEP 604 float|None) ==="
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"

# Colab sets UV_SYSTEM_PYTHON=1; unset it and always target PY_BIN explicitly!
unset UV_SYSTEM_PYTHON || true

if [ ! -x "${PY_BIN}" ]; then
    uv venv --python 3.10 "${ENV_DIR}"
fi
# shellcheck disable=SC1091
source "${ENV_DIR}/bin/activate"

echo "=== [4/5] Install minimal CUDA PyTorch + ALRA/AdaJEPA runtime deps into ${ENV_DIR} ==="
uv pip install --python "${PY_BIN}" \
    "pip<24.1" "setuptools<71" "wheel" "cython==0.29.37" "numpy==1.26.4"

uv pip install --python "${PY_BIN}" \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    --index-strategy unsafe-best-match \
    torch==2.3.0+cu121 torchvision==0.18.0+cu121

uv pip install --python "${PY_BIN}" \
    hydra-core==1.2.0 \
    omegaconf==2.3.0 \
    hydra-submitit-launcher==1.2.0 \
    submitit==1.5.1 \
    einops==0.4.1 \
    gym==0.23.1 \
    scipy==1.13.1 \
    scikit-image==0.19.3 \
    matplotlib==3.5.3 \
    imageio==2.34.1 \
    imageio-ffmpeg==0.4.9 \
    pillow==10.3.0 \
    opencv-python-headless==4.6.0.66 \
    pymunk==6.8.0 \
    pygame==2.5.2 \
    shapely==2.0.3 \
    tqdm==4.66.4 \
    wandb==0.13.1 \
    sentry-sdk==1.45.0 \
    protobuf==3.20.3 \
    decord==0.6.0 \
    h5py==3.11.0 \
    gdown \
    huggingface_hub

# Compile/install mujoco-py and d4rl without pulling broken legacy transitive pins
uv pip install --python "${PY_BIN}" --no-build-isolation mujoco-py==2.1.2.14
uv pip install --python "${PY_BIN}" --no-deps "git+https://github.com/Farama-Foundation/d4rl@master#egg=d4rl"
uv pip install --python "${PY_BIN}" termcolor pybullet dm_control mujoco==3.2.7

echo "=== [5/5] Verification check ==="
"${PY_BIN}" - <<'PY'
import os, torch, gym, mujoco_py
print("Python OK | PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("mujoco_py imported successfully! MUJOCO_GL =", os.environ.get("MUJOCO_GL"))
PY

echo "DONE! Use ${PY_BIN} (or source ${ENV_DIR}/bin/activate)"
