#!/usr/bin/env bash
# One-time download of AdaJEPA / ALRA zip archives into Google Drive,
# plus fast local unzip into /content/assets for zero Drive FUSE I/O lag.
set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/icml27_wm_tta}"
DRIVE_ASSETS="${DRIVE_ROOT}/assets"
LOCAL_ASSETS="${LOCAL_ASSETS:-/content/assets}"
WORK_REPO="${WORK_REPO:-/content/alra}"

mkdir -p "${DRIVE_ASSETS}/checkpoints" "${DRIVE_ASSETS}/data" "${DRIVE_ROOT}/runs"
mkdir -p "${LOCAL_ASSETS}/checkpoints" "${LOCAL_ASSETS}/data"

CKPT_FOLDER_URL="https://drive.google.com/drive/folders/11IVDIrVDU6W47txR_ku1RkhRUj9F4ybs?usp=sharing"
MAZE_DATA_URL="https://drive.google.com/drive/folders/1qbPO9MK7LwX2GBQq-fP_xXoy82wYlkde?usp=sharing"

CKPT_ZIP=$(find "${DRIVE_ASSETS}/checkpoints" -name "mediummaze_dynamics_shift.zip" 2>/dev/null | head -n 1 || true)
if [ -z "${CKPT_ZIP}" ]; then
    echo "=== Downloading AdaJEPA/ALRA checkpoints zip folder to Drive ==="
    gdown --folder "${CKPT_FOLDER_URL}" -O "${DRIVE_ASSETS}/checkpoints"
    CKPT_ZIP=$(find "${DRIVE_ASSETS}/checkpoints" -name "mediummaze_dynamics_shift.zip" 2>/dev/null | head -n 1 || true)
else
    echo "Found cached Drive checkpoint zip: ${CKPT_ZIP}"
fi

DATA_ZIP=$(find "${DRIVE_ASSETS}/data" -name "point_maze_medium_states.zip" 2>/dev/null | head -n 1 || true)
if [ -z "${DATA_ZIP}" ]; then
    echo "=== Downloading PointMaze-Medium data zip folder to Drive ==="
    gdown --folder "${MAZE_DATA_URL}" -O "${DRIVE_ASSETS}/data"
    DATA_ZIP=$(find "${DRIVE_ASSETS}/data" -name "point_maze_medium_states.zip" 2>/dev/null | head -n 1 || true)
else
    echo "Found cached Drive data zip: ${DATA_ZIP}"
fi

echo "=== Unzipping PointMaze checkpoint & eval data to fast local SSD (${LOCAL_ASSETS}) ==="
if [ ! -f "${LOCAL_ASSETS}/checkpoints/mediummaze_dynamics_shift/hydra.yaml" ]; then
    unzip -qo "${CKPT_ZIP}" -d "${LOCAL_ASSETS}/checkpoints"
fi

if [ ! -d "${LOCAL_ASSETS}/data/point_maze_medium" ]; then
    mkdir -p "${LOCAL_ASSETS}/data/_tmp_pm"
    unzip -qo "${DATA_ZIP}" -d "${LOCAL_ASSETS}/data/_tmp_pm"
    # Handle whether the zip contains a top-level folder or direct files (states.pth, val/, etc.)
    if [ -d "${LOCAL_ASSETS}/data/_tmp_pm/point_maze_medium" ]; then
        mv "${LOCAL_ASSETS}/data/_tmp_pm/point_maze_medium" "${LOCAL_ASSETS}/data/point_maze_medium"
        rm -rf "${LOCAL_ASSETS}/data/_tmp_pm"
    elif [ -d "${LOCAL_ASSETS}/data/_tmp_pm/point_maze_medium_states" ]; then
        mv "${LOCAL_ASSETS}/data/_tmp_pm/point_maze_medium_states" "${LOCAL_ASSETS}/data/point_maze_medium"
        rm -rf "${LOCAL_ASSETS}/data/_tmp_pm"
    else
        mv "${LOCAL_ASSETS}/data/_tmp_pm" "${LOCAL_ASSETS}/data/point_maze_medium"
    fi
fi

# Also unzip PushObj checkpoint & eval targets (already included in upstream CKPT_FOLDER_URL)
PUSHOBJ_CKPT_ZIP=$(find "${DRIVE_ASSETS}" -name "pushobj_shape_shift.zip" 2>/dev/null | head -n 1 || true)
if [ -n "${PUSHOBJ_CKPT_ZIP}" ] && [ ! -f "${LOCAL_ASSETS}/checkpoints/pushobj_shape_shift/hydra.yaml" ]; then
    echo "=== Unzipping PushObj checkpoint to ${LOCAL_ASSETS}/checkpoints ==="
    unzip -qo "${PUSHOBJ_CKPT_ZIP}" -d "${LOCAL_ASSETS}/checkpoints"
fi

PUSHOBJ_DATA_ZIP=$(find "${DRIVE_ASSETS}" -name "pushobj_eval.zip" 2>/dev/null | head -n 1 || true)
if [ -n "${PUSHOBJ_DATA_ZIP}" ] && [ ! -d "${LOCAL_ASSETS}/data/pushobj_eval" ]; then
    echo "=== Unzipping PushObj eval targets to ${LOCAL_ASSETS}/data ==="
    mkdir -p "${LOCAL_ASSETS}/data/_tmp_po"
    unzip -qo "${PUSHOBJ_DATA_ZIP}" -d "${LOCAL_ASSETS}/data/_tmp_po"
    if [ -d "${LOCAL_ASSETS}/data/_tmp_po/pushobj_eval" ]; then
        mv "${LOCAL_ASSETS}/data/_tmp_po/pushobj_eval" "${LOCAL_ASSETS}/data/pushobj_eval"
        rm -rf "${LOCAL_ASSETS}/data/_tmp_po"
    else
        mv "${LOCAL_ASSETS}/data/_tmp_po" "${LOCAL_ASSETS}/data/pushobj_eval"
    fi
fi

if [ -d "${WORK_REPO}" ]; then
    rm -rf "${WORK_REPO}/checkpoints" "${WORK_REPO}/data"
    ln -sfn "${LOCAL_ASSETS}/checkpoints" "${WORK_REPO}/checkpoints"
    ln -sfn "${LOCAL_ASSETS}/data" "${WORK_REPO}/data"
fi

echo "=== Verified local paths ==="
ls -la "${LOCAL_ASSETS}/checkpoints/mediummaze_dynamics_shift"
ls -la "${LOCAL_ASSETS}/data/point_maze_medium"
