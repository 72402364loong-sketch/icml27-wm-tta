#!/usr/bin/env bash
# Phase 4 Cross-Environment Validation Runner (PyMunk PushObj: Contact Shape & Dynamics Shifts).
# Uses the EXACT SAME locked GHC v1.0 hyperparameters (ZERO per-environment retuning!).
#
# Usage (on Colab L4 / T4 / A100):
#   N_EVALS=50 SEED=53 OUT_ROOT=/content/drive/MyDrive/icml27_wm_tta/runs/phase4_pushobj bash scripts/run_phase4_pushobj.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WM_DIR="${REPO_ROOT}/wm_tta"
PY_BIN="${PY_BIN:-/content/.venv_wmtta/bin/python}"
OUT_ROOT="${OUT_ROOT:-/content/drive/MyDrive/icml27_wm_tta/runs/phase4_pushobj}"
N_EVALS="${N_EVALS:-50}"
SEED="${SEED:-53}"
PROBE_EVERY="${PROBE_EVERY:-10}"

SHIFTS="${SHIFTS:-pushobj_shape pushobj_force pushobj_rot45 pushobj_stream}"
METHODS="${METHODS:-frozen shift_online alra adajepa_last sft_jepa ghc}"

export SDL_VIDEODRIVER="dummy"
export HYDRA_FULL_ERROR=1

# Ensure PushObj assets are unzipped locally if cached on Drive
if [ ! -f "${WM_DIR}/checkpoints/pushobj_shape_shift/hydra.yaml" ] || [ ! -d "${WM_DIR}/data/pushobj_eval" ]; then
    WORK_REPO="${WM_DIR}" bash "${REPO_ROOT}/scripts/download_assets_colab.sh"
fi

# Auto-discover val_T plan_targets.pkl path
EVAL_PKL=$(find "${WM_DIR}/data/pushobj_eval" -path "*val_T*" -name "plan_targets.pkl" 2>/dev/null | head -n 1 || true)
if [ -z "${EVAL_PKL}" ]; then
    EVAL_PKL=$(find "${WM_DIR}/data/pushobj_eval" -name "plan_targets.pkl" 2>/dev/null | head -n 1 || true)
fi
if [ -z "${EVAL_PKL}" ]; then
    echo "ERROR: Could not find PushObj plan_targets.pkl under ${WM_DIR}/data/pushobj_eval" >&2
    exit 1
fi
echo "[PushObj] Using eval targets: ${EVAL_PKL}"

mkdir -p "${OUT_ROOT}"
cd "${WM_DIR}"

run_one() {
    local shift_name="$1"
    local method_name="$2"
    local run_dir="${OUT_ROOT}/${shift_name}/${method_name}/seed${SEED}"
    mkdir -p "${run_dir}"

    # Fast-skip completed runs
    local log_file="${run_dir}/per_iter_logs.json"
    if [ -f "${log_file}" ]; then
        local n_done
        n_done=$(python3 - "${log_file}" <<'PYEOF'
import json, sys
by_ep = {}
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    by_ep.setdefault(int(r["sample_idx"]), []).append(r)
done = sum(1 for rs in by_ep.values() if any(x.get("success") for x in rs) or max(x["step"] for x in rs) >= 20)
print(done)
PYEOF
)
        if [ "${n_done}" -ge "${N_EVALS}" ]; then
            echo "[SKIP] shift=${shift_name} | method=${method_name} | seed=${SEED} already complete (${n_done}/${N_EVALS} eps)"
            return 0
        fi
    fi

    # Shift overrides (applied via shift_stream so segment goal generation stays 100% physically valid & identical!)
    local shift_args=()
    case "${shift_name}" in
        pushobj_shape)
            # Native OOD T-block contact shape shift (model trained on non-T shapes)
            ;;
        pushobj_force)
            shift_args=(
                '++planner.shift_stream_block_size=50'
                '++planner.shift_stream=[{name:force,const_force_x:0.18,const_force_y:-0.18}]'
            )
            ;;
        pushobj_rot45)
            shift_args=(
                '++planner.shift_stream_block_size=50'
                '++planner.shift_stream=[{name:rot45,action_rot_deg:45.0}]'
            )
            ;;
        pushobj_stream)
            # Non-stationary 10-ep block stream on OOD T-block: shape -> rot45 -> force -> ice_damping -> shape
            shift_args=(
                '++planner.shift_stream_block_size=10'
                '++planner.shift_stream=[{name:shape_only},{name:rot45,action_rot_deg:45.0},{name:force,const_force_x:0.18,const_force_y:-0.18},{name:ice_damp,space_damping:0.85}]'
            )
            ;;
        *)
            echo "Unknown PushObj shift: ${shift_name}" >&2
            return 1
            ;;
    esac

    # Method overrides (EXACT SAME locked hyperparameters as PointMaze!)
    local method_args=()
    case "${method_name}" in
        frozen)
            method_args=(planner.adapt.mode=residual planner.adapt.lr=0.0 planner.adapt.steps=0)
            ;;
        shift_online)
            method_args=(planner.adapt.mode=shift_online planner.adapt.shift_ema=0.7 planner.adapt.steps=1)
            ;;
        alra)
            method_args=(planner.adapt.mode=residual planner.adapt.lr=1e-2 planner.adapt.steps=1)
            ;;
        adajepa_last)
            method_args=(planner.adapt.mode=layer planner.adapt.predictor_block=last planner.adapt.lr=5e-4 planner.adapt.encoder_lr=1e-5 planner.adapt.steps=1)
            ;;
        sft_jepa)
            method_args=(planner.adapt.mode=sft_jepa planner.adapt.lr=5e-4 planner.adapt.lora_rank=8 planner.adapt.shift_ema=0.7 planner.adapt.reset_slow_each_episode=false planner.adapt.steps=1)
            ;;
        ghc)
            method_args=(
                planner.adapt.mode=ghc planner.adapt.lr=5e-4 planner.adapt.lora_rank=8
                planner.adapt.shift_ema=0.7 planner.adapt.enable_l0=true planner.adapt.use_l0_gate=true
                planner.adapt.use_dir_proj=false planner.adapt.couple_slow_fast=false
                planner.adapt.l0_r2_thresh=0.30 planner.adapt.l0_min_windows=3
                planner.adapt.use_anchor=true planner.adapt.anchor_decay=1e-3 planner.adapt.grad_clip=0.0
                planner.adapt.persistent_optim=false planner.adapt.use_reset_gate=true
                planner.adapt.cusum_drift=0.10 planner.adapt.cusum_threshold=0.80
                planner.adapt.cusum_eps=0.02 planner.adapt.cusum_max_step=0.60
                planner.adapt.cusum_window=3 planner.adapt.cusum_warmup=25
                planner.adapt.use_sens_gate=false
                planner.adapt.reset_slow_each_episode=false planner.adapt.steps=1
            )
            ;;
        ghc_proj)
            method_args=(
                planner.adapt.mode=ghc planner.adapt.lr=5e-4 planner.adapt.lora_rank=8
                planner.adapt.shift_ema=0.7 planner.adapt.enable_l0=true planner.adapt.use_l0_gate=true
                planner.adapt.use_dir_proj=true planner.adapt.couple_slow_fast=true
                planner.adapt.l0_r2_thresh=0.30 planner.adapt.l0_min_windows=3
                planner.adapt.use_anchor=true planner.adapt.anchor_decay=1e-4 planner.adapt.grad_clip=0.0
                planner.adapt.persistent_optim=false planner.adapt.use_reset_gate=true
                planner.adapt.cusum_drift=0.10 planner.adapt.cusum_threshold=0.80
                planner.adapt.cusum_eps=0.02 planner.adapt.cusum_max_step=0.60
                planner.adapt.cusum_window=3 planner.adapt.cusum_warmup=25
                planner.adapt.use_sens_gate=false
                planner.adapt.reset_slow_each_episode=false planner.adapt.steps=1
            )
            ;;
        *)
            echo "Unknown method: ${method_name}" >&2
            return 1
            ;;
    esac

    echo "================================================================"
    echo "[Phase 4 PushObj] shift=${shift_name} | method=${method_name} | seed=${SEED} | n_evals=${N_EVALS}"
    echo "  out=${run_dir}"
    echo "================================================================"

    "${PY_BIN}" plan.py --config-name phase4_pushobj.yaml \
        "hydra.run.dir=${run_dir}" \
        "ckpt_base_path=${WM_DIR}/checkpoints/pushobj_shape_shift" \
        "eval_data_path=${EVAL_PKL}" \
        "n_evals=${N_EVALS}" \
        "seed=${SEED}" \
        "planner.probe.every=${PROBE_EVERY}" \
        "${method_args[@]}" \
        "${shift_args[@]}"
}

for s in ${SHIFTS}; do
    for m in ${METHODS}; do
        run_one "${s}" "${m}"
    done
done

echo "=== ALL PHASE 4 PUSHOBJ RUNS COMPLETE ==="
