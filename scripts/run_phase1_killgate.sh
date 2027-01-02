#!/usr/bin/env bash
# Phase 1 Kill-Gate Sweep Runner (PointMaze-Medium, Tier 1-3 shifts x 5 baselines).
# Automatically writes incremental per-episode logs to Google Drive and supports resume.
#
# Usage (on Colab A100):
#   N_EVALS=50 SEED=53 OUT_ROOT=/content/drive/MyDrive/icml27_wm_tta/runs/phase1_kg bash scripts/run_phase1_killgate.sh
#   SHIFTS="tier1_force tier2_dens10 tier3_dual" METHODS="frozen shift_online alra adajepa_last sft_jepa" bash scripts/run_phase1_killgate.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WM_DIR="${REPO_ROOT}/wm_tta"
PY_BIN="${PY_BIN:-/content/.venv_wmtta/bin/python}"
OUT_ROOT="${OUT_ROOT:-/content/drive/MyDrive/icml27_wm_tta/runs/phase1_kg}"
N_EVALS="${N_EVALS:-50}"
SEED="${SEED:-53}"
PROBE_EVERY="${PROBE_EVERY:-2}"
PROBE_ENABLED="${PROBE_ENABLED:-true}"

SHIFTS="${SHIFTS:-tier1_force tier2_damp50 tier2_dens10 tier2_rot45 tier3_dual tier3_stream}"
METHODS="${METHODS:-frozen shift_online alra adajepa_last sft_jepa}"

export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export HYDRA_FULL_ERROR=1

mkdir -p "${OUT_ROOT}"
cd "${WM_DIR}"

run_one() {
    local shift_name="$1"
    local method_name="$2"
    local run_dir="${OUT_ROOT}/${shift_name}/${method_name}/seed${SEED}"
    mkdir -p "${run_dir}"

    # Fast-skip runs that already completed all N_EVALS episodes on Drive (including continual sft_jepa)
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

    # Shift overrides
    local shift_args=()
    case "${shift_name}" in
        no_shift)
            ;;
        tier1_force)
            shift_args=(++env_kwargs_override.const_force_x=0.35 ++env_kwargs_override.const_force_y=-0.35)
            ;;
        tier2_damp50)
            shift_args=(++env_kwargs_override.damping_scale=50.0)
            ;;
        tier2_dens10)
            shift_args=(++env_kwargs_override.density_scale=10.0)
            ;;
        tier2_rot45)
            shift_args=(++env_kwargs_override.action_rot_deg=45.0)
            ;;
        tier3_dual)
            shift_args=(++env_kwargs_override.spatial_damping_scale=50.0 ++env_kwargs_override.spatial_split_x=3.5)
            ;;
        tier3_stream)
            # Block-switched 4-regime non-stationary stream (10 eps/block across 50 eps -> 4 regime boundaries)
            # Lets Slow LoRA converge inside each block, then sharply tests cross-boundary negative transfer.
            shift_args=(
                '++planner.shift_stream_block_size=10'
                '++planner.shift_stream=[{name:damp50,damping_scale:50.0},{name:rot45,action_rot_deg:45.0},{name:dens02,density_scale:0.2},{name:force,const_force_x:0.35,const_force_y:-0.35}]'
            )
            ;;
        *)
            echo "Unknown shift: ${shift_name}" >&2
            return 1
            ;;
    esac

    # Method overrides
    local method_args=()
    case "${method_name}" in
        frozen)
            method_args=(planner.adapt.mode=residual planner.adapt.lr=0.0 planner.adapt.steps=0)
            ;;
        shift_online)
            method_args=(planner.adapt.mode=shift_online planner.adapt.shift_ema=0.7 planner.adapt.steps=1)
            ;;
        alra)
            # Match ALRA paper LR (1e-4 for mass/density, 1e-2 otherwise)
            local alra_lr="1e-2"
            if [ "${shift_name}" = "tier2_dens10" ]; then
                alra_lr="1e-4"
            fi
            method_args=(planner.adapt.mode=residual "planner.adapt.lr=${alra_lr}" planner.adapt.steps=1)
            ;;
        adajepa_last)
            method_args=(planner.adapt.mode=layer planner.adapt.predictor_block=last planner.adapt.lr=5e-4 planner.adapt.encoder_lr=1e-5 planner.adapt.steps=1)
            ;;
        adajepa_first)
            method_args=(planner.adapt.mode=layer planner.adapt.predictor_block=first planner.adapt.lr=5e-4 planner.adapt.encoder_lr=1e-5 planner.adapt.steps=1)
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
        ghc_sens_gate)
            method_args=(
                planner.adapt.mode=ghc planner.adapt.lr=5e-4 planner.adapt.lora_rank=8
                planner.adapt.shift_ema=0.7 planner.adapt.enable_l0=true planner.adapt.use_l0_gate=true
                planner.adapt.l0_r2_thresh=0.30 planner.adapt.l0_min_windows=3
                planner.adapt.use_anchor=true planner.adapt.anchor_decay=1e-3 planner.adapt.grad_clip=0.0
                planner.adapt.persistent_optim=false planner.adapt.use_reset_gate=true
                planner.adapt.cusum_drift=0.10 planner.adapt.cusum_threshold=0.80
                planner.adapt.cusum_eps=0.02 planner.adapt.cusum_max_step=0.60
                planner.adapt.cusum_window=3 planner.adapt.cusum_warmup=25
                planner.adapt.use_sens_gate=true planner.adapt.sens_collapse_thresh=0.55 planner.adapt.sens_ema_beta=0.10
                planner.adapt.reset_slow_each_episode=false planner.adapt.steps=1
            )
            ;;
        ghc_no_l0_gate)
            method_args=(
                planner.adapt.mode=ghc planner.adapt.lr=5e-4 planner.adapt.lora_rank=8
                planner.adapt.shift_ema=0.7 planner.adapt.enable_l0=true planner.adapt.use_l0_gate=false
                planner.adapt.use_anchor=true planner.adapt.anchor_decay=1e-3 planner.adapt.grad_clip=0.0
                planner.adapt.persistent_optim=false planner.adapt.use_reset_gate=true
                planner.adapt.cusum_drift=0.10 planner.adapt.cusum_threshold=0.80
                planner.adapt.cusum_eps=0.02 planner.adapt.cusum_max_step=0.60
                planner.adapt.cusum_window=3 planner.adapt.cusum_warmup=25
                planner.adapt.use_sens_gate=false
                planner.adapt.reset_slow_each_episode=false planner.adapt.steps=1
            )
            ;;
        ghc_no_reset)
            method_args=(
                planner.adapt.mode=ghc planner.adapt.lr=5e-4 planner.adapt.lora_rank=8
                planner.adapt.shift_ema=0.7 planner.adapt.enable_l0=true planner.adapt.use_l0_gate=true
                planner.adapt.l0_r2_thresh=0.30 planner.adapt.l0_min_windows=3
                planner.adapt.use_anchor=true planner.adapt.anchor_decay=1e-3 planner.adapt.grad_clip=0.0
                planner.adapt.persistent_optim=false planner.adapt.use_reset_gate=false
                planner.adapt.use_sens_gate=false
                planner.adapt.reset_slow_each_episode=false planner.adapt.steps=1
            )
            ;;
        ghc_slow_only)
            method_args=(
                planner.adapt.mode=ghc planner.adapt.lr=5e-4 planner.adapt.lora_rank=8
                planner.adapt.enable_l0=false planner.adapt.use_l0_gate=false
                planner.adapt.use_anchor=true planner.adapt.anchor_decay=1e-3 planner.adapt.grad_clip=0.0
                planner.adapt.persistent_optim=false planner.adapt.use_reset_gate=true
                planner.adapt.cusum_drift=0.10 planner.adapt.cusum_threshold=0.80
                planner.adapt.cusum_eps=0.02 planner.adapt.cusum_max_step=0.60
                planner.adapt.cusum_window=3 planner.adapt.cusum_warmup=25
                planner.adapt.use_sens_gate=false
                planner.adapt.reset_slow_each_episode=false planner.adapt.steps=1
            )
            ;;
        ghc_no_anchor)
            method_args=(
                planner.adapt.mode=ghc planner.adapt.lr=5e-4 planner.adapt.lora_rank=8
                planner.adapt.shift_ema=0.7 planner.adapt.enable_l0=true planner.adapt.use_l0_gate=true
                planner.adapt.l0_r2_thresh=0.30 planner.adapt.l0_min_windows=3
                planner.adapt.use_anchor=false planner.adapt.persistent_optim=false
                planner.adapt.use_reset_gate=true planner.adapt.cusum_drift=0.10 planner.adapt.cusum_threshold=0.80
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
    echo "[Phase 1 Kill-Gate] shift=${shift_name} | method=${method_name} | seed=${SEED} | n_evals=${N_EVALS}"
    echo "  out=${run_dir}"
    echo "================================================================"

    "${PY_BIN}" plan.py --config-name phase1_killgate_maze.yaml \
        "hydra.run.dir=${run_dir}" \
        "ckpt_base_path=${WM_DIR}/checkpoints/mediummaze_dynamics_shift" \
        "eval_data_path=${WM_DIR}/data/point_maze_medium" \
        "n_evals=${N_EVALS}" \
        "seed=${SEED}" \
        "planner.probe.enabled=${PROBE_ENABLED}" \
        "planner.probe.every=${PROBE_EVERY}" \
        "${method_args[@]}" \
        "${shift_args[@]}"
}

for s in ${SHIFTS}; do
    for m in ${METHODS}; do
        run_one "${s}" "${m}"
    done
done

echo "=== ALL PHASE 1 KILL-GATE RUNS COMPLETE ==="
