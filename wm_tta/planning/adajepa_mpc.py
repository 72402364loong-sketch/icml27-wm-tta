"""MPC planner with AdaJEPA, ALRA, Shift-Online, sft-JEPA, Kill-Gate probes,
Tier 3 non-stationary shift streams, and Colab-proof incremental flush/resume.
"""

import csv
import json
import logging
import os
import re
import time

import numpy as np
import torch
from einops import rearrange

from .adajepa import AdaJEPATrainer
from .baselines import SftJEPATrainer, ShiftOnlineTrainer
from .ghc import GHCTrainer
from .mpc import MPCPlanner, _cuda_sync
from .probes import CounterfactualDiagnosticProbe, compute_excitation_metrics
from .residual_adapt import ResidualTrainer

log = logging.getLogger(__name__)


class AdaJEPAMPCPlanner(MPCPlanner):
    def __init__(
        self,
        adapt=None,
        probe=None,
        shift_stream=None,
        shift_stream_block_size: int = 1,
        resume=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        adapt = dict(adapt) if adapt else {}
        probe = dict(probe) if probe else {}
        self.resume = bool(resume)
        self.shift_stream = list(shift_stream) if shift_stream else None
        self.shift_stream_block_size = max(1, int(shift_stream_block_size))
        self.adajepa_finetune_every = adapt.get("finetune_every", 1)
        self.replay_mode, self.replay_size = self._parse_replay_buffer(adapt.get("replay_buffer", False))
        self.adapt_mode = adapt.get("mode", "layer")

        if self.adapt_mode == "residual":
            self.adajepa_trainer = ResidualTrainer(
                wm=self.wm,
                lr=adapt.get("lr", 5e-4),
                steps=adapt.get("steps", 1),
                optimizer_name=adapt.get("optimizer", "adam"),
            )
            self._is_continual = False
        elif self.adapt_mode == "layer":
            self.adajepa_trainer = AdaJEPATrainer(
                wm=self.wm,
                lr=adapt.get("lr", 5e-4),
                steps=adapt.get("steps", 1),
                optimizer_name=adapt.get("optimizer", "adam"),
                finetune_encoder=adapt.get("finetune_encoder", True),
                last_layer_only=adapt.get("last_layer_only", True),
                encoder_lr=adapt.get("encoder_lr", None),
                encoder_last_layer_only=adapt.get("encoder_last_layer_only", True),
                predictor_block=adapt.get("predictor_block", "last"),
            )
            self._is_continual = False
        elif self.adapt_mode == "shift_online":
            self.adajepa_trainer = ShiftOnlineTrainer(
                wm=self.wm,
                ema_beta=adapt.get("shift_ema", 0.7),
                steps=adapt.get("steps", 1),
            )
            self._is_continual = False
        elif self.adapt_mode == "sft_jepa":
            reset_slow = bool(adapt.get("reset_slow_each_episode", False))
            self.adajepa_trainer = SftJEPATrainer(
                wm=self.wm,
                lr=adapt.get("lr", 5e-4),
                steps=adapt.get("steps", 1),
                optimizer_name=adapt.get("optimizer", "adam"),
                lora_rank=adapt.get("lora_rank", 8),
                lora_alpha=adapt.get("lora_alpha", 16.0),
                fast_ema_beta=adapt.get("shift_ema", 0.7),
                reset_slow_each_episode=reset_slow,
            )
            self._is_continual = not reset_slow
        elif self.adapt_mode == "ghc":
            reset_slow = bool(adapt.get("reset_slow_each_episode", False))
            self.adajepa_trainer = GHCTrainer(
                wm=self.wm,
                lr=adapt.get("lr", 5e-4),
                steps=adapt.get("steps", 1),
                optimizer_name=adapt.get("optimizer", "adam"),
                lora_rank=adapt.get("lora_rank", 8),
                lora_alpha=adapt.get("lora_alpha", 16.0),
                frameskip=self.evaluator.frameskip,
                enable_l0=bool(adapt.get("enable_l0", True)),
                use_l0_gate=bool(adapt.get("use_l0_gate", True)),
                use_dir_proj=bool(adapt.get("use_dir_proj", False)),
                couple_slow_fast=bool(adapt.get("couple_slow_fast", False)),
                fast_ema_beta=float(adapt.get("shift_ema", 0.7)),
                l0_r2_thresh=float(adapt.get("l0_r2_thresh", 0.30)),
                l0_min_div=float(adapt.get("l0_min_div", 0.15)),
                l0_min_windows=int(adapt.get("l0_min_windows", 3)),
                use_anchor=bool(adapt.get("use_anchor", True)),
                anchor_decay=float(adapt.get("anchor_decay", 1e-3)),
                grad_clip=float(adapt.get("grad_clip", 0.0)),
                persistent_optim=bool(adapt.get("persistent_optim", False)),
                use_reset_gate=bool(adapt.get("use_reset_gate", True)),
                cusum_drift=float(adapt.get("cusum_drift", 0.10)),
                cusum_threshold=float(adapt.get("cusum_threshold", 0.80)),
                cusum_eps=float(adapt.get("cusum_eps", 0.02)),
                cusum_max_step=float(adapt.get("cusum_max_step", 0.60)),
                cusum_window=int(adapt.get("cusum_window", 3)),
                cusum_warmup=int(adapt.get("cusum_warmup", 25)),
                use_sens_gate=bool(adapt.get("use_sens_gate", False)),
                sens_collapse_thresh=float(adapt.get("sens_collapse_thresh", 0.55)),
                sens_ema_beta=float(adapt.get("sens_ema_beta", 0.10)),
                reset_slow_each_episode=reset_slow,
            )
            self._is_continual = not reset_slow
        else:
            raise ValueError(
                f"Invalid adapt.mode: {self.adapt_mode!r}; expected 'layer', 'residual', 'shift_online', 'sft_jepa', or 'ghc'"
            )

        self.probe_enabled = bool(probe.get("enabled", False))
        self.probe_every = int(probe.get("every", 1))
        self.diagnostic_probe = (
            CounterfactualDiagnosticProbe(
                wm=self.wm,
                preprocessor=self.preprocessor,
                objective_fn=self.objective_fn,
                frameskip=self.evaluator.frameskip,
                n_fan=int(probe.get("n_fan", 16)),
                horizon_chunks=int(probe.get("horizon_chunks", 5)),
                render_latent=bool(probe.get("render_latent", True)),
            )
            if self.probe_enabled
            else None
        )

        self._adajepa_loss_records = []
        self._records = []
        self._sample_idx = 0
        self._obs_buffer, self._act_buffer, self._segment_scores = [], [], []
        self._cur_env_proxy = None
        self._cur_obs_g = None
        self._cur_state_g = None
        self._prev_pos = None
        self._cur_episode_shift_name = None

    @staticmethod
    def _parse_replay_buffer(cfg):
        if not cfg:
            return None, 0
        m = re.match(r"(recent|hard)(\d+)$", str(cfg))
        if not m:
            raise ValueError(
                f"Invalid adapt.replay_buffer: {cfg!r}; expected false, 'recent<N>', or 'hard<N>'"
            )
        return m.group(1), int(m.group(2))

    def _per_iter_log_path(self):
        if self.log_filename is None:
            return None
        out_dir = os.path.dirname(self.log_filename) or "."
        return os.path.join(out_dir, "per_iter_logs.json")

    def _load_completed_episodes(self):
        """Load already-flushed episode records for Colab disconnect resume."""
        path = self._per_iter_log_path()
        if not self.resume or self._is_continual or path is None or not os.path.exists(path):
            return {}, []
        existing_records = []
        by_ep = {}
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                existing_records.append(rec)
                by_ep.setdefault(rec["sample_idx"], []).append(rec)
        # Keep only episodes that terminated (either succeeded or reached max_iter)
        completed = {}
        for ep_id, recs in by_ep.items():
            if any(r.get("success", False) for r in recs) or max(r["step"] for r in recs) >= self.max_iter:
                completed[ep_id] = recs
        if completed:
            log.info("Resume enabled: loaded %d completed episodes from %s", len(completed), path)
        return completed, [r for ep_id in sorted(completed) for r in completed[ep_id]]

    def _append_episode_records(self, ep_records):
        path = self._per_iter_log_path()
        if path is None or not ep_records:
            return
        with open(path, "a") as f:
            for rec in ep_records:
                f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _apply_stream_shift_if_needed(self, env_proxy, sample_idx: int):
        if not self.shift_stream:
            self._cur_episode_shift_name = None
            return
        block_idx = sample_idx // self.shift_stream_block_size
        entry = self.shift_stream[block_idx % len(self.shift_stream)]
        name = entry.get("name", f"regime_{block_idx % len(self.shift_stream)}")
        params = {k: v for k, v in entry.items() if k != "name"}
        raw_env = getattr(env_proxy, "_env", None)
        if raw_env is not None:
            raw_env = getattr(raw_env, "unwrapped", raw_env)
        if raw_env is not None and hasattr(raw_env, "set_shift_params"):
            raw_env.set_shift_params(params)
        self._cur_episode_shift_name = name

    def plan(self, obs_0, obs_g, actions=None):
        """Plan one sample at a time with incremental Google-Drive-safe flushing & resume."""
        n_evals = obs_0["visual"].shape[0]
        all_actions, all_action_lens = [], []

        completed_eps, resumed_records = self._load_completed_episodes()
        path = self._per_iter_log_path()
        if path is not None:
            # Rewrite log cleanly with only completed episodes before appending new ones
            with open(path, "w") as f:
                for rec in resumed_records:
                    f.write(json.dumps(rec) + "\n")
                f.flush()
        self._records = list(resumed_records)

        if hasattr(self.adajepa_trainer, "reset_slow"):
            self.adajepa_trainer.reset_slow()

        for i in range(n_evals):
            if i in completed_eps:
                # Reconstruct dummy action placeholder so final concat still succeeds
                dummy_act = torch.zeros(1, self.n_taken_actions, self.action_dim, device=self.device)
                ep_recs = completed_eps[i]
                hit_steps = [r["step"] for r in ep_recs if r.get("success", False)]
                a_len = np.array([min(hit_steps) * self.n_taken_actions if hit_steps else np.inf])
                all_actions.append(dummy_act)
                all_action_lens.append(a_len)
                continue

            self.adajepa_trainer.reset()
            self._sample_idx = i
            self._obs_buffer, self._act_buffer, self._segment_scores = [], [], []
            self.plan_suffix = f"_s{i}"
            env_i = _EnvWorkerProxy(self.env, i)
            self._apply_stream_shift_if_needed(env_i, i)
            self._cur_env_proxy = env_i
            self._cur_obs_g = {k: v[i : i + 1] for k, v in obs_g.items()}
            self._cur_state_g = self.evaluator.state_g[i].copy()
            self._prev_pos = self.evaluator.state_0[i, :2].copy()

            ep_start_idx = len(self._records)
            actions_i, action_len_i = self._plan_single(
                obs_0_i={k: v[i : i + 1] for k, v in obs_0.items()},
                obs_g_i=self._cur_obs_g,
                env_i=env_i,
                seed_i=[self.evaluator.seed[i]],
                state_0_i=self.evaluator.state_0[i : i + 1],
                state_g_i=self.evaluator.state_g[i : i + 1],
            )
            self._append_episode_records(self._records[ep_start_idx:])
            all_actions.append(actions_i)
            all_action_lens.append(action_len_i)

        self.plan_suffix = ""
        self.adajepa_trainer.reset()
        if hasattr(self.adajepa_trainer, "reset_slow"):
            self.adajepa_trainer.reset_slow()
        self._dump_summary_logs(self._records, n_evals)
        self._dump_adajepa_loss_csv()

        max_T = max(a.shape[1] for a in all_actions)
        padded = []
        for a in all_actions:
            if a.shape[1] < max_T:
                pad = torch.zeros(
                    a.shape[0], max_T - a.shape[1], a.shape[2],
                    device=a.device, dtype=a.dtype,
                )
                a = torch.cat([a, pad], dim=1)
            padded.append(a)
        return torch.cat(padded, dim=0), np.concatenate(all_action_lens)

    def _plan_single(self, obs_0_i, obs_g_i, env_i, seed_i, state_0_i, state_g_i):
        saved = (
            self.evaluator.env,
            self.evaluator.seed,
            self.evaluator.obs_0,
            self.evaluator.obs_g,
            self.evaluator.state_0,
            self.evaluator.state_g,
        )
        self.evaluator.env = env_i
        self.evaluator.seed = seed_i
        self.evaluator.obs_0 = obs_0_i
        self.evaluator.obs_g = obs_g_i
        self.evaluator.state_0 = state_0_i
        self.evaluator.state_g = state_g_i
        try:
            return super().plan(obs_0_i, obs_g_i)
        finally:
            (
                self.evaluator.env,
                self.evaluator.seed,
                self.evaluator.obs_0,
                self.evaluator.obs_g,
                self.evaluator.state_0,
                self.evaluator.state_g,
            ) = saved

    def _post_env_feedback(self, taken_actions, e_obses):
        """Adapt the world model on the newly executed segment + run Kill-Gate diagnostic probes."""
        obs_seq, act_seq = self._extract_adajepa_data(e_obses, taken_actions, self.iter)
        self._obs_buffer.append(obs_seq)
        self._act_buffer.append(act_seq)
        self._segment_scores = self._trim_buffer(
            self._obs_buffer, self._act_buffer, self._segment_scores
        )

        # Physical displacement & distance-to-goal diagnostics (detects Stuck-State Collapse)
        cur_state = np.asarray(e_obses["proprio"][0, -1], dtype=np.float32)
        cur_pos = cur_state[:2]
        disp_norm = float(np.linalg.norm(cur_pos - self._prev_pos)) if self._prev_pos is not None else 0.0
        speed_norm = float(np.linalg.norm(cur_state[2:4])) if cur_state.shape[0] >= 4 else 0.0
        goal_dist_phys = float(np.linalg.norm(cur_pos - self._cur_state_g[:2]))
        self._prev_pos = cur_pos.copy()

        rec = {
            "sample_idx": int(self._sample_idx),
            "step": int(self.iter + 1),
            "success": bool(self.is_success[0]),
            "t_plan_s": float(self.t_plan_s),
            "phys/displacement_norm": disp_norm,
            "phys/speed_norm": speed_norm,
            "phys/goal_dist": goal_dist_phys,
        }
        if self._cur_episode_shift_name is not None:
            rec["shift_regime"] = self._cur_episode_shift_name

        extra_logs = {}
        if (self.iter + 1) % self.adajepa_finetune_every == 0:
            _cuda_sync()
            t0 = time.perf_counter()
            self._segment_scores, pred_loss, step_losses = self._finetune_with_buffer(
                self._obs_buffer, self._act_buffer, self._segment_scores
            )
            _cuda_sync()
            rec["t_adajepa_s"] = float(time.perf_counter() - t0)
            rec["adajepa/pred_loss"] = float(pred_loss)
            self._record_adajepa_losses(self._sample_idx, self.iter + 1, step_losses)
            extra_logs["adajepa/pred_loss"] = float(pred_loss)
            trainer_diag = getattr(self.adajepa_trainer, "last_diag", None)
            if trainer_diag:
                rec.update(trainer_diag)
                extra_logs.update(trainer_diag)

        # Excitation rank & Counterfactual Action-Fan diagnostic probe (post-adaptation!)
        if self.probe_enabled and ((self.iter + 1) % self.probe_every == 0):
            exc_metrics = compute_excitation_metrics(
                self._act_buffer, self.preprocessor, self.evaluator.frameskip
            )
            rec.update(exc_metrics)

            if self.diagnostic_probe is not None and not bool(self.is_success[0]):
                cur_obs = {k: v[:, -1:] for k, v in e_obses.items()}
                # Last executed raw 2D action vector
                last_chunk = rearrange(
                    taken_actions.detach().cpu(), "b t (f d) -> b (t f) d", f=self.evaluator.frameskip
                )
                last_act_2d = self.preprocessor.denormalize_actions(last_chunk)[0, -1].numpy()
                env_step_count = (self.iter + 1) * taken_actions.shape[1] * self.evaluator.frameskip
                t_p0 = time.perf_counter()
                cf_metrics = self.diagnostic_probe.evaluate(
                    env_proxy=self._cur_env_proxy,
                    cur_obs=cur_obs,
                    cur_state=cur_state,
                    obs_g=self._cur_obs_g,
                    state_g=self._cur_state_g,
                    step_count=env_step_count,
                    last_action_2d=last_act_2d,
                )
                rec["t_probe_s"] = float(time.perf_counter() - t_p0)
                rec.update(cf_metrics)
                extra_logs.update(cf_metrics)

        self._records.append(rec)
        return extra_logs or None

    def _extract_adajepa_data(self, e_obses, taken_actions, iter_idx: int):
        fs = self.evaluator.frameskip
        T = taken_actions.shape[1]
        start = iter_idx * T * fs
        obs_chunk = {k: v[:, start : start + T * fs + 1 : fs] for k, v in e_obses.items()}
        return self.preprocessor.transform_obs(obs_chunk), taken_actions.cpu()

    def _trim_buffer(self, obs_buffer, act_buffer, scores):
        if not self.replay_mode or len(obs_buffer) <= self.replay_size:
            return scores
        if self.replay_mode == "recent" or not scores:
            del obs_buffer[: -self.replay_size]
            del act_buffer[: -self.replay_size]
            return scores[-self.replay_size :]
        scores = scores + [float("inf")] * (len(obs_buffer) - len(scores))
        top_idx = sorted(
            sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.replay_size]
        )
        obs_buffer[:] = [obs_buffer[i] for i in top_idx]
        act_buffer[:] = [act_buffer[i] for i in top_idx]
        return [scores[i] for i in top_idx]

    def _finetune_with_buffer(self, obs_buffer, act_buffer, scores):
        merge = self.replay_mode != "hard"
        step_losses = self.adajepa_trainer.finetune(obs_buffer, act_buffer, merge=merge)
        pred_loss = step_losses[-1] if step_losses else 0.0
        if self.replay_mode == "hard":
            scores = self.adajepa_trainer.score_segments(obs_buffer, act_buffer)
        return scores, pred_loss, step_losses

    def _record_adajepa_losses(self, sample_idx, mpc_iter, step_losses):
        for s, loss in enumerate(step_losses):
            self._adajepa_loss_records.append(
                {
                    "sample_idx": int(sample_idx),
                    "mpc_iter": int(mpc_iter),
                    "adajepa_step": int(s + 1),
                    "loss": float(loss),
                }
            )

    def _dump_adajepa_loss_csv(self):
        if not self._adajepa_loss_records or self.log_filename is None:
            return
        path = os.path.join(os.path.dirname(self.log_filename) or ".", "adajepa_losses.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_idx", "mpc_iter", "adajepa_step", "loss"])
            writer.writeheader()
            for rec in self._adajepa_loss_records:
                writer.writerow(rec)

    def _dump_summary_logs(self, records, n_evals):
        if self.log_filename is None or not records:
            return
        success_step = {}
        for rec in records:
            if rec["success"] and rec["sample_idx"] not in success_step:
                success_step[rec["sample_idx"]] = rec["step"]
        for step in sorted({rec["step"] for rec in records}):
            n_success = sum(
                1 for i in range(n_evals) if success_step.get(i, np.inf) <= step
            )
            self.dump_logs({"mpc/success_rate": n_success / n_evals, "step": step})


class _EnvWorkerProxy:
    def __init__(self, parent_env, env_idx: int):
        from env.serial_vector_env import SerialVectorEnv

        if isinstance(parent_env, SerialVectorEnv):
            self._env = parent_env.envs[env_idx]
            self._mode = "serial"
        else:
            self._worker = parent_env.workers[env_idx]
            self._mode = "subproc"

    def rollout(self, seed, init_state, actions):
        if self._mode == "serial":
            obs, state = self._env.rollout(seed[0], init_state[0], actions[0])
        else:
            self._worker.rollout(seed[0], init_state[0], actions[0])
            obs, state = self._worker.recv()
        return {k: v[np.newaxis] for k, v in obs.items()}, state[np.newaxis]

    def eval_state(self, goal_state, cur_state):
        if self._mode == "serial":
            result = self._env.eval_state(goal_state[0], cur_state[0])
        else:
            result = self._worker.eval_state(goal_state[0], cur_state[0])
        return {k: np.expand_dims(np.asarray(v), 0) for k, v in result.items()}

    def prepare(self, seed, init_state):
        if self._mode == "serial":
            obs, state = self._env.prepare(seed[0], init_state[0])
        else:
            self._worker.prepare(seed[0], init_state[0])
            obs, state = self._worker.recv()
        return {k: v[np.newaxis] for k, v in obs.items()}, state[np.newaxis]

    def update_env(self, env_info):
        if self._mode == "serial":
            self._env.update_env(env_info[0])
        else:
            self._worker.update_env(env_info[0])
