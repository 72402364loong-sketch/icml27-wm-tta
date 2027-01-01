"""Kill-Gate diagnostic probes for latent world model TTA:
1. Excitation collapse metrics: effective rank, condition number, cosine concentration of executed buffer.
2. Counterfactual Action-Fan probe: compares adapted WM ranking vs. true simulator physical & latent
   ranking across K=16 full-coverage candidate actions without disturbing the episode trajectory.
3. Displacement & SNR diagnostics: separates Stuck-State Collapse from Active Counterfactual Warping
   and quantifies the 10x mass encoder SNR cliff.
"""

import math
import numpy as np
import torch
from einops import rearrange, repeat
from scipy.stats import spearmanr

from utils import move_to_device


def compute_effective_rank(mat: np.ndarray, eps: float = 1e-12) -> tuple:
    """Compute Roy & Vetterli (2007) effective rank and condition number of a 2D matrix."""
    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return 0.0, float("inf")
    s = np.linalg.svd(mat, compute_uv=False)
    s_sum = float(np.sum(s))
    if s_sum <= eps:
        return 0.0, float("inf")
    p = s / s_sum
    entropy = -float(np.sum(p * np.log(p + eps)))
    erank = float(math.exp(entropy))
    cond = float(s[0] / (s[-1] + 1e-6)) if len(s) > 1 else 1.0
    return erank, cond


def compute_excitation_metrics(act_buffer: list, preprocessor, frameskip: int) -> dict:
    """Quantify excitation rank collapse in the current adaptation action buffer."""
    if not act_buffer:
        return {
            "exc/buffer_chunks": 0,
            "exc/eff_rank_2d": 0.0,
            "exc/cond_2d": 0.0,
            "exc/eff_rank_net2d": 0.0,
            "exc/cos_conc_net2d": 0.0,
            "exc/eff_rank_chunk": 0.0,
            "exc/cos_conc": 0.0,
            "exc/act_norm_mean": 0.0,
        }
    # Concatenate normalized chunks: each entry is (1, T_chunk, frameskip * d_act)
    chunks = torch.cat([a.detach().cpu() for a in act_buffer], dim=1)  # (1, M, F*d)
    chunks_np = chunks[0].numpy()  # (M, F*d)
    erank_chunk, _ = compute_effective_rank(chunks_np)

    # Unnormalize to raw 2D env actions: (M*F, d) and net chunk thrust: (M, d)
    raw_seq = rearrange(chunks, "b t (f d) -> b (t f) d", f=frameskip)
    raw_2d = preprocessor.denormalize_actions(raw_seq)[0].numpy()  # (M*F, 2)
    erank_2d, cond_2d = compute_effective_rank(raw_2d)

    net_2d = raw_2d.reshape(chunks_np.shape[0], frameskip, -1).mean(axis=1)  # (M, 2)
    erank_net2d, _ = compute_effective_rank(net_2d)

    def _mean_cos_conc(vecs: np.ndarray) -> float:
        ns = np.linalg.norm(vecs, axis=-1)
        v = ns > 1e-5
        if np.sum(v) >= 2:
            u = vecs[v] / ns[v, None]
            n_u = u.shape[0]
            return float((np.sum(np.sum(u, axis=0) ** 2) - n_u) / (n_u * (n_u - 1)))
        return 1.0

    norms = np.linalg.norm(raw_2d, axis=-1)
    cos_conc = _mean_cos_conc(raw_2d)
    cos_conc_net2d = _mean_cos_conc(net_2d)

    return {
        "exc/buffer_chunks": int(chunks_np.shape[0]),
        "exc/eff_rank_2d": float(erank_2d),
        "exc/cond_2d": float(min(cond_2d, 1e6)),
        "exc/eff_rank_net2d": float(erank_net2d),
        "exc/cos_conc_net2d": float(cos_conc_net2d),
        "exc/eff_rank_chunk": float(erank_chunk),
        "exc/cos_conc": float(cos_conc),
        "exc/act_norm_mean": float(np.mean(norms)),
    }


def build_counterfactual_action_fan(last_action_2d: np.ndarray = None, n_fan: int = 16) -> np.ndarray:
    """Build a deterministic full-coverage 2D action fan of shape (K, 2) in [-1, 1]^2."""
    angles_8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    ring_full = np.stack([np.cos(angles_8), np.sin(angles_8)], axis=-1)  # 8 directions @ r=1.0
    angles_4 = np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False)
    ring_half = 0.5 * np.stack([np.cos(angles_4), np.sin(angles_4)], axis=-1)  # 4 dirs @ r=0.5
    zero = np.zeros((1, 2), dtype=np.float32)

    base = np.zeros(2, dtype=np.float32) if last_action_2d is None else np.asarray(last_action_2d, dtype=np.float32)
    perturb = np.stack(
        [
            np.clip(base, -1.0, 1.0),
            np.clip(base + np.array([0.25, -0.25], dtype=np.float32), -1.0, 1.0),
            np.clip(-base, -1.0, 1.0),  # opposite direction of executed action!
        ],
        axis=0,
    )
    fan = np.concatenate([ring_full, ring_half, zero, perturb], axis=0).astype(np.float32)
    return fan[:n_fan]


class CounterfactualDiagnosticProbe:
    """Measures Prediction-Planning Paradox and Counterfactual Warping at each MPC replan node."""

    def __init__(
        self,
        wm,
        preprocessor,
        objective_fn,
        frameskip: int = 5,
        n_fan: int = 16,
        horizon_chunks: int = 5,
        render_latent: bool = True,
    ):
        self.wm = wm
        self.preprocessor = preprocessor
        self.objective_fn = objective_fn
        self.frameskip = int(frameskip)
        self.n_fan = int(n_fan)
        self.horizon_chunks = max(1, int(horizon_chunks))
        self.render_latent = bool(render_latent)
        self.device = next(wm.parameters()).device

    @staticmethod
    def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
        if np.std(x) < 1e-10 or np.std(y) < 1e-10:
            return 0.0
        rho, _ = spearmanr(x, y)
        return 0.0 if np.isnan(rho) else float(rho)

    @torch.no_grad()
    def evaluate(
        self,
        env_proxy,
        cur_obs: dict,
        cur_state: np.ndarray,
        obs_g: dict,
        state_g: np.ndarray,
        step_count: int,
        last_action_2d: np.ndarray = None,
    ) -> dict:
        """Run K counterfactual 1-chunk rollouts in both adapted WM and true env (state restored)."""
        raw_env = getattr(env_proxy, "_env", None)
        if raw_env is not None:
            raw_env = getattr(raw_env, "unwrapped", raw_env)
        if raw_env is None or not hasattr(raw_env, "probe_action_fan"):
            return {}

        fan_2d = build_counterfactual_action_fan(last_action_2d=last_action_2d, n_fan=self.n_fan)
        K = fan_2d.shape[0]
        H = self.horizon_chunks
        # Repeat each 2D constant action over H * frameskip env sub-steps -> (K, H*frameskip, 2)
        env_actions = np.repeat(fan_2d[:, None, :], H * self.frameskip, axis=1)

        # 1) Ground-truth simulator counterfactual rollout (zero side-effect on real trajectory)
        true_final_obses, true_final_states = raw_env.probe_action_fan(
            cur_state=cur_state,
            actions_batch=env_actions,
            step_count=step_count,
            render=self.render_latent,
        )

        # 2) Adapted world model counterfactual rollout (1 batched GPU call of size K, H autoregressive steps)
        env_actions_t = torch.from_numpy(env_actions).float()
        norm_actions = self.preprocessor.normalize_actions(env_actions_t)  # (K, H*frameskip, 2)
        wm_actions = rearrange(
            norm_actions, "k (h f) d -> k h (f d)", h=H, f=self.frameskip
        ).to(self.device)  # (K, H, 10)

        trans_obs_0 = move_to_device(self.preprocessor.transform_obs(cur_obs), self.device)
        trans_obs_g = move_to_device(self.preprocessor.transform_obs(obs_g), self.device)
        z_obs_g = self.wm.encode_obs(trans_obs_g)

        cur_obs_rep = {k: repeat(v, "1 ... -> k ...", k=K) for k, v in trans_obs_0.items()}
        z_obs_g_rep = {k: repeat(v, "1 ... -> k ...", k=K) for k, v in z_obs_g.items()}

        pred_z_obses, _ = self.wm.rollout(obs_0=cur_obs_rep, act=wm_actions)
        # Extract predicted terminal frame (index -1) to rank 1-chunk outcomes cleanly
        pred_z_next = {k: v[:, -1:] for k, v in pred_z_obses.items()}
        pred_costs = self.objective_fn(pred_z_next, z_obs_g_rep).detach().cpu().numpy()

        # Physical costs & displacement across counterfactual fan ([:4] for PushObj agent+block, [:2] for PointMaze)
        pos_dim = 4 if cur_state.shape[-1] >= 5 else 2
        true_phys_costs = np.linalg.norm(true_final_states[:, :pos_dim] - state_g[:pos_dim], axis=-1)
        cf_disps = np.linalg.norm(true_final_states[:, :pos_dim] - cur_state[:pos_dim], axis=-1)

        best_pred_idx = int(np.argmin(pred_costs))
        top1_phys_regret = float(true_phys_costs[best_pred_idx] - np.min(true_phys_costs))
        pred_top3 = set(np.argsort(pred_costs)[:3].tolist())
        true_top3 = set(np.argsort(true_phys_costs)[:3].tolist())
        top3_overlap = float(len(pred_top3 & true_top3) / 3.0)

        out = {
            "cf/spearman_phys": self._safe_spearman(pred_costs, true_phys_costs),
            "cf/top1_phys_regret": top1_phys_regret,
            "cf/top3_overlap": top3_overlap,
            "cf/phys_disp_mean": float(np.mean(cf_disps)),
            "cf/phys_disp_max": float(np.max(cf_disps)),
            "cf/pred_cost_std": float(np.std(pred_costs)),
        }

        # 3) Ground-truth latent counterfactual cost & out-of-cone MSE (isolates predictor warping!)
        if self.render_latent and "visual" in true_final_obses:
            true_obs_batch = {
                "visual": true_final_obses["visual"][:, None],  # (K, 1, H, W, C)
                "proprio": true_final_obses["proprio"][:, None],  # (K, 1, D_p)
            }
            trans_true_next = move_to_device(self.preprocessor.transform_obs(true_obs_batch), self.device)
            true_z_next = self.wm.encode_obs(trans_true_next)
            true_latent_costs = self.objective_fn(true_z_next, z_obs_g_rep).detach().cpu().numpy()

            # Per-candidate 1-step visual latent MSE across all K counterfactual actions
            vis_mse_per_k = (
                (pred_z_next["visual"] - true_z_next["visual"])
                .pow(2)
                .mean(dim=tuple(range(1, pred_z_next["visual"].ndim)))
                .detach()
                .cpu()
                .numpy()
            )
            prop_mse_per_k = (
                (pred_z_next["proprio"] - true_z_next["proprio"])
                .pow(2)
                .mean(dim=tuple(range(1, pred_z_next["proprio"].ndim)))
                .detach()
                .cpu()
                .numpy()
            )

            out["cf/spearman_latent"] = self._safe_spearman(pred_costs, true_latent_costs)
            out["cf/true_latent_cost_std"] = float(np.std(true_latent_costs))
            out["cf/mse_vis_all"] = float(np.mean(vis_mse_per_k))
            out["cf/mse_prop_all"] = float(np.mean(prop_mse_per_k))

            # Out-of-cone MSE: actions with cosine similarity < 0.2 relative to last executed action
            if last_action_2d is not None and np.linalg.norm(last_action_2d) > 1e-5:
                u_last = last_action_2d / np.linalg.norm(last_action_2d)
                fan_norms = np.linalg.norm(fan_2d, axis=-1)
                cos_sim = np.where(fan_norms > 1e-5, (fan_2d @ u_last) / np.maximum(fan_norms, 1e-8), 0.0)
                far_mask = (fan_norms > 0.25) & (cos_sim < 0.2)
                near_mask = (fan_norms > 0.25) & (cos_sim >= 0.7)
                if np.any(far_mask):
                    out["cf/mse_vis_out_of_cone"] = float(np.mean(vis_mse_per_k[far_mask]))
                if np.any(near_mask):
                    out["cf/mse_vis_in_cone"] = float(np.mean(vis_mse_per_k[near_mask]))
        return out
