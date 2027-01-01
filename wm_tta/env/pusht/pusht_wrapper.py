import os
import numpy as np
import gym
from env.pusht.pusht_env import PushTEnv
from utils import aggregate_dct

class PushTWrapper(PushTEnv):
    def __init__(
            self,
            with_velocity=True,
            with_target=True,
            color="LightSlateGray",
            agent_color="RoyalBlue",
            goal_color=None,
            const_force_x=0.0,
            const_force_y=0.0,
            action_rot_deg=0.0,
            space_damping=None,
            damping=None,
        ):
        super().__init__(
            with_velocity=with_velocity,
            with_target=with_target,
            color=color,
            agent_color=agent_color,
            goal_color=goal_color,
            damping=damping,
            const_force_x=const_force_x,
            const_force_y=const_force_y,
            action_rot_deg=action_rot_deg,
            space_damping=space_damping,
        )
        self.action_dim = self.action_space.shape[0]
    
    def sample_random_init_goal_states(self, seed):
        """
        Return two random states: one as the initial state and one as the goal state.
        """
        rs = np.random.RandomState(seed)
        
        def generate_state():
            if self.with_velocity:
                return np.array(
                    [
                        rs.randint(50, 450),
                        rs.randint(50, 450),
                        rs.randint(100, 400),
                        rs.randint(100, 400),
                        rs.randn() * 2 * np.pi - np.pi,
                        0,
                        0,  # agent velocities default 0
                    ]
                )
            else:
                return np.array(
                    [
                        rs.randint(50, 450),
                        rs.randint(50, 450),
                        rs.randint(100, 400),
                        rs.randint(100, 400),
                        rs.randn() * 2 * np.pi - np.pi,
                    ]
                )
        
        init_state = generate_state()
        goal_state = generate_state()
        
        return init_state, goal_state
    
    def update_env(self, env_info):
        if 'shape' in env_info:
            self.shape = env_info['shape']
        if 'color' in env_info:
            self.color = env_info['color']
        if 'agent_color' in env_info:
            self.agent_color = env_info['agent_color']
        if 'goal_color' in env_info:
            self.goal_color_override = env_info['goal_color']
    
    def eval_state(self, goal_state, cur_state):
        """
        Return True if the goal is reached
        [agent_x, agent_y, T_x, T_y, angle, agent_vx, agent_vy]
        """
        # if position difference is < 20, and angle difference < np.pi/9, then success
        pos_diff = np.linalg.norm(goal_state[:4] - cur_state[:4])
        # Shortest arc between the angles, normalizing the difference to [-pi, pi)
        # first. Only random goals need this: sample_random_init_goal_states draws
        # unwrapped angles (randn()*2pi - pi), and the bare min(d, 2pi - d)
        # previously went negative for d > 2pi, making the orientation check
        # vacuously true. Dataset goals store wrapped angles, so dset-goal
        # evaluations were never affected.
        angle_diff = np.abs((goal_state[4] - cur_state[4] + np.pi) % (2 * np.pi) - np.pi)
        success = pos_diff < 20 and angle_diff < np.pi / 9
        state_dist = np.linalg.norm(goal_state - cur_state)
        return {
            'success': success,
            'state_dist': state_dist,
        }

    def prepare(self, seed, init_state):
        """
        Reset with controlled init_state
        obs: (H W C)
        state: (state_dim)
        """
        self.seed(seed)
        self.reset_to_state = init_state
        obs, state = self.reset()
        return obs, state

    def step_multiple(self, actions):
        """
        infos: dict, each key has shape (T, ...)
        """
        obses = []
        rewards = []
        dones = []
        infos = []
        for action in actions:
            o, r, d, info = self.step(action)
            obses.append(o)
            rewards.append(r)
            dones.append(d)
            infos.append(info)
        obses = aggregate_dct(obses)
        rewards = np.stack(rewards)
        dones = np.stack(dones)
        infos = aggregate_dct(infos)
        return obses, rewards, dones, infos

    def probe_action_fan(self, cur_state, actions_batch, step_count=0, render=True):
        """Roll out K counterfactual action sequences from cur_state without disturbing real episode state."""
        saved_agent_pos = tuple(self.agent.position)
        saved_agent_vel = tuple(self.agent.velocity)
        saved_block_pos = tuple(self.block.position)
        saved_block_ang = float(self.block.angle)
        saved_block_vel = tuple(self.block.velocity)
        saved_block_angvel = float(self.block.angular_velocity)
        saved_cov = list(self.coverage_arr)
        saved_latest_act = None if self.latest_action is None else np.array(self.latest_action, copy=True)

        final_visuals, final_proprios, final_states = [], [], []
        try:
            for seq in actions_batch:
                self.agent.position = saved_agent_pos
                self.agent.velocity = saved_agent_vel
                self.block.angle = saved_block_ang
                self.block.position = saved_block_pos
                self.block.velocity = saved_block_vel
                self.block.angular_velocity = saved_block_angvel
                self.coverage_arr = list(saved_cov)
                obs, info = None, None
                for a in seq:
                    obs, _, _, info = self.step(a)
                final_states.append(info["state"].copy())
                final_proprios.append(obs["proprio"].copy())
                if render:
                    final_visuals.append(obs["visual"].copy())
        finally:
            self.agent.position = saved_agent_pos
            self.agent.velocity = saved_agent_vel
            self.block.angle = saved_block_ang
            self.block.position = saved_block_pos
            self.block.velocity = saved_block_vel
            self.block.angular_velocity = saved_block_angvel
            self.coverage_arr = saved_cov
            self.latest_action = saved_latest_act

        obses = {"proprio": np.stack(final_proprios, axis=0)}
        if render and final_visuals:
            obses["visual"] = np.stack(final_visuals, axis=0)
        return obses, np.stack(final_states, axis=0)

    def rollout(self, seed, init_state, actions):
        """
        only returns np arrays of observations and states
        seed: int
        init_state: (state_dim, )
        actions: (T, action_dim)
        obses: dict (T, H, W, C)
        states: (T, D)
        """
        obs, state = self.prepare(seed, init_state)
        obses, rewards, dones, infos = self.step_multiple(actions)
        for k in obses.keys():
            obses[k] = np.vstack([np.expand_dims(obs[k], 0), obses[k]])
        states = np.vstack([np.expand_dims(state, 0), infos["state"]])
        states = np.stack(states)
        return obses, states
