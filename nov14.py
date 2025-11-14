#!/usr/bin/env python3
"""
bvrgym_train_rl.py

Robust training script for BVRGym using Stable-Baselines3 PPO with:
 - TensorBoard logging
 - Success-rate metric
 - Win/Loss counters
 - Missile-hit / evade statistics
 - Gymnasium-compatible wrapper (returns gymnasium 5-tuple)
 - Action sanitization and safe observation space detection

Usage:
    python bvrgym_train_rl.py --scenario ppo1 --total-timesteps 200000 --n-envs 4
"""

import argparse
import os
import time
from typing import Any, Dict, Tuple, List

import numpy as np
import torch

# Prefer gymnasium
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

# Import BVRGym environments/configs (assumes script run from repo root)
# Adjust imports/names if your repo layout differs
from jsb_gym.environmets import evasive, bvrdog
from jsb_gym.environmets.config import BVRGym_PPO1, BVRGym_PPO2, BVRGym_PPODog
from jsb_gym.TAU.config import aim_evs_BVRGym, f16_evs_BVRGym, aim_dog_BVRGym, f16_dog_BVRGym


#
# ----- Helper: safe array validator for action values -----
#
def sanitize_action_array(action: np.ndarray, action_space: spaces.Box) -> np.ndarray:
    """
    Ensure action is finite and in action_space bounds. Replace NaN/inf with 0 and clip.
    """
    a = np.array(action, dtype=np.float32).copy()
    # Replace non-finite entries with 0
    nonfinite = ~np.isfinite(a)
    if np.any(nonfinite):
        a[nonfinite] = 0.0
    # Clip to action space if Box
    if isinstance(action_space, spaces.Box):
        a = np.clip(a, action_space.low.astype(np.float32), action_space.high.astype(np.float32))
    return a


#
# ----- Gym wrapper around repository envs (returns gymnasium API: obs, reward, terminated, truncated, info) -----
#
class BVRGymGymWrapper(gym.Env):
    """
    Wraps BVRGym repo environments and provides a stable gymnasium-compatible API.
    Observations are flattened float32 numpy arrays.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, scenario: str, repo_args: Dict[str, Any]):
        super().__init__()
        self.scenario = scenario
        self.repo_args = repo_args

        # instantiate the underlying raw environment
        if scenario == 'ppo1':
            self._raw_env = evasive.Evasive(BVRGym_PPO1, repo_args, aim_evs_BVRGym, f16_evs_BVRGym)
        elif scenario == 'ppo2':
            self._raw_env = evasive.Evasive(BVRGym_PPO2, repo_args, aim_evs_BVRGym, f16_evs_BVRGym)
        elif scenario == 'dog':
            self._raw_env = bvrdog.BVRDog(BVRGym_PPODog, repo_args, aim_dog_BVRGym, f16_dog_BVRGym)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        # Determine action_space: attempt to read from raw env; otherwise default to 3-dim continuous
        try:
            raw_as = getattr(self._raw_env, "action_space", None)
            if raw_as is not None and isinstance(raw_as, spaces.Space):
                self.action_space = raw_as
            else:
                # default fallback
                self.action_space = spaces.Box(low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
                                               high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                                               dtype=np.float32)
        except Exception:
            self.action_space = spaces.Box(low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
                                           high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                                           dtype=np.float32)

        # Build observation space by sampling a reset once
        sample_obs = self._sample_state()
        # if sample is empty, use a conservative Box
        if sample_obs is None or sample_obs.size == 0:
            # fallback to a 64-dim vector
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(64,), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=sample_obs.shape, dtype=np.float32)

    def _sample_state(self) -> np.ndarray:
        # produce a sample observation without randomizing seeds where possible
        try:
            if self.scenario in ['ppo1', 'ppo2']:
                raw = self._raw_env.reset(True, True)
            else:
                raw = self._raw_env.reset()
        except TypeError:
            raw = self._raw_env.reset()
        return self._extract_state(raw)

    def _extract_state(self, raw_state) -> np.ndarray:
        """Normalizes various raw_state formats into a 1D float32 numpy array."""
        if isinstance(raw_state, dict):
            # common keys we've seen: 'aim1', 'aim_1', 'aim2', 'aim_2' or sometimes arrays directly
            if self.scenario == 'ppo1':
                s = raw_state.get('aim1', raw_state.get('aim_1', None))
                if isinstance(s, (list, tuple)) and len(s) == 1:
                    s = s[0]
                return np.asarray(s, dtype=np.float32).flatten()
            elif self.scenario == 'ppo2':
                a1 = raw_state.get('aim1', raw_state.get('aim_1', None))
                a2 = raw_state.get('aim2', raw_state.get('aim_2', None))
                if isinstance(a1, (list, tuple)) and len(a1) == 1:
                    a1 = a1[0]
                if isinstance(a2, (list, tuple)) and len(a2) == 1:
                    a2 = a2[0]
                # if either is None, fall back to concatenating what's present
                arrs = []
                if a1 is not None:
                    arrs.append(np.asarray(a1, dtype=np.float32).flatten())
                if a2 is not None:
                    arrs.append(np.asarray(a2, dtype=np.float32).flatten())
                if len(arrs) == 0:
                    return np.zeros((64,), dtype=np.float32)
                return np.concatenate(arrs)
        else:
            s = raw_state
            if isinstance(s, (list, tuple)) and len(s) == 1:
                s = s[0]
            return np.asarray(s, dtype=np.float32).flatten()

    #
    # Gymnasium API: reset -> (obs, info)
    #
    def reset(self, *, seed: int = None, return_info: bool = True, options: dict = None) -> Tuple[np.ndarray, Dict]:
        try:
            if self.scenario in ['ppo1', 'ppo2']:
                raw = self._raw_env.reset(True, True)
            else:
                raw = self._raw_env.reset()
        except TypeError:
            raw = self._raw_env.reset()
        obs = self._extract_state(raw)
        info = {}
        return obs, info

    #
    # Gymnasium API: step -> (obs, reward, terminated, truncated, info)
    #
    def step(self, action):
        # sanitize action first
        action = sanitize_action_array(np.asarray(action, dtype=np.float32), self.action_space)

        info = {}
        terminated = False
        truncated = False
        reward = 0.0

        try:
            if self.scenario in ['ppo1', 'ppo2']:
                state_block, reward, done, info = self._raw_env.step(action, action_type=0)
            else:
                state_block, reward, done, info = self._raw_env.step(
                    action, action_type=0, blue_armed=True, red_armed=True
                )
        except TypeError:
            try:
                state_block, reward, done, info = self._raw_env.step(action)
            except Exception:
                out = self._raw_env.step(action)
                if isinstance(out, tuple) and len(out) == 4:
                    state_block, reward, done, info = out
                elif isinstance(out, tuple) and len(out) == 2:
                    state_block, info = out
                    reward = 0.0
                    done = False
                else:
                    state_block = out
                    reward = 0.0
                    done = False
                    info = {}

        # ---- FIX: ensure info is always a dict ----
        if info is None:
            info = {}

        obs = self._extract_state(state_block)

        terminated = bool(done)
        truncated = bool(info.get("TimeLimit.truncated", False))

        return obs, float(reward), terminated, truncated, info

    def render(self, mode='human'):
        if hasattr(self._raw_env, 'render'):
            return self._raw_env.render(mode)
        return None


#
# ----- Callback to collect metrics and log to TensorBoard -----
#
class MetricsCallback(BaseCallback):
    """
    Collects per-episode metrics from infos and logs:
      - average reward (from 'episode' info if available)
      - success rate (defined by reward threshold or 'success' key in info)
      - win/loss counters (looking for 'win'/'loss' booleans or 'result' strings)
      - missile_hit / evaded counters (looking for keys: 'missile_hit','evaded','hit','evaded_target')
    """

    def __init__(self, verbose=1, success_reward_threshold: float = None):
        super().__init__(verbose)
        self.success_reward_threshold = success_reward_threshold
        self.episode_count = 0
        self.total_rewards: List[float] = []
        self.total_lengths: List[int] = []
        self.win_count = 0
        self.loss_count = 0
        self.missile_hits = 0
        self.evades = 0

    def _on_training_start(self) -> None:
        # make sure TensorBoard logger is available
        if self.logger is None:
            if self.model is not None:
                self.logger = self.model.logger

    def _on_step(self) -> bool:
        # self.locals contains 'infos' when used during collect_rollouts in SB3
        infos = self.locals.get("infos")
        # If infos present, iterate and extract episode results
        if infos is not None:
            for info in infos:
                if not isinstance(info, dict):
                    continue
                # If the env uses Monitor wrapper, episode results available in info['episode']
                ep = info.get("episode")
                if ep:
                    r = float(ep.get("r", 0.0))
                    l = int(ep.get("l", 0))
                    self.total_rewards.append(r)
                    self.total_lengths.append(l)
                    self.episode_count += 1
                    # success detection
                    if self.success_reward_threshold is not None and r >= self.success_reward_threshold:
                        self.win_count += 1
                    # fallback check for boolean flags in info
                # direct boolean flags in info
                if info.get("win") is True or info.get("success") is True:
                    self.win_count += 1
                    self.episode_count += 1 if "episode" not in info else 0
                if info.get("loss") is True:
                    self.loss_count += 1
                    self.episode_count += 1 if "episode" not in info else 0
                # missile events — try a few common keys
                if info.get("missile_hit") is True or info.get("hit") is True:
                    self.missile_hits += 1
                if info.get("evaded") is True or info.get("evade") is True:
                    self.evades += 1
        return True

    def _on_rollout_end(self) -> None:
        # At the end of each rollout, log aggregated metrics to TensorBoard (via SB3 logger)
        if len(self.total_rewards) > 0:
            avg_reward = float(np.mean(self.total_rewards[-50:]))  # moving window
            avg_len = float(np.mean(self.total_lengths[-50:])) if len(self.total_lengths) > 0 else 0.0
            self.logger.record("metrics/avg_reward", avg_reward)
            self.logger.record("metrics/avg_ep_length", avg_len)
        # overall counts (since training started)
        self.logger.record("metrics/episodes", self.episode_count)
        self.logger.record("metrics/wins", self.win_count)
        self.logger.record("metrics/losses", self.loss_count)
        self.logger.record("metrics/missile_hits", self.missile_hits)
        self.logger.record("metrics/evades", self.evades)
        # flush to TB
        self.logger.dump(step=self.num_timesteps)

    def _on_training_end(self) -> None:
        # print summary
        if self.verbose > 0:
            print("=== MetricsCallback summary ===")
            print(f"Episodes observed: {self.episode_count}")
            print(f"Wins: {self.win_count}, Losses: {self.loss_count}")
            print(f"Missile hits: {self.missile_hits}, Evades: {self.evades}")
            if len(self.total_rewards) > 0:
                print(f"Avg reward (last {min(50, len(self.total_rewards))}): {np.mean(self.total_rewards[-50:]):.3f}")


#
# ----- Utilities to build environments ----- 
#
def make_env_fn(scenario: str, repo_args: Dict[str, Any]):
    def _init():
        env = BVRGymGymWrapper(scenario, repo_args)
        # Wrap with Monitor-like vec wrapper: VecMonitor expects the underlying env to be Gym/Gymnasium
        return env
    return _init


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['ppo1', 'ppo2', 'dog'], default='ppo1')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--total-timesteps', type=int, default=200_000)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--save-dir', type=str, default='./logs')
    parser.add_argument('--save-every', type=int, default=50_000)
    parser.add_argument('--tensorboard-log', type=str, default='./tensorboard')
    parser.add_argument('--success-reward-threshold', type=float, default=None,
                        help="If provided, episodes with total reward >= threshold are counted as successes/wins")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # repo args passed to your BVR gym constructors
    repo_args = {
        'track': 'train',
        'vizualize': False,
        'head': 1.0,
        'alt': 0.2,
        'thr': 1.0,
        'seed': args.seed,
    }

    # Create multiple envs
    env_fns = [make_env_fn(args.scenario, repo_args) for _ in range(max(1, args.n_envs))]
    vec_env = DummyVecEnv(env_fns)

    # Add a monitor wrapper to collect per-episode stats (VecMonitor works on vectorized envs)
    # VecMonitor stores 'episode' info dicts so callbacks can use them.
    vec_env = VecMonitor(venv=vec_env)

    # Normalize obs but NOT rewards by default (you can change)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False)

    # Seeds
    vec_env.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Policy architecture: SB3 expects net_arch to be dict(pi=..., vf=...)
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))

    # Build PPO agent
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        verbose=1,
        tensorboard_log=args.tensorboard_log,
        seed=args.seed,
        policy_kwargs=policy_kwargs,
        n_steps=max(256, 2048 // max(1, args.n_envs)),  # keep n_steps sensible
        batch_size=64,
        ent_coef=0.0,
        learning_rate=3e-4,
    )

    # Callbacks: checkpoint + metrics
    checkpoint_cb = CheckpointCallback(save_freq=max(1, args.save_every // max(1, args.n_envs)),
                                       save_path=args.save_dir,
                                       name_prefix=f"{args.scenario}_ckpt")

    metrics_cb = MetricsCallback(verbose=1, success_reward_threshold=args.success_reward_threshold)

    # Start training
    print("🚀 Training started...")
    start = time.time()
    model.learn(total_timesteps=int(args.total_timesteps), callback=[checkpoint_cb, metrics_cb])
    elapsed = time.time() - start

    # Save final model and VecNormalize object
    model.save(os.path.join(args.save_dir, f"{args.scenario}_final"))
    vec_env.save(os.path.join(args.save_dir, f"{args.scenario}_vecnormalize.pkl"))

    print(f"Training finished in {elapsed:.1f}s. Model saved to {args.save_dir}")


if __name__ == '__main__':
    main()
