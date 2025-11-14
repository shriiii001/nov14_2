import argparse
import os
os.environ["SB3_TECHNICAL_GYM_COMPAT"] = "true"

import numpy as np
import torch
import time

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

# BVRGym imports (must run script from root of repo)
from jsb_gym.environmets import evasive, bvrdog
from jsb_gym.environmets.config import (
    BVRGym_PPO1,
    BVRGym_PPO2,
    BVRGym_PPODog
)
from jsb_gym.TAU.config import (
    aim_evs_BVRGym, f16_evs_BVRGym,
    aim_dog_BVRGym, f16_dog_BVRGym
)


# ============================================================
#  GYM WRAPPER FOR BVRGYM
# ============================================================
class BVRGymWrapper(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, scenario: str, cfg: dict):
        super().__init__()
        self.scenario = scenario
        self.cfg = cfg

        # -------- Load the correct BVR environment --------
        if scenario == "ppo1":
            self.raw_env = evasive.Evasive(
                BVRGym_PPO1, cfg, aim_evs_BVRGym, f16_evs_BVRGym
            )
        elif scenario == "ppo2":
            self.raw_env = evasive.Evasive(
                BVRGym_PPO2, cfg, aim_evs_BVRGym, f16_evs_BVRGym
            )
        elif scenario == "dog":
            self.raw_env = bvrdog.BVRDog(
                BVRGym_PPODog, cfg, aim_dog_BVRGym, f16_dog_BVRGym
            )
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        # ==================================================
        # FIXED ACTION SPACE (3 continuous controls)
        # heading, altitude, throttle
        # ==================================================
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # ==================================================
        # Build observation space based on a sample reset
        # ==================================================
        sample = self._extract_obs(self._raw_reset())
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=sample.shape, dtype=np.float32
        )

    # -----------------------------------------------
    # Reset helper
    # -----------------------------------------------
    def _raw_reset(self):
        try:
            if self.scenario in ["ppo1", "ppo2"]:
                raw = self.raw_env.reset(True, True)
            else:
                raw = self.raw_env.reset()
        except TypeError:
            raw = self.raw_env.reset()
        return raw

    # -----------------------------------------------
    # Convert raw state to flat observation vector
    # -----------------------------------------------
    def _extract_obs(self, raw_state):
        # raw_state is dict for evasive (ppo1/ppo2)
        if isinstance(raw_state, dict):
            if self.scenario == "ppo1":
                s = raw_state["aim1"]
                return np.array(s, dtype=np.float32).flatten()

            elif self.scenario == "ppo2":
                a1 = raw_state["aim1"]
                a2 = raw_state["aim2"]
                return np.concatenate(
                    [np.array(a1).flatten(), np.array(a2).flatten()]
                ).astype(np.float32)

        # if already vector
        return np.array(raw_state, dtype=np.float32).flatten()

    # -----------------------------------------------
    # Gym API: reset()
    # -----------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        raw = self._raw_reset()
        obs = self._extract_obs(raw)
        return obs, {}

    # -----------------------------------------------
    # Gym API: step()
    # -----------------------------------------------
    def step(self, action):
        try:
            if self.scenario in ["ppo1", "ppo2"]:
                raw, reward, done, info = self.raw_env.step(action, action_type=0)
            else:
                raw, reward, done, info = self.raw_env.step(
                    action, action_type=0,
                    blue_armed=True, red_armed=True
                )
        except TypeError:
            raw, reward, done, info = self.raw_env.step(action)

        obs = self._extract_obs(raw)
        terminated = bool(done)
        truncated = False

        return obs, float(reward), terminated, truncated, info


# ============================================================
#  VECTOR ENV MAKER
# ============================================================
def make_env(scenario, cfg):
    def _init():
        return BVRGymWrapper(scenario, cfg)
    return _init


# ============================================================
#  ARGUMENT PARSER
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["ppo1", "ppo2", "dog"], default="ppo1")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=200_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--save-dir", type=str, default="./logs")
    p.add_argument("--tensorboard", type=str, default="./tensorboard")
    return p.parse_args()


# ============================================================
#  MAIN TRAINING
# ============================================================
def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Arguments expected by BVR envs
    cfg = {
        "track": "train",
        "vizualize": False,
        "head": 1.0,
        "alt": 0.2,
        "thr": 1.0,
        "seed": args.seed
    }

    # Create vectorized environment
    envs = [make_env(args.scenario, cfg) for _ in range(args.n_envs)]
    vec_env = DummyVecEnv(envs)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False)

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    vec_env.seed(args.seed)

    # PPO policy structure
    policy_kwargs = dict(net_arch=[dict(pi=[256, 256], vf=[256, 256])])

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        tensorboard_log=args.tensorboard,
        seed=args.seed,
        learning_rate=3e-4,
        n_steps=2048 // args.n_envs,
        batch_size=64,
        ent_coef=0.0,
        policy_kwargs=policy_kwargs
    )

    # Save checkpoints
    checkpoint = CheckpointCallback(
        save_freq=50_000 // args.n_envs,
        save_path=args.save_dir,
        name_prefix=f"{args.scenario}"
    )

    print("\n🚀 Training started...\n")
    start = time.time()

    model.learn(total_timesteps=args.total_timesteps, callback=checkpoint)

    duration = time.time() - start
    print(f"\n✅ Training complete in {duration:.1f}s")

    # Save final model
    model.save(os.path.join(args.save_dir, f"{args.scenario}_final"))
    vec_env.save(os.path.join(args.save_dir, f"{args.scenario}_vecnorm.pkl"))

    print(f"\n📁 Model saved in {args.save_dir}")


if __name__ == "__main__":
    main()
