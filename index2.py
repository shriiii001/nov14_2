# import argparse, time , nltk
# from jsb_gym.TAU.config import aim_dog_BVRGym
# from jsb_gym.environmets import evasive, bvrdog
# import numpy as np
# from enum import Enum
# from tqdm import tqdm
# from torch.utils.tensorboard import SummaryWriter
# import torch
# import random, os

# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('punkt_tab')

# class Maneuvers(Enum):
#     Evasive = 0
#     Crank = 1

# def fig1(args):
#     # plot figure in the article 
#     # Import the configuration file for the environment 
#     # Import Tactical units config files
#     from jsb_gym.environmets.config import BVRGym_fig1
#     from jsb_gym.TAU.config import aim_evs_BVRGym
#     from jsb_gym.TAU.config import f16_evs_BVRGym
#     from jsb_gym.utils.tb_logs import Env_logs
#     BVRGym_fig1.logs['log_path'] = os.getcwd() + '/jsb_gym/logs/BVRGym'
#     BVRGym_fig1.logs['save_to'] = os.getcwd() + '/jsb_gym/plots/BVRGym'

#     env = evasive.Evasive(BVRGym_fig1, args, aim_evs_BVRGym, f16_evs_BVRGym)
    
#     logs = Env_logs(BVRGym_fig1)
#     # Actions 
#     # Choose heading , altitude and thrust 
#     # action[0]: heading [-1, 1]
#     # action[1]: altitude [-1, 1]
#     # action[2]: thrust [-1, 1]

#     action = np.zeros(3) 
#     Eps = int(2)
#     maneuver = Maneuvers.Evasive

#     for i_episode in tqdm(range(1, Eps)):
#         # state block contains states with respect to each missile 
#         state_block = env.reset(rand_state_f16 = False, rand_state_aim = False)
#         # get the state with respect tp aim1 missile 
#         state = state_block['aim1']
#         # initiate some initail parameters 
#         done = False
#         time_step = 0
#         action[0] = args['head']
#         action[1] = args['alt']
#         action[2] = args['thr']
        
#         # run the simulation 
#         while not done:
#             state_block, reward, done, _ = env.step(action, action_type= maneuver.value)
#             state = state_block['aim1']
#             logs.record(env)            
#             time_step +=1  

#     # Plot the results 
#     # for the BVR gym         
#     from jsb_gym.utils.tb_plots import Env_plots
    
#     ap = Env_plots(BVRGym_fig1)
#     ap.plot_f16()
#     ap.plot_missile()
#     ap.plot_env()

# def train_BVRGym_PPO1(args):
#     # import configuration files for the PPO 
#     from jsb_gym.RL.config.ppo_evs_PPO1 import conf_ppo
#     from jsb_gym.RL.ppo import Memory, PPO
#     # import conf files for the environment, and tachtical units 
#     from jsb_gym.environmets.config import BVRGym_PPO1
#     from jsb_gym.TAU.config import aim_evs_BVRGym
#     from jsb_gym.TAU.config import f16_evs_BVRGym

#     # create the environment 
#     env = evasive.Evasive(BVRGym_PPO1, args, aim_evs_BVRGym, f16_evs_BVRGym)
    
#     writer = SummaryWriter('runs/' + args['track'] +str('_') +str(args['seed']))
#     maneuver = Maneuvers.Evasive

#     # some inital values for PPO     
#     memory = Memory()
#     state_dim = env.observation_space
#     action_dim = env.action_space.shape[1]
#     ppo = PPO(state_dim, action_dim, conf_ppo)
    
#     time_step = 0

#     for i_episode in tqdm(range(1, conf_ppo['max_episodes']+1)):
#         running_reward = 0.0
#         # env.reset(True. True) -> set f16 at random state and missile at random state 
#         state_block = env.reset(True, True)
#         state = state_block['aim1']
#         done = False
#         action = np.zeros(3) 
#         # max thrust 
#         # evasive manuevers usualy are performend with active afterburner
#         action[2] = 1
#         while not done:
#             # action inputs from PPO 
#             # heading [-1, 1] altitude [-1, 1] thrust [-1, 1]
#             act = ppo.select_action(state, memory)
#             action[0] = act[0]
#             action[1] = act[1]
#             # use simulation time 
#             t1 = env.f16.get_sim_time_sec()
#             # get the next state after action 
#             state_block, reward, done, _ = env.step(action, action_type= maneuver.value)
#             state = state_block['aim1']

#             # store rewards 
#             memory.rewards.append(reward)
#             memory.is_terminals.append(done)

#             time_step +=1            
#             if time_step % conf_ppo['update_timestep'] == 0:
#                 ppo.update(memory)
#                 memory.clear_memory()
#                 time_step = 0
#             running_reward += reward
                        
#         writer.add_scalar("Reward", reward, i_episode)
#         writer.add_scalar("F16 dead", env.reward_f16_dead, i_episode)
#         writer.add_scalar("AIM ground", env.reward_aim_hit_ground, i_episode)
#         writer.add_scalar("F16 ground", env.reward_f16_hit_ground, i_episode)
#         writer.add_scalar("Lost all", env.reward_all_lost, i_episode)
#         writer.add_scalar("Max time", env.reward_max_time, i_episode)
#         writer.add_scalar("loss_mse", ppo.loss_a, i_episode)
#         writer.add_scalar("loss_adv_max", ppo.loss_max, i_episode)
#         writer.add_scalar("loss_adv_min", ppo.loss_min, i_episode)
    
#     # save model after training 
#     torch.save(ppo.policy.state_dict(), 'jsb_gym/logs/trainM1.pth')

# def train_BVRGym_PPO2(args):
#     # import configuration files for the PPO 
#     from jsb_gym.RL.config.ppo_evs_PPO2 import conf_ppo
#     from jsb_gym.RL.ppo import Memory, PPO
#     # import conf files for the environment, and tachtical units
#     from jsb_gym.environmets.config import BVRGym_PPO2
#     from jsb_gym.TAU.config import aim_evs_BVRGym
#     from jsb_gym.TAU.config import f16_evs_BVRGym

#     # create the environment 
#     env = evasive.Evasive(BVRGym_PPO2, args, aim_evs_BVRGym, f16_evs_BVRGym)
 
#     writer = SummaryWriter('runs/' + args['track'] +str('_') +str(args['seed']))
    
#     maneuver = Maneuvers.Evasive   
#     memory = Memory()
#     state_dim = env.observation_space
#     action_dim = env.action_space.shape[1]
#     ppo = PPO(state_dim*2, action_dim, conf_ppo)
    
#     time_step = 0
#     t1 = time.time()

#     for i_episode in tqdm(range(1, conf_ppo['max_episodes']+1)):
#         running_reward = 0.0
#         # random initial position for f16 and missile 
#         state_block = env.reset(True, True)
#         # merge states from aim1 and aim2 into a single array
#         state = np.concatenate((state_block['aim1'][0], state_block['aim2'][0]))
#         done = False
#         action = np.zeros(3) 
#         # max thrust 
#         action[2] = 1
#         while not done:
#             # action[0]: heading [-1, 1]
#             # action[1]: altitude [-1, 1]
#             # action[2]: thrust [-1, 1]

#             act = ppo.select_action(state, memory)
#             action[0] = act[0]
#             action[1] = act[1]
#             # integrate envirnment 
#             state_block, reward, done, _ = env.step(action, action_type= maneuver.value)
#             state = np.concatenate((state_block['aim1'], state_block['aim2']))

#             memory.rewards.append(reward)
#             memory.is_terminals.append(done)

#             time_step +=1            
#             if time_step % conf_ppo['update_timestep'] == 0:
#                 ppo.update(memory)
#                 memory.clear_memory()
#                 time_step = 0
#             running_reward += reward
                        
#         writer.add_scalar("Reward", reward, i_episode)
#         writer.add_scalar("F16 dead", env.reward_f16_dead, i_episode)
#         writer.add_scalar("AIM ground", env.reward_aim_hit_ground, i_episode)
#         writer.add_scalar("F16 ground", env.reward_f16_hit_ground, i_episode)
#         writer.add_scalar("Lost all", env.reward_all_lost, i_episode)
#         writer.add_scalar("Max time", env.reward_max_time, i_episode)
#         writer.add_scalar("loss_mse", ppo.loss_a, i_episode)
#         writer.add_scalar("loss_adv_max", ppo.loss_max, i_episode)
#         writer.add_scalar("loss_adv_min", ppo.loss_min, i_episode)

#     torch.save(ppo.policy.state_dict(), 'jsb_gym/logs/trainM2.pth')

# def train_BVRDog(args):
#     # import configuration files for the PPO 
#     from jsb_gym.RL.config.ppo_evs_PPO_BVRDog import conf_ppo
#     from jsb_gym.RL.ppo import Memory, PPO
#     # import conf files for the environment, and tachtical units
#     from jsb_gym.environmets.config import BVRGym_PPODog
#     from jsb_gym.TAU.config import f16_dog_BVRGym, aim_dog_BVRGym
#     from jsb_gym.utils.tb_logs import Dog_logs

#     env = bvrdog.BVRDog(BVRGym_PPODog, args, aim_dog_BVRGym, f16_dog_BVRGym)
#     logs = Dog_logs(BVRGym_PPODog)
#     writer = SummaryWriter('runs/' + args['track'] +str('_') +str(args['seed']))
    
#     maneuver = Maneuvers.Evasive
    
#     memory = Memory()
#     state_dim = env.observation_space
#     action_dim = env.action_space.shape[1]
#     ppo = PPO(state_dim, action_dim, conf_ppo)
    
#     time_step = 0
#     t1 = time.time()
#     Eps = int(100e3)
#     for i_episode in tqdm(range(1, Eps)):
        
#         running_reward = 0.0
#         state = env.reset()
#         done = False
#         action = np.zeros(3) 
#         # thrust 
#         action[2] = 0.0
#         print('-'*10)
#         while not done:
        
#             act = ppo.select_action(state, memory)
#             action[0] = act[0]
#             action[1] = act[1]
#             #random.uniform(-1, 1)
#             #action[0] = -0.5
#             #action[1] = 0.3

#             state, reward, done, _ = env.step(action, action_type= maneuver.value, blue_armed= False, red_armed= False)
#             #print(reward)
#             logs.record(env)
#             memory.rewards.append(reward)
#             memory.is_terminals.append(done)

#             time_step +=1            
#             if time_step % conf_ppo['update_timestep'] == 0:
#                 ppo.update(memory)
#                 memory.clear_memory()
#                 time_step = 0
#             running_reward += reward

#         #from jsb_gym.utils.tb_plots import Dog_3D_plots
#         #ap = Dog_3D_plots(BVRGym_PPODog)
#         #ap.show_3D()

#         writer.add_scalar("Reward", reward, i_episode)
#         writer.add_scalar("F16 dead", env.reward_f16_dead, i_episode)
#         writer.add_scalar("AIM ground", env.reward_aim_hit_ground, i_episode)
#         writer.add_scalar("F16 ground", env.reward_f16_hit_ground, i_episode)
#         writer.add_scalar("Lost all", env.reward_all_lost, i_episode)
#         writer.add_scalar("Max time", env.reward_max_time, i_episode)
#         writer.add_scalar("loss_mse", ppo.loss_a, i_episode)
#         writer.add_scalar("loss_adv_max", ppo.loss_max, i_episode)
#         writer.add_scalar("loss_adv_min", ppo.loss_min, i_episode)

#     torch.save(ppo.policy.state_dict(), 'jsb_gym/logs/trainDog.pth')

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument("-v", "--vizualize", action='store_true', help="Render in FG")
#     parser.add_argument("-track", "--track", type = str, help="Tracks: train, test, plot", default=' ')
#     parser.add_argument("-head", "--head", type = float, help="f16 action for training", default= 1.0)
#     parser.add_argument("-alt", "--alt", type = float, help="f16 action for training", default= 0.2)
#     parser.add_argument("-thr", "--thr", type = float, help="f16 action for training", default= 0.0)
#     parser.add_argument("-seed", "--seed", type = int, help="radnom seed", default= None)

#     args = vars(parser.parse_args())
#     if args['seed'] != None:
#         torch.manual_seed(args['seed'])
#         np.random.seed(args['seed'])

#     if args['track'] == 'f1':
#         fig1(args)
#     elif args['track'] == 't1':
#         train_BVRGym_PPO1(args)
#     elif args['track'] == 't2':
#         train_BVRGym_PPO2(args)
#     elif args['track'] == 'dog':
#         train_BVRDog(args)
#     else:
#         print('Env not defined')

# Generate figure 1-3
# Generate data for f16, aim and env by setting rec to true for the corresponding unit 
# python mainBVRGym.py -track f1 -head 0.0 -alt -1.0 -thr 1.0

# - if you have flightgear installed, you can run following (note addtitional fg directories needed) 
# - terminal 1: fgfs --fdm=null --native-fdm=socket,in,60,,5550,udp --aircraft=gripen --airport=ESSA --multiplay=out,10,127.0.0.1,5000 --multiplay=in,10,127.0.0.1,5001
# - terminal 2: fgfs --fdm=null --native-fdm=socket,in,60,,5551,udp --aircraft=ogel --airport=ESSA --multiplay=out,10,127.0.0.1,5001 --multiplay=in,10,127.0.0.1,5000
# - terminal 3: python mainBVRGym.py -track f1 -head 0.0 -alt -1.0 -thr 1.0 -v

# Generate figure 4 
# training: 
# python mainBVRGym.py -track t1 -seed 1
# plot:
# 
# Generate figure 5 
# training:
# python mainBVRGym.py -track t2 -seed 1
#
#
# Generate figure 6 
# training:
# python mainBVRGym.py -track dog
#
#
"""
RL training script for BVRGym (PPO with Stable-Baselines3)

Place this file in the root of the BVRGym repository (same level as jsb_gym folder).

Requirements (pip):
    pip install stable-baselines3[extra] gymnasium torch tensorboard tqdm numpy

Run examples:
    python bvrgym_train_rl.py --scenario ppo1 --seed 1 --total-timesteps 200000 --save-dir ./logs/ppo1
    python bvrgym_train_rl.py --scenario ppo2 --seed 2 --total-timesteps 400000 --save-dir ./logs/ppo2
    python bvrgym_train_rl.py --scenario dog  --seed 3 --total-timesteps 300000 --save-dir ./logs/dog

Notes:
 - This script wraps the repository environments (evasive.BVR/Evasive, bvrdog.BVRDog) into a gym-compatible wrapper
 - It supports three scenarios: ppo1 (single missile), ppo2 (two missiles), dog (dogfight)
 - The wrapper tries to infer shapes from the environment's observation structure. If your env returns nested structures with different shapes, adjust _extract_state().

"""
# import argparse
# import os
# import time
# import numpy as np
# import torch
# from tqdm import tqdm

# # prefer gymnasium if available, but fall back to gym

# import gymnasium as gym

# from stable_baselines3 import PPO
# from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
# from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, StopTrainingOnRewardThreshold

# # Import BVRGym environments/configs (assumes this script is run from repo root)
# from jsb_gym.environmets import evasive, bvrdog
# from jsb_gym.environmets.config import BVRGym_PPO1, BVRGym_PPO2, BVRGym_PPODog
# from jsb_gym.TAU.config import aim_evs_BVRGym, f16_evs_BVRGym, aim_dog_BVRGym, f16_dog_BVRGym


# class BVRGymGymWrapper(gym.Env):
#     """Gym wrapper around BVRGym environment instances.

#     The wrapper normalizes the state returned by the env to a 1D numpy array.
#     It supports three modes:
#       - ppo1: uses state_block['aim1']
#       - ppo2: concatenates state_block['aim1'] and state_block['aim2']
#       - dog: expects env.reset() to return a single state vector

#     If your environment's state shapes differ, update _extract_state() accordingly.
#     """

#     metadata = {"render.modes": ["human"]}

#     def __init__(self, scenario: str, args: dict):
#         super().__init__()
#         self.scenario = scenario
#         self.args = args

#         if scenario == 'ppo1':
#             self._raw_env = evasive.Evasive(BVRGym_PPO1, args, aim_evs_BVRGym, f16_evs_BVRGym)
#         elif scenario == 'ppo2':
#             self._raw_env = evasive.Evasive(BVRGym_PPO2, args, aim_evs_BVRGym, f16_evs_BVRGym)
#         elif scenario == 'dog':
#             self._raw_env = bvrdog.BVRDog(BVRGym_PPODog, args, aim_dog_BVRGym, f16_dog_BVRGym)
#         else:
#             raise ValueError(f"Unknown scenario: {scenario}")

#         # infer action space from raw env (expected shape: (n_actions,))
#         try:
#             self.action_space = self._raw_env.action_space
#         except Exception:
#             # fallback to continuous 3-dim action space: heading, altitude, thrust
#             from gymnasium import spaces
#             self.action_space = spaces.Box(
#                 low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
#                 high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
#                 dtype=np.float32
#             )

#         # create observation_space based on a sample reset
#         sample = self._sample_state()
#         from gymnasium import spaces
#         self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=sample.shape, dtype=np.float32)

#     def _sample_state(self):
#         # call reset to get shape example (do not randomize internal seed here)
#         try:
#             raw = self._raw_env.reset(True, True) if self.scenario in ['ppo1', 'ppo2'] else self._raw_env.reset()
#         except TypeError:
#             raw = self._raw_env.reset()
#         state = self._extract_state(raw)
#         return state

#     def _extract_state(self, raw_state):
#         # raw_state may be a dict like {'aim1': arr, 'aim2': arr} or a single array
#         if isinstance(raw_state, dict):
#             if self.scenario == 'ppo1':
#                 s = raw_state.get('aim1', raw_state.get('aim_1', None))
#                 # sometimes nested: aim1 -> (array,) so handle that
#                 if isinstance(s, (list, tuple)) and len(s) == 1:
#                     s = s[0]
#                 return np.asarray(s, dtype=np.float32).flatten()
#             elif self.scenario == 'ppo2':
#                 a1 = raw_state.get('aim1', raw_state.get('aim_1', None))
#                 a2 = raw_state.get('aim2', raw_state.get('aim_2', None))
#                 if isinstance(a1, (list, tuple)) and len(a1) == 1:
#                     a1 = a1[0]
#                 if isinstance(a2, (list, tuple)) and len(a2) == 1:
#                     a2 = a2[0]
#                 return np.concatenate((np.asarray(a1, dtype=np.float32).flatten(), np.asarray(a2, dtype=np.float32).flatten()))
#         else:
#             # assume raw_state is already an array
#             s = raw_state
#             if isinstance(s, (list, tuple)) and len(s) == 1:
#                 s = s[0]
#             return np.asarray(s, dtype=np.float32).flatten()

#     def reset(self):
#         # align with gym API: return obs
#         try:
#             if self.scenario in ['ppo1', 'ppo2']:
#                 raw = self._raw_env.reset(True, True)
#             else:
#                 raw = self._raw_env.reset()
#         except TypeError:
#             raw = self._raw_env.reset()
#         return self._extract_state(raw)

#     def step(self, action):
#         # the repository envs expect 'action' as numpy array and may accept keyword args
#         # preserve action shape
#         # action_type is based on Maneuvers.Evasive -> value 0
#         raw_next, reward, done, info = None, None, None, {}
#         # some envs return (state_block, reward, done, info)
#         try:
#             if self.scenario in ['ppo1', 'ppo2']:
#                 state_block, reward, done, info = self._raw_env.step(action, action_type=0)
#             else:
#                 state_block, reward, done, info = self._raw_env.step(action, action_type=0, blue_armed=True, red_armed=True)
#         except TypeError:
#             # fallback signature
#             state_block, reward, done, info = self._raw_env.step(action)

#         obs = self._extract_state(state_block)
#         # gym expects (obs, reward, terminated, truncated, info) if gymnasium, but SB3 expects old gym: (obs, reward, done, info)
#         # We will return the old API tuple for maximum compatibility. If you use gymnasium+SB3, consider returning (obs, reward, terminated, truncated, info)
#         return obs, float(reward), bool(done), info

#     def render(self, mode='human'):
#         # if the underlying environment supports visualization, call it (many in repo don't have FG rendering here)
#         if hasattr(self._raw_env, 'render'):
#             return self._raw_env.render(mode)
#         return None


# def make_env_fn(scenario, args):
#     def _init():
#         env = BVRGymGymWrapper(scenario, args)
#         return env
#     return _init


# def parse_args():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--scenario', choices=['ppo1', 'ppo2', 'dog'], default='ppo1')
#     parser.add_argument('--seed', type=int, default=1)
#     parser.add_argument('--total-timesteps', type=int, default=200_000)
#     parser.add_argument('--n-envs', type=int, default=4)
#     parser.add_argument('--save-dir', type=str, default='./logs')
#     parser.add_argument('--save-every', type=int, default=50_000)
#     parser.add_argument('--tensorboard-log', type=str, default='./tensorboard')
#     return parser.parse_args()


# def main():
#     args = parse_args()
#     os.makedirs(args.save_dir, exist_ok=True)

#     # Build args dict expected by repo env constructors
#     repo_args = {
#         'track': 'train',
#         'vizualize': False,
#         'head': 1.0,
#         'alt': 0.2,
#         'thr': 1.0,
#         'seed': args.seed,
#     }

#     # make vectorized env
#     env_fns = [make_env_fn(args.scenario, repo_args) for _ in range(max(1, args.n_envs))]
#     vec_env = DummyVecEnv(env_fns)

#     # optional: normalize observations/rewards
#     vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False)

#     # set random seeds
#     vec_env.seed(args.seed)
#     torch.manual_seed(args.seed)
#     np.random.seed(args.seed)

#     policy_kwargs = dict(net_arch=[dict(pi=[256, 256], vf=[256, 256])])

#     model = PPO(
#         "MlpPolicy",
#         vec_env,
#         verbose=1,
#         tensorboard_log=args.tensorboard_log,
#         seed=args.seed,
#         policy_kwargs=policy_kwargs,
#         n_steps=2048 // max(1, args.n_envs),
#         batch_size=64,
#         ent_coef=0.0,
#         learning_rate=3e-4,
#     )

#     # callbacks
#     checkpoint_cb = CheckpointCallback(save_freq=args.save_every // max(1, args.n_envs), save_path=args.save_dir, name_prefix=f"{args.scenario}_ckpt")

#     # Train
#     start = time.time()
#     model.learn(total_timesteps=int(args.total_timesteps), callback=checkpoint_cb)
#     elapsed = time.time() - start

#     # Save final model and normalization
#     model.save(os.path.join(args.save_dir, f"{args.scenario}_final"))
#     vec_env.save(os.path.join(args.save_dir, f"{args.scenario}_vecnormalize.pkl"))

#     print(f"Training finished in {elapsed:.1f}s. Model saved to {args.save_dir}")


# if __name__ == '__main__':
#     main()


# import argparse
# import os
# os.environ["SB3_TECHNICAL_GYM_COMPAT"] = "true"

# import numpy as np
# import torch
# import time

# import gymnasium as gym
# from gymnasium import spaces

# from stable_baselines3 import PPO
# from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
# from stable_baselines3.common.callbacks import CheckpointCallback

# # BVRGym imports (must run script from root of repo)
# from jsb_gym.environmets import evasive, bvrdog
# from jsb_gym.environmets.config import (
#     BVRGym_PPO1,
#     BVRGym_PPO2,
#     BVRGym_PPODog
# )
# from jsb_gym.TAU.config import (
#     aim_evs_BVRGym, f16_evs_BVRGym,
#     aim_dog_BVRGym, f16_dog_BVRGym
# )


# # ============================================================
# #  GYM WRAPPER FOR BVRGYM
# # ============================================================
# class BVRGymWrapper(gym.Env):
#     metadata = {"render_modes": ["human"]}

#     def __init__(self, scenario: str, cfg: dict):
#         super().__init__()
#         self.scenario = scenario
#         self.cfg = cfg

#         # -------- Load the correct BVR environment --------
#         if scenario == "ppo1":
#             self.raw_env = evasive.Evasive(
#                 BVRGym_PPO1, cfg, aim_evs_BVRGym, f16_evs_BVRGym
#             )
#         elif scenario == "ppo2":
#             self.raw_env = evasive.Evasive(
#                 BVRGym_PPO2, cfg, aim_evs_BVRGym, f16_evs_BVRGym
#             )
#         elif scenario == "dog":
#             self.raw_env = bvrdog.BVRDog(
#                 BVRGym_PPODog, cfg, aim_dog_BVRGym, f16_dog_BVRGym
#             )
#         else:
#             raise ValueError(f"Unknown scenario: {scenario}")

#         # ==================================================
#         # FIXED ACTION SPACE (3 continuous controls)
#         # heading, altitude, throttle
#         # ==================================================
#         self.action_space = spaces.Box(
#             low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
#             high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         # ==================================================
#         # Build observation space based on a sample reset
#         # ==================================================
#         sample = self._extract_obs(self._raw_reset())
#         self.observation_space = spaces.Box(
#             low=-np.inf, high=np.inf,
#             shape=sample.shape, dtype=np.float32
#         )

#     # -----------------------------------------------
#     # Reset helper
#     # -----------------------------------------------
#     def _raw_reset(self):
#         try:
#             if self.scenario in ["ppo1", "ppo2"]:
#                 raw = self.raw_env.reset(True, True)
#             else:
#                 raw = self.raw_env.reset()
#         except TypeError:
#             raw = self.raw_env.reset()
#         return raw

#     # -----------------------------------------------
#     # Convert raw state to flat observation vector
#     # -----------------------------------------------
#     def _extract_obs(self, raw_state):
#         # raw_state is dict for evasive (ppo1/ppo2)
#         if isinstance(raw_state, dict):
#             if self.scenario == "ppo1":
#                 s = raw_state["aim1"]
#                 return np.array(s, dtype=np.float32).flatten()

#             elif self.scenario == "ppo2":
#                 a1 = raw_state["aim1"]
#                 a2 = raw_state["aim2"]
#                 return np.concatenate(
#                     [np.array(a1).flatten(), np.array(a2).flatten()]
#                 ).astype(np.float32)

#         # if already vector
#         return np.array(raw_state, dtype=np.float32).flatten()

#     # -----------------------------------------------
#     # Gym API: reset()
#     # -----------------------------------------------
#     def reset(self, *, seed=None, options=None):
#         if seed is not None:
#             np.random.seed(seed)
#         raw = self._raw_reset()
#         obs = self._extract_obs(raw)
#         return obs, {}

#     # -----------------------------------------------
#     # Gym API: step()
#     # -----------------------------------------------
#     def step(self, action):
#         try:
#             if self.scenario in ["ppo1", "ppo2"]:
#                 raw, reward, done, info = self.raw_env.step(action, action_type=0)
#             else:
#                 raw, reward, done, info = self.raw_env.step(
#                     action, action_type=0,
#                     blue_armed=True, red_armed=True
#                 )
#         except TypeError:
#             raw, reward, done, info = self.raw_env.step(action)

#         obs = self._extract_obs(raw)
#         terminated = bool(done)
#         truncated = False

#         return obs, float(reward), terminated, truncated, info


# # ============================================================
# #  VECTOR ENV MAKER
# # ============================================================
# def make_env(scenario, cfg):
#     def _init():
#         return BVRGymWrapper(scenario, cfg)
#     return _init


# # ============================================================
# #  ARGUMENT PARSER
# # ============================================================
# def parse_args():
#     p = argparse.ArgumentParser()
#     p.add_argument("--scenario", choices=["ppo1", "ppo2", "dog"], default="ppo1")
#     p.add_argument("--seed", type=int, default=1)
#     p.add_argument("--total-timesteps", type=int, default=200_000)
#     p.add_argument("--n-envs", type=int, default=4)
#     p.add_argument("--save-dir", type=str, default="./logs")
#     p.add_argument("--tensorboard", type=str, default="./tensorboard")
#     return p.parse_args()


# # ============================================================
# #  MAIN TRAINING
# # ============================================================
# def main():
#     args = parse_args()
#     os.makedirs(args.save_dir, exist_ok=True)

#     # Arguments expected by BVR envs
#     cfg = {
#         "track": "train",
#         "vizualize": False,
#         "head": 1.0,
#         "alt": 0.2,
#         "thr": 1.0,
#         "seed": args.seed
#     }

#     # Create vectorized environment
#     envs = [make_env(args.scenario, cfg) for _ in range(args.n_envs)]
#     vec_env = DummyVecEnv(envs)
#     vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False)

#     # Set seeds
#     torch.manual_seed(args.seed)
#     np.random.seed(args.seed)
#     vec_env.seed(args.seed)

#     # PPO policy structure
#     policy_kwargs = dict(net_arch=[dict(pi=[256, 256], vf=[256, 256])])

#     model = PPO(
#         "MlpPolicy",
#         vec_env,
#         verbose=1,
#         tensorboard_log=args.tensorboard,
#         seed=args.seed,
#         learning_rate=3e-4,
#         n_steps=2048 // args.n_envs,
#         batch_size=64,
#         ent_coef=0.0,
#         policy_kwargs=policy_kwargs
#     )

#     # Save checkpoints
#     checkpoint = CheckpointCallback(
#         save_freq=50_000 // args.n_envs,
#         save_path=args.save_dir,
#         name_prefix=f"{args.scenario}"
#     )

#     print("\n🚀 Training started...\n")
#     start = time.time()

#     model.learn(total_timesteps=args.total_timesteps, callback=checkpoint)

#     duration = time.time() - start
#     print(f"\n✅ Training complete in {duration:.1f}s")

#     # Save final model
#     model.save(os.path.join(args.save_dir, f"{args.scenario}_final"))
#     vec_env.save(os.path.join(args.save_dir, f"{args.scenario}_vecnorm.pkl"))

#     print(f"\n📁 Model saved in {args.save_dir}")


# if __name__ == "__main__":
#     main()

import argparse
import os
import time
import numpy as np
import torch

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

# BVRGym imports (must run from BVRGym root folder)
from jsb_gym.environmets import evasive, bvrdog
from jsb_gym.environmets.config import (
    BVRGym_PPO1,
    BVRGym_PPO2,
    BVRGym_PPODog
)
from jsb_gym.TAU.config import (
    aim_evs_BVRGym,
    f16_evs_BVRGym,
    aim_dog_BVRGym,
    f16_dog_BVRGym
)


# ============================================================
#  GYM WRAPPER FOR BVRGYM ENVIRONMENT
# ============================================================
class BVRWrapper(gym.Env):
    """
    Stable-Baselines3 compatible Gymnasium wrapper.
    Converts BVRGym env states into 1D vectors.
    Ensures step() returns (obs, reward, terminated, truncated, info)
    """

    metadata = {"render_modes": []}

    def __init__(self, scenario, cfg):
        super().__init__()
        self.scenario = scenario
        self.cfg = cfg

        # Select environment
        if scenario == "ppo1":
            self.env = evasive.Evasive(BVRGym_PPO1, cfg, aim_evs_BVRGym, f16_evs_BVRGym)
        elif scenario == "ppo2":
            self.env = evasive.Evasive(BVRGym_PPO2, cfg, aim_evs_BVRGym, f16_evs_BVRGym)
        elif scenario == "dog":
            self.env = bvrdog.BVRDog(BVRGym_PPODog, cfg, aim_dog_BVRGym, f16_dog_BVRGym)
        else:
            raise ValueError("Invalid scenario")

        # Action space (3 continuous actions)
        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32)
        )

        # Observation space (based on sample reset)
        sample = self._extract(self._raw_reset())
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=sample.shape,
            dtype=np.float32
        )

    # --------------------- Utility -------------------------
    def _extract(self, state):
        """Convert dict → 1D numpy vector."""
        if isinstance(state, dict):
            if self.scenario == "ppo1":
                s = state["aim1"]
                if isinstance(s, (list, tuple)):
                    s = s[0]
                return np.array(s, dtype=np.float32).flatten()

            elif self.scenario == "ppo2":
                a1 = state["aim1"][0] if isinstance(state["aim1"], (list, tuple)) else state["aim1"]
                a2 = state["aim2"][0] if isinstance(state["aim2"], (list, tuple)) else state["aim2"]
                return np.concatenate([
                    np.array(a1, dtype=np.float32).flatten(),
                    np.array(a2, dtype=np.float32).flatten()
                ])

        return np.array(state, dtype=np.float32).flatten()

    def _raw_reset(self):
        try:
            if self.scenario in ["ppo1", "ppo2"]:
                return self.env.reset(True, True)
            return self.env.reset()
        except TypeError:
            return self.env.reset()

    # -------------------- Gym API ---------------------------
    def reset(self, *, seed=None, options=None):
        raw = self._raw_reset()
        obs = self._extract(raw)
        return obs, {}

    def step(self, action):
        """Return 5 values: obs, reward, terminated, truncated, info"""

        try:
            if self.scenario in ["ppo1", "ppo2"]:
                raw, reward, done, info = self.env.step(action, action_type=0)
            else:
                raw, reward, done, info = self.env.step(
                    action, action_type=0, blue_armed=True, red_armed=True
                )
        except TypeError:
            raw, reward, done, info = self.env.step(action)

        obs = self._extract(raw)
        terminated = bool(done)
        truncated = False
        if info is None:
            info = {}

        return obs, float(reward), terminated, truncated, info


# ============================================================
#  TRAINING SCRIPT
# ============================================================
def make_env(scenario, cfg):
    def _init():
        return BVRWrapper(scenario, cfg)
    return _init


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["ppo1", "ppo2", "dog"], default="ppo1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--save-dir", type=str, default="./rl_logs")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Required config for BVRGym env
    cfg = {
        "track": "train",
        "vizualize": False,
        "head": 1.0,
        "alt": 0.2,
        "thr": 1.0,
        "seed": args.seed,
    }

    # Vectorized env (safe: 1 env only)
    env = DummyVecEnv([make_env(args.scenario, cfg)])

    # PPO Model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        verbose=1,
        seed=args.seed,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        tensorboard_log="./tensorboard",
    )

    checkpoint = CheckpointCallback(
        save_freq=50000,
        save_path=args.save_dir,
        name_prefix=f"{args.scenario}_ckpt"
    )

    print("\n🚀 Starting Training...\n")

    model.learn(total_timesteps=args.timesteps, callback=checkpoint)

    # Save final
    model.save(os.path.join(args.save_dir, f"{args.scenario}_final"))

    print("\n🎉 Training complete!")


if __name__ == "__main__":
    main()


'[]'