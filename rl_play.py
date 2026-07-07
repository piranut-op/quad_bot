"""
Run a trained Go2 RL policy in the viewer.

    python rl_play.py                                    # final policy
    python rl_play.py rl_ckpt/go2_5000000_steps.zip rl_ckpt/go2_vecnormalize_5000000_steps.pkl
                                                          # a mid-training checkpoint

The same obs normalization used in training is reloaded (eval mode), the policy
acts deterministically, and the learned gait plays out. Checkpoints land in
rl_ckpt/ every 200k steps during training - play the latest to watch progress.
"""
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rl_env import QuadEnv, POLICY_HZ


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "go2_policy"
    vec_path = sys.argv[2] if len(sys.argv) > 2 else "go2_vecnorm.pkl"
    venv = DummyVecEnv([lambda: QuadEnv(dr=False)])
    venv = VecNormalize.load(vec_path, venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(model_path, device="cpu")

    env = venv.envs[0]
    m, d = env.model, env.data
    obs = venv.reset()
    env.cmd[:] = [0.6, 0.0, 0.0]                      # drive forward at 0.6 m/s
    dt = env.dt * env.decim
    print("Viewer: trained RL policy. Close window to stop.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            t0 = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _ = venv.step(action)
            env.cmd[:] = [0.6, 0.0, 0.0]                  # hold command (env resamples on reset)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
