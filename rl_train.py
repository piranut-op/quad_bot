"""
Train a Go2 locomotion policy with PPO (Stable-Baselines3) on QuadEnv.

    python rl_train.py --smoke           # ~30k steps, verify the pipeline runs
    python rl_train.py --steps 20000000  # real run (hours on CPU sim; see note below)

The policy net runs on the GPU; the MuJoCo sim runs on CPU across N parallel
worker processes. This is a runnable SCAFFOLD - it trains, but CPU sim caps the
throughput. For research-speed training (thousands of envs, minutes-to-walk),
port QuadEnv to GPU sim: MuJoCo MJX (the menagerie ships `go2_mjx.xml`) with
Brax/PPO, or NVIDIA Isaac Lab + legged_gym. The env design (obs/action/reward/DR)
carries over unchanged - that's the part that matters.
"""
import sys
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from rl_env import QuadEnv


def make_env():
    return QuadEnv(dr=True)


def main():
    smoke = "--smoke" in sys.argv
    n_envs = 4 if smoke else int(_arg("--envs", 8))
    steps = 30_000 if smoke else int(_arg("--steps", 20_000_000))

    VecCls = DummyVecEnv if smoke else SubprocVecEnv
    venv = VecCls([make_env for _ in range(n_envs)])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    model = PPO(
        "MlpPolicy", venv, device="cuda", verbose=1,
        n_steps=512, batch_size=1024, n_epochs=5,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.005, learning_rate=3e-4,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=None if smoke else "rl_logs",
    )
    cb = None if smoke else CheckpointCallback(save_freq=200_000//n_envs, save_path="rl_ckpt",
                                               name_prefix="go2", save_vecnormalize=True)
    model.learn(total_timesteps=steps, callback=cb, progress_bar=False)

    model.save("go2_policy")
    venv.save("go2_vecnorm.pkl")
    print(f"saved -> go2_policy.zip + go2_vecnorm.pkl  ({steps} steps, {n_envs} envs)")


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


if __name__ == "__main__":
    main()
