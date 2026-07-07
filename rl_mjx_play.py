"""
Watch a Brax/MJX-trained Go2 policy in the MuJoCo viewer.

    python rl_mjx_play.py                                  # default policy, gallop-speed command
    python rl_mjx_play.py go2_mjx_policy.pkl --vx 3.0      # explicit policy + forward speed
    python rl_mjx_play.py go2_mjx_policy.pkl --headless    # no window: roll out + print stats

`rl_play.py` can't load this -- it plays the SB3/CPU policy; a Brax run saves a
different object (`(normalizer_params, policy_params)` from `rl_mjx.run_train`).
This rebuilds the Brax PPO inference fn the SAME way training did (default
`make_ppo_networks`, obs-normalization on), then rolls the policy out on a CPU
MuJoCo model of the same scene and renders it with `mujoco.viewer` -- so playback
needs no GPU and matches the rest of the repo's viewers (leg_demo / rl_play).

The policy runs at 50 Hz (5 sim substeps of 0.004 s, == the MJX env's n_frames).
Default command is a gallop-speed 3 m/s forward; steer with --vx/--vy/--wz.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")          # tiny MLP at 50 Hz -> CPU is instant, no GPU contention
import sys
import time
import pickle
import argparse
import numpy as np
import jax
import jax.numpy as jp
import mujoco
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.acme import running_statistics
from rl_mjx import SCENE, ACTION_SCALE

OBS, ACT = 48, 12
N_FRAMES = 5                                            # sim steps per policy step (== rl_mjx n_frames)
TIMESTEP = 0.004                                        # == rl_mjx mj_model.opt.timestep


def load_policy(path):
    """Rebuild the Brax PPO inference fn identically to rl_mjx.run_train and bind the saved params."""
    with open(path, "rb") as f:
        params = pickle.load(f)
    net = ppo_networks.make_ppo_networks(                # defaults match run_train (no network_factory override)
        OBS, ACT, preprocess_observations_fn=running_statistics.normalize)
    policy = ppo_networks.make_inference_fn(net)(params, deterministic=True)
    return jax.jit(policy)


def make_obs(d, base, default, cmd, last_act):
    """Exactly rl_mjx.Go2._obs, but read from a CPU MjData (body-frame via the base rotation)."""
    R = d.xmat[base].reshape(3, 3)
    proj_g = R.T @ np.array([0.0, 0.0, -1.0])           # gravity in body frame (IMU)
    lin = R.T @ d.qvel[0:3]                              # body-frame linear vel
    ang = d.qvel[3:6]                                    # body-frame angular vel (gyro)
    return np.concatenate([proj_g, ang, lin, cmd,
                           d.qpos[7:] - default, d.qvel[6:], last_act]).astype(np.float32)


def setup(path):
    policy = load_policy(path)
    m = mujoco.MjModel.from_xml_path(SCENE)
    m.opt.timestep = TIMESTEP
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    ctx = dict(policy=policy, m=m, d=d, base=m.body("base").id,
               default=d.qpos[7:].copy(),
               lo=m.actuator_ctrlrange[:, 0].copy(), hi=m.actuator_ctrlrange[:, 1].copy(),
               rng=jax.random.PRNGKey(0), last_act=np.zeros(ACT, np.float32))
    return ctx


def policy_step(ctx, cmd):
    """One 50 Hz control step: obs -> action -> hold position target over N_FRAMES sim substeps."""
    m, d = ctx["m"], ctx["d"]
    obs = make_obs(d, ctx["base"], ctx["default"], cmd, ctx["last_act"])
    act, _ = ctx["policy"](jp.asarray(obs), ctx["rng"])
    act = np.asarray(act, np.float32)
    d.ctrl[:] = np.clip(ctx["default"] + act * ACTION_SCALE, ctx["lo"], ctx["hi"])
    for _ in range(N_FRAMES):
        mujoco.mj_step(m, d)
    ctx["last_act"] = act
    return obs, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="?", default="go2_mjx_policy.pkl")
    ap.add_argument("--vx", type=float, default=3.0, help="forward speed cmd (m/s); 3.0 = gallop")
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0, help="yaw-rate cmd (rad/s)")
    ap.add_argument("--seconds", type=float, default=20.0, help="rollout length (headless)")
    ap.add_argument("--headless", action="store_true", help="no viewer: roll out + print stats")
    args = ap.parse_args()

    if not os.path.exists(args.policy):
        sys.exit(f"policy not found: {args.policy}\n"
                 f"train one on a GPU first (see CLOUD_GPU_RUNBOOK.md) and scp it back.")

    ctx = setup(args.policy)
    m, d = ctx["m"], ctx["d"]
    cmd = np.array([args.vx, args.vy, args.wz], np.float32)
    dt = N_FRAMES * TIMESTEP
    print(f"policy: {args.policy} | cmd vx={args.vx} vy={args.vy} wz={args.wz} | {'headless' if args.headless else 'viewer'}")

    def has_fallen():
        upright = -(d.xmat[ctx["base"]].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]))[2]
        return d.qpos[2] < 0.18 or upright < 0.4

    if args.headless:
        n = int(args.seconds / dt)
        x0, falls, max_finite = d.qpos[0], 0, True
        for i in range(n):
            obs, act = policy_step(ctx, cmd)
            if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(act))):
                max_finite = False
                break
            if has_fallen():
                falls += 1
                mujoco.mj_resetDataKeyframe(m, d, m.key("home").id); mujoco.mj_forward(m, d)
                ctx["last_act"][:] = 0.0
        dist = d.qpos[0] - x0
        print(f"headless: {n} steps, finite={max_finite}, resets={falls}, "
              f"net x-travel={dist:+.2f} m, final speed~{d.qvel[0]:+.2f} m/s")
        print("PLUMBING OK" if max_finite else "NON-FINITE OUTPUT")
        return

    import mujoco.viewer
    print("viewer: close the window to stop. Robot resets to home if it falls.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            t0 = time.time()
            policy_step(ctx, cmd)
            if has_fallen():
                mujoco.mj_resetDataKeyframe(m, d, m.key("home").id); mujoco.mj_forward(m, d)
                ctx["last_act"][:] = 0.0
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
