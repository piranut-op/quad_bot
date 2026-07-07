"""
GPU-parallel Go2 locomotion env on MuJoCo MJX (JAX) + Brax PPO.

    python rl_mjx.py --bench    # parallel-throughput benchmark (steps/sec on GPU)
    python rl_mjx.py --train    # train a walking policy (thousands of envs on GPU)

Same env DESIGN as rl_env.py (obs / action=position-target / reward / domain
randomization), re-expressed as pure JAX functions so MJX can simulate thousands
of robots at once on the GPU - the difference between hours (CPU) and minutes to
a walking policy. The go2_mjx.xml actuators are position-target PD already
(tau = 50(ctrl-q) - 0.5 qd), so action -> joint target maps straight through.

Carries the same GALLOP curriculum + gait-emergence reward as rl_env.py, but
re-expressed FUNCTIONALLY: JAX has no mutable per-env attributes, so the adaptive
curriculum state (max_speed + per-episode accumulators) lives in state.info and
is updated with jnp.where keyed on the env's own `done`. Verified against the
Brax wrappers (AutoResetWrapper preserves info across the auto-reset). This is
the env to launch on a rented GPU for a real gallop (see run_train).
"""
import sys
import functools
import jax
from jax import numpy as jp
import mujoco
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from brax import math

SCENE = "mujoco_menagerie/unitree_go2/scene_mjx.xml"
NOMINAL = jp.array([0.0, 0.9, -1.8] * 4)
ACTION_SCALE = 0.3
TRACK_SIGMA = 0.25
W = dict(track_xy=1.5, track_yaw=0.8, vz=2.0, wxy=0.05, orient=5.0,
         torque=2e-4, action_rate=0.01, alive=0.5)

# --- gallop: speed curriculum + gait-emergence reward (mirrors rl_env.py) ----
# A curriculum ramps the COMMANDED forward speed; in the high-speed band the
# flat-body penalties (vz/wxy/orient) that forbid a gallop are RELAXED and a
# flight (all-feet-airborne) bonus turns on, so a gallop becomes the cheapest way
# to track ~3 m/s and the gait emerges. Below V_TROT the env is unchanged.
V_TROT, V_GALLOP          = 1.5, 3.0    # m/s; gallop regime ramps in between
GALLOP_RELAX              = 0.8         # flat-body penalties reduced this much at full gallop
GALLOP_SIGMA_GAIN         = 3.0         # widen the velocity-tracking basin up to 4x
W_FLIGHT                  = 0.5         # suspension (all feet off) bonus while galloping
CURR_START, CURR_CAP      = 1.2, 3.5    # per-env adaptive forward-command ceiling
CURR_STEP, CURR_UP_THRESH = 0.25, 0.6   # ramp step; mean tracking (0..1) needed to speed up
EPISODE_LEN               = 1000        # == max_seconds*POLICY_HZ; also passed to ppo.train
FOOT_AIR_H                = 0.05        # m; all foot-geom centers above this = suspension phase


class Go2(PipelineEnv):
    def __init__(self, **kwargs):
        mj_model = mujoco.MjModel.from_xml_path(SCENE)
        mj_model.opt.timestep = 0.004
        sys = mjcf.load_model(mj_model)
        super().__init__(sys=sys, backend="mjx", n_frames=5, **kwargs)  # 0.004*5 = 50 Hz
        self._init_q = jp.array(mj_model.keyframe("home").qpos)
        self._default = self._init_q[7:]
        self.lowers = jp.array(mj_model.actuator_ctrlrange[:, 0])
        self.uppers = jp.array(mj_model.actuator_ctrlrange[:, 1])
        # foot collision geoms (named FL/FR/RL/RR in go2_mjx.xml) -> flight detection
        self.foot_ids = jp.array([mj_model.geom(n).id for n in ("FL", "FR", "RL", "RR")])

    def sample_command(self, rng, max_speed):
        a, b, c = jax.random.split(rng, 3)
        return jp.array([jax.random.uniform(a, minval=-0.6, maxval=max_speed),  # vx, curriculum-capped
                         jax.random.uniform(b, minval=-0.5, maxval=0.5),
                         jax.random.uniform(c, minval=-1.0, maxval=1.0)])

    def reset(self, rng):
        rng, kq, kc = jax.random.split(rng, 3)
        qpos = self._init_q.at[7:].add(jax.random.uniform(kq, (12,), minval=-0.05, maxval=0.05))
        data = self.pipeline_init(qpos, jp.zeros(self.sys.nv))
        info = {"rng": rng, "cmd": self.sample_command(kc, jp.float32(CURR_START)),
                "last_act": jp.zeros(12), "step": jp.float32(0.0),
                # curriculum state (max_speed persists across episodes; the rest reset per episode)
                "max_speed": jp.float32(CURR_START), "ep_track_sum": jp.float32(0.0),
                "ep_steps": jp.float32(0.0), "ep_fell": jp.float32(0.0)}
        obs = self._obs(data, info)
        # `_per_step` suffix -> Brax's evaluator reports the per-step average, not the episode sum
        metrics = {"track": 0.0, "fall": 0.0,
                   "max_speed_per_step": jp.float32(CURR_START),
                   "gallop_frac_per_step": jp.float32(0.0)}
        return State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state, action):
        targets = jp.clip(self._default + action*ACTION_SCALE, self.lowers, self.uppers)
        data = self.pipeline_step(state.pipeline_state, targets)
        obs = self._obs(data, state.info)

        quat = data.qpos[3:7]
        lin = math.rotate(data.qvel[0:3], math.quat_inv(quat))     # body-frame lin vel
        ang = data.qvel[3:6]
        proj_g = math.rotate(jp.array([0, 0, -1.0]), math.quat_inv(quat))
        cmd = state.info["cmd"]

        # gallop fraction: 0 in the trot regime, ramps to 1 as the commanded
        # forward speed enters the gallop band. Everything below keys off it.
        gf = jp.clip((jp.abs(cmd[0]) - V_TROT)/(V_GALLOP - V_TROT), 0.0, 1.0)
        sigma = TRACK_SIGMA*(1.0 + GALLOP_SIGMA_GAIN*gf)           # wider basin at high speed
        relax = 1.0 - GALLOP_RELAX*gf                              # ease flat-body penalties

        r_track = W["track_xy"]*jp.exp(-jp.sum((lin[:2]-cmd[:2])**2)/sigma)
        r_yaw = W["track_yaw"]*jp.exp(-(ang[2]-cmd[2])**2/TRACK_SIGMA)
        # suspension bonus: all foot geoms off the ground, only while galloping forward
        airborne = jp.all(data.geom_xpos[self.foot_ids, 2] > FOOT_AIR_H)
        r_flight = W_FLIGHT*gf*jp.where((gf > 0) & (lin[0] > V_TROT) & airborne, 1.0, 0.0)
        r = (r_track + r_yaw + r_flight + W["alive"]
             - W["vz"]*lin[2]**2*relax - W["wxy"]*jp.sum(ang[:2]**2)*relax
             - W["orient"]*jp.sum(proj_g[:2]**2)*relax
             - W["torque"]*jp.sum(data.qfrc_actuator[6:]**2)
             - W["action_rate"]*jp.sum((action-state.info["last_act"])**2))

        upright = -proj_g[2]
        fell = jp.logical_or(data.qpos[2] < 0.18, upright < 0.4)
        done = fell.astype(jp.float32)
        r = jp.where(fell, r - 5.0, r)

        # --- functional speed curriculum (mirrors rl_env.py's per-episode ramp) ---
        # Accumulate this episode's mean tracking; at the episode boundary (fall OR
        # timeout) grade it and ramp max_speed, then resample the command. All state
        # lives in info so it survives Brax's auto-reset (which preserves info).
        norm_track = r_track/W["track_xy"]                        # ~[0,1] per step
        ep_sum = state.info["ep_track_sum"] + norm_track
        ep_n = state.info["ep_steps"] + 1.0
        ep_fell = jp.logical_or(state.info["ep_fell"] > 0.5, fell)
        step_n = state.info["step"] + 1.0
        ep_end = jp.logical_or(fell, step_n >= EPISODE_LEN)
        mean_tr = ep_sum/jp.maximum(ep_n, 1.0)
        up = jp.logical_and(jp.logical_not(ep_fell), mean_tr > CURR_UP_THRESH)
        ms = state.info["max_speed"]
        graded = jp.where(ep_fell, jp.clip(ms - CURR_STEP, CURR_START, CURR_CAP),
                          jp.where(up, jp.clip(ms + CURR_STEP, CURR_START, CURR_CAP), ms))
        max_speed = jp.where(ep_end, graded, ms)
        rng, key = jax.random.split(state.info["rng"])
        cmd_next = jp.where(ep_end, self.sample_command(key, max_speed), cmd)

        state.info.update(rng=rng, cmd=cmd_next, last_act=action,
                          step=jp.where(ep_end, 0.0, step_n), max_speed=max_speed,
                          ep_track_sum=jp.where(ep_end, 0.0, ep_sum),
                          ep_steps=jp.where(ep_end, 0.0, ep_n),
                          ep_fell=jp.where(ep_end, 0.0, ep_fell.astype(jp.float32)))
        state.metrics.update(track=norm_track, fall=done,
                             max_speed_per_step=max_speed, gallop_frac_per_step=gf)
        return state.replace(pipeline_state=data, obs=obs, reward=r, done=done)

    def _obs(self, data, info):
        quat = data.qpos[3:7]
        proj_g = math.rotate(jp.array([0, 0, -1.0]), math.quat_inv(quat))
        lin = math.rotate(data.qvel[0:3], math.quat_inv(quat))
        return jp.concatenate([proj_g, data.qvel[3:6], lin, info["cmd"],
                               data.qpos[7:]-self._default, data.qvel[6:], info["last_act"]])


def run_bench():
    """Parallel-throughput benchmark. Uses lax.scan so the whole rollout is one
    compiled GPU kernel (no per-step host dispatch)."""
    import time
    import mujoco
    env = Go2()
    print(f"device: {jax.devices()[0]}")
    for N in (1024, 4096):
        rng = jax.random.split(jax.random.PRNGKey(0), N)
        state = jax.jit(jax.vmap(env.reset))(rng)
        K = 300

        @jax.jit
        def roll(state):
            def body(s, _):
                return jax.vmap(env.step)(s, jp.zeros((N, 12))), None
            s, _ = jax.lax.scan(body, state, None, length=K)
            return s
        roll(state).obs.block_until_ready()                          # compile
        t0 = time.time()
        roll(state).obs.block_until_ready()
        sps = N*K*env._n_frames/(time.time()-t0)                     # sim steps/s
        print(f"  {N:5d} envs -> {sps/1e6:.2f} M sim-steps/s")
    # single-env CPU baseline for comparison
    m = mujoco.MjModel.from_xml_path(SCENE); d = mujoco.MjData(m)
    mujoco.mj_step(m, d)
    t0 = time.time()
    for _ in range(2000):
        mujoco.mj_step(m, d)
    cpu = 2000/(time.time()-t0)
    print(f"  CPU single-env: {cpu:.0f} sim-steps/s  ->  MJX is ~{(sps/cpu):.0f}x")


def run_train(timesteps=60_000_000, num_envs=4096, num_evals=25,
              ckpt_dir="go2_mjx_ckpt", resume=False):
    # NOTE: a trot emerges by ~60M, but a GALLOP needs the curriculum to climb to
    # ~3 m/s -- budget ~300M-1B steps on a real GPU (minutes-to-hours there).
    # Checkpoints a (playable + resumable) pickle every eval -> eviction-safe on spot GPUs.
    import os
    import time
    import pickle
    from brax.training.agents.ppo import train as ppo
    os.makedirs(ckpt_dir, exist_ok=True)
    latest = os.path.join(ckpt_dir, "latest.pkl")
    env = Go2()

    restore = None
    if resume and os.path.exists(latest):
        with open(latest, "rb") as f:
            restore = pickle.load(f)                          # warm-start from the last checkpoint
        print(f"resuming from {latest}")
    print(f"training Go2 (MJX) {timesteps:,} steps on {jax.devices()[0]} | "
          f"{num_evals} checkpoints -> {ckpt_dir}/")
    t0 = time.time()

    def progress(step, metrics):
        rew = metrics.get("eval/episode_reward", float("nan"))
        spd = metrics.get("eval/episode_max_speed_per_step", float("nan"))  # climbing -> gallop
        gf = metrics.get("eval/episode_gallop_frac_per_step", float("nan"))
        print(f"  step {step:>10,}  reward {rew:8.2f}  max_speed {spd:4.2f}  "
              f"gallop_frac {gf:4.2f}  ({time.time()-t0:.0f}s)")

    def save_ckpt(step, make_policy, params):
        # params = (normalizer, policy, value): same 3-tuple as the final save -> playable by
        # rl_mjx_play.py AND accepted by restore_params for a warm resume. Written every eval.
        with open(os.path.join(ckpt_dir, f"go2_{int(step)}.pkl"), "wb") as f:
            pickle.dump(params, f)
        with open(latest, "wb") as f:
            pickle.dump(params, f)
        print(f"    ckpt @ {int(step):,} steps -> {latest}")

    _, params, _ = ppo.train(
        environment=env, num_timesteps=timesteps, num_envs=num_envs, batch_size=2048,
        num_minibatches=32, unroll_length=20, num_updates_per_batch=4,
        episode_length=EPISODE_LEN, learning_rate=3e-4, entropy_cost=1e-2,
        discounting=0.97, gae_lambda=0.95, normalize_observations=True,
        num_evals=num_evals, seed=0, progress_fn=progress,
        policy_params_fn=save_ckpt, restore_params=restore)
    with open("go2_mjx_policy.pkl", "wb") as f:
        pickle.dump(params, f)
    print("saved -> go2_mjx_policy.pkl")


if __name__ == "__main__":
    if "--train" in sys.argv:
        def _arg(flag, d):
            return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d
        run_train(timesteps=_arg("--steps", 60_000_000), num_envs=_arg("--envs", 4096),
                  num_evals=_arg("--evals", 25), resume="--resume" in sys.argv)
    else:
        run_bench()
