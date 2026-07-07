"""
RL training environment for Go2 locomotion (Gymnasium + MuJoCo).

A learning-based ALTERNATIVE to the model-based stack (M1-M5): instead of
estimator + MPC + WBC + gait scheduler, ONE neural-net policy maps observations
to joint targets, and the gait EMERGES from the reward. Domain randomization
(friction, payload, pushes) is what makes the policy transfer to hardware - the
same robustness idea as Track B, but baked into training.

Design follows legged_gym (ETH RSL), the field standard:
  * action = target joint-angle offsets from the nominal stance, realised by a
    fixed PD law  tau = kp*(q_des - q) - kd*qd  -- i.e. the SAME impedance law as
    M1, just with the targets chosen by a network instead of IK.
  * observation = only what a real robot has (IMU + encoders + command), so the
    policy is sim-to-real-able. (base lin-vel would come from the M4 estimator.)
  * reward = track the commanded velocity + stay upright + be smooth/efficient.

Gallop is not scripted: a per-env SPEED CURRICULUM ramps the commanded forward
speed (1.2 -> 3.5 m/s) as the policy tracks well, and in the high-speed band the
flat-body penalties (vz/wxy/orient) that forbid a gallop are RELAXED while a
flight (all-feet-airborne) bonus turns on -- so a gallop becomes the cheapest way
to track 3 m/s and the gait emerges. Below V_TROT the env is unchanged.

    from rl_env import QuadEnv
    env = QuadEnv(); obs, _ = env.reset(); obs, r, term, trunc, info = env.step(env.action_space.sample())
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

SCENE = "mujoco_menagerie/unitree_go2/scene.xml"
LEGS = ["FL", "FR", "RL", "RR"]
NOMINAL = np.array([0.0, 0.9, -1.8] * 4)          # home stance joint angles

# control
KP, KD = 30.0, 0.7                                 # PD gains (action -> torque)
ACTION_SCALE = 0.25                                # rad per unit action
POLICY_HZ = 50

# reward weights (legged_gym-style)
W = dict(track_xy=1.0, track_yaw=0.5, vz=2.0, wxy=0.05, orient=5.0,
         torque=2e-4, action_rate=0.01, alive=0.5)
TRACK_SIGMA = 0.25

# --- gallop: speed curriculum + gait-emergence reward -----------------------
# The gait is NOT hand-coded: a curriculum ramps the COMMANDED forward speed,
# and at high speed the flat-body penalties (vz/wxy/orient) that forbid a gallop
# are RELAXED while a flight (all-feet-airborne) bonus is switched on. Tracking a
# 3 m/s command is then cheapest with a gallop, so the gait emerges. Below V_TROT
# everything is identical to the original env (backward compatible).
V_TROT = 1.5            # m/s; at/below this the body must stay flat (trot regime)
V_GALLOP = 3.0          # m/s; at/above this the gallop regime is fully active
GALLOP_RELAX = 0.8      # fraction the flat-body penalties are reduced at full gallop
GALLOP_SIGMA_GAIN = 3.0 # widen the velocity-tracking basin up to 4x at full gallop
W_FLIGHT = 0.5          # bonus for a suspension phase (all feet off) when galloping

# speed curriculum (per-env, adaptive — legged_gym style)
CURR_START = 1.2        # initial max forward command (== original upper bound)
CURR_CAP = 3.5          # curriculum ceiling for the forward command
CURR_STEP = 0.25        # m/s added/removed per episode based on performance
CURR_UP_THRESH = 0.6    # mean per-step tracking reward (0..1) needed to speed up

# domain randomization ranges (set dr=False to disable)
DR = dict(friction=(0.5, 1.25), payload_kg=(0.0, 3.0), push_vel=0.6, push_every=3.0)


class QuadEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dr=True, max_seconds=20.0, curriculum=True, fixed_speed=None):
        self.model = mujoco.MjModel.from_xml_path(SCENE)
        self.data = mujoco.MjData(self.model)
        self.dr = dr
        self.curriculum = curriculum                          # adaptive speed ramp
        self.fixed_speed = fixed_speed                        # set to eval/play a fixed vx
        self.dt = self.model.opt.timestep
        self.decim = max(1, round((1.0/POLICY_HZ)/self.dt))   # sim steps per policy step
        self.max_steps = int(max_seconds*POLICY_HZ)
        self.base = self.model.body("base").id
        self.qadr = np.arange(7, 19)                          # leg qpos addresses
        self.vadr = np.arange(6, 18)                          # leg qvel addresses
        self.ctrl_lo = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = self.model.actuator_ctrlrange[:, 1].copy()
        self.foot_floor_geoms = [self.model.geom(L).id for L in LEGS] + [self.model.geom("floor").id]
        self.foot_geom_ids = self.foot_floor_geoms[:4]        # for contact / flight detection
        self.floor_geom_id = self.foot_floor_geoms[-1]
        self.key_home = self.model.key("home").id

        obs_dim = 3 + 3 + 3 + 3 + 12 + 12 + 12                # = 48
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (12,), np.float32)

        self.cmd = np.zeros(3)
        self.last_action = np.zeros(12)
        self.step_count = 0
        self.payload = 0.0
        self.next_push = 1e9
        self._rng = np.random.default_rng()
        # speed curriculum state (persists across episodes on the same env instance)
        self.max_speed = CURR_START
        self._ep_track_sum = 0.0
        self._ep_steps = 0
        self._ep_fell = False

    # --- helpers --------------------------------------------------------------
    def _R(self):
        return self.data.xmat[self.base].reshape(3, 3)

    def _feet_airborne(self):
        """True iff no foot geom is touching the floor (the gallop suspension phase)."""
        for i in range(self.data.ncon):
            g1, g2 = self.data.contact[i].geom1, self.data.contact[i].geom2
            if self.floor_geom_id in (g1, g2) and (g1 in self.foot_geom_ids or
                                                   g2 in self.foot_geom_ids):
                return False
        return True

    def _sample_command(self):
        if self.fixed_speed is not None:
            self.cmd = np.array([self.fixed_speed, 0.0, 0.0])
            return
        self.cmd = np.array([self._rng.uniform(-0.6, self.max_speed),  # vx, curriculum-capped
                             self._rng.uniform(-0.5, 0.5),     # vy
                             self._rng.uniform(-1.0, 1.0)])    # yaw rate

    def _obs(self):
        d, R = self.data, self._R()
        proj_g = R.T @ np.array([0, 0, -1.0])                  # gravity in body frame (IMU)
        ang_vel = d.qvel[3:6]                                  # body-frame (gyro)
        lin_vel = R.T @ d.qvel[0:3]                            # body frame (M4 estimate on HW)
        q = d.qpos[self.qadr] - NOMINAL
        qd = d.qvel[self.vadr]
        return np.concatenate([proj_g, ang_vel, lin_vel, self.cmd,
                               q, qd, self.last_action]).astype(np.float32)

    # --- gym API --------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_home)
        self.data.qpos[self.qadr] += self._rng.uniform(-0.05, 0.05, 12)   # start-state noise
        self.data.qvel[:] = 0
        if self.dr:
            mu = self._rng.uniform(*DR["friction"])
            for g in self.foot_floor_geoms:
                self.model.geom_friction[g, 0] = mu
            self.payload = self._rng.uniform(*DR["payload_kg"])
            self.next_push = DR["push_every"]
        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.zeros(12)
        self.step_count = 0
        # adaptive speed curriculum: grade the episode that just ended, then ramp.
        if self.curriculum and self._ep_steps > 0:
            mean_track = self._ep_track_sum / self._ep_steps          # 0..1, 1 = perfect
            if not self._ep_fell and mean_track > CURR_UP_THRESH:
                self.max_speed = min(self.max_speed + CURR_STEP, CURR_CAP)
            elif self._ep_fell:
                self.max_speed = max(self.max_speed - CURR_STEP, CURR_START)
        self._ep_track_sum = 0.0
        self._ep_steps = 0
        self._ep_fell = False
        self._sample_command()
        return self._obs(), {"max_speed": self.max_speed}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        q_des = NOMINAL + action*ACTION_SCALE
        tau_sum = 0.0
        for _ in range(self.decim):
            q = self.data.qpos[self.qadr]
            qd = self.data.qvel[self.vadr]
            tau = np.clip(KP*(q_des - q) - KD*qd, self.ctrl_lo, self.ctrl_hi)
            self.data.ctrl[:] = tau
            if self.dr and self.payload:
                self.data.xfrc_applied[self.base, 2] = -self.payload*9.81
            mujoco.mj_step(self.model, self.data)
            tau_sum += np.sum(tau**2)
        self.step_count += 1

        # random push (domain randomization)
        if self.dr and self.data.time >= self.next_push:
            self.data.qvel[0:2] += self._rng.uniform(-DR["push_vel"], DR["push_vel"], 2)
            self.next_push = self.data.time + DR["push_every"]

        obs = self._obs()
        rew, terminated = self._reward(action, tau_sum/self.decim)
        self.last_action = action.copy()
        truncated = self.step_count >= self.max_steps
        return obs, rew, terminated, truncated, {"command": self.cmd.copy(),
                                                 "max_speed": self.max_speed}

    def _reward(self, action, tau_sq):
        d, R = self.data, self._R()
        lin = R.T @ d.qvel[0:3]
        ang = d.qvel[3:6]
        proj_g = R.T @ np.array([0, 0, -1.0])

        # gallop fraction: 0 in the trot regime, ramps to 1 as the COMMANDED forward
        # speed enters the gallop band. Everything below keys off this single scalar.
        gf = np.clip((abs(self.cmd[0]) - V_TROT)/(V_GALLOP - V_TROT), 0.0, 1.0)
        sigma = TRACK_SIGMA*(1.0 + GALLOP_SIGMA_GAIN*gf)      # wider basin at high speed
        relax = 1.0 - GALLOP_RELAX*gf                          # ease flat-body penalties

        r_track = W["track_xy"]*np.exp(-np.sum((lin[:2] - self.cmd[:2])**2)/sigma)
        r_yaw = W["track_yaw"]*np.exp(-(ang[2] - self.cmd[2])**2/TRACK_SIGMA)
        p_vz = W["vz"]*lin[2]**2 * relax                       # flight phase allowed at gallop
        p_wxy = W["wxy"]*np.sum(ang[:2]**2) * relax            # body pitch allowed at gallop
        p_ori = W["orient"]*np.sum(proj_g[:2]**2) * relax      # 0 when upright; eased at gallop
        p_tau = W["torque"]*tau_sq
        p_act = W["action_rate"]*np.sum((action - self.last_action)**2)
        # suspension bonus: reward all-feet-airborne only while actually galloping forward
        r_flight = W_FLIGHT*gf if (gf > 0 and lin[0] > V_TROT and self._feet_airborne()) else 0.0
        reward = r_track + r_yaw + r_flight + W["alive"] - p_vz - p_wxy - p_ori - p_tau - p_act

        height = d.subtree_com[self.base][2]
        upright = -proj_g[2]                                  # +1 upright, <0 flipped
        terminated = bool(height < 0.18 or upright < 0.4)
        if terminated:
            reward -= 5.0

        # curriculum bookkeeping: mean per-step velocity tracking + whether it fell
        self._ep_track_sum += r_track/max(W["track_xy"], 1e-9)
        self._ep_steps += 1
        if terminated:
            self._ep_fell = True
        return float(reward), terminated


if __name__ == "__main__":
    env = QuadEnv()
    obs, _ = env.reset(seed=0)
    print(f"obs dim {obs.shape[0]}, action dim {env.action_space.shape[0]}, "
          f"sim dt {env.dt}, decimation {env.decim} -> policy {1/(env.dt*env.decim):.0f} Hz")
    ret, n = 0.0, 0
    for _ in range(200):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        ret += r; n += 1
        if term or trunc:
            break
    print(f"random rollout: {n} steps, return {ret:.1f}, ended={'fell' if term else 'ok'}, "
          f"obs finite={np.all(np.isfinite(obs))}")

    # --- gallop machinery self-check (no training, just verifies the wiring) ---
    from rl_env import V_TROT, V_GALLOP, CURR_STEP, CURR_CAP
    env = QuadEnv(dr=False, fixed_speed=V_GALLOP)             # force the gallop regime
    env.reset(seed=1)
    gf = np.clip((abs(env.cmd[0]) - V_TROT)/(V_GALLOP - V_TROT), 0, 1)
    air = env._feet_airborne()                               # bool, no crash
    r, _ = env._reward(np.zeros(12), 0.0)
    print(f"gallop probe: cmd_vx={env.cmd[0]:.1f}  gallop_frac={gf:.2f}  "
          f"airborne={air}  reward_finite={np.isfinite(r)}")

    # curriculum advances on a good episode, retreats on a fall
    env = QuadEnv(dr=False); env.reset(seed=2); s0 = env.max_speed
    env._ep_steps, env._ep_track_sum, env._ep_fell = 100, 100.0, False   # perfect tracking
    env.reset(); s_up = env.max_speed
    env._ep_steps, env._ep_track_sum, env._ep_fell = 100, 0.0, True      # fell
    env.reset(); s_dn = env.max_speed
    print(f"curriculum: start={s0:.2f} -> good-episode={s_up:.2f} (+{CURR_STEP}) "
          f"-> fall={s_dn:.2f}  cap={CURR_CAP}")
