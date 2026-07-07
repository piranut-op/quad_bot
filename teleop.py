"""
Keyboard-drivable quadruped with a gait library + turning (Go2, MuJoCo).

    python teleop.py            # drive it: W/S fwd, A/D turn, Q/E strafe, 1-5 gait
    python teleop.py --check    # headless: test every gait straight + a turn

Builds on the M3 controller. `TeleopWalker` subclasses `walk.Walker` and adds:
  * a GAIT LIBRARY (walk/trot/pace/bound/gallop) = phase offsets + duty + period,
    switchable live;
  * a body-frame velocity command (vx fwd, vy left) + a YAW-RATE command, so you
    can steer. The straight-line controllers only tracked world vx.
  * turning baked into the Raibert foothold (hip velocity includes w x r) and the
    body wrench (heading-independent orientation control + yaw-RATE tracking).

The verified Walker.torques (used by M3/M4/M5) is untouched - this overrides it.
"""
import sys
import time
import numpy as np
import mujoco
from walk import (Walker, SCENE, WALK_H, TD_Z, V_RAMP, K_RB,
                  KP_Z, KD_Z, KI_Z, KV_XY, KP_ANG, KD_ANG, KP_SW, KD_SW)
from stand_balance import LEGS, reset_home, skew
from srbd_mpc import (SRBDMPC, composite_inertia, euler_zyx,
                      N_HORIZON, DT_MPC, MPC_EVERY)

# gait = (phase offsets per leg, duty = stance fraction, period s)
GAITS = {
    "walk":  ({"FL": 0.0, "FR": 0.5, "RL": 0.25, "RR": 0.75}, 0.75, 0.60),  # crawl, statically stable
    "trot":  ({"FL": 0.0, "RR": 0.0, "FR": 0.5,  "RL": 0.5},  0.5,  0.40),  # diagonal pairs
    "pace":  ({"FL": 0.0, "RL": 0.0, "FR": 0.5,  "RR": 0.5},  0.5,  0.40),  # lateral pairs
    "bound": ({"FL": 0.0, "FR": 0.0, "RL": 0.5,  "RR": 0.5},  0.5,  0.32),  # front pair / back pair
    "gallop":({"FL": 0.0, "FR": 0.1, "RL": 0.55, "RR": 0.65}, 0.45, 0.30),  # rotary, brief flight
}
GAIT_KEYS = {"1": "walk", "2": "trot", "3": "pace", "4": "bound", "5": "gallop"}


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


class TeleopWalker(Walker):
    def __init__(self, m, gait="trot"):
        super().__init__(m)
        self.set_gait(gait)
        self.cmd = np.zeros(3)          # target [vx, vy, yaw_rate] in body frame
        self.c = np.zeros(3)            # low-pass-filtered command (smooth driving)
        self.yaw_ref = 0.0              # integrated heading reference
        self.swing_h = 0.09
        self._vcmd = np.zeros(2)        # world-frame velocity command (set each torques())
        self._wz = 0.0                  # yaw-rate command

    def set_gait(self, name):
        self.gait_name = name
        self.phase, self.duty, self.T_gait = GAITS[name]
        self.swing_h = 0.12 if name in ("bound", "gallop") else 0.09

    def gait(self, t, L):
        phi = (t/self.T_gait + self.phase[L]) % 1.0
        if phi < self.duty:
            return "stance", phi/self.duty
        return "swing", (phi - self.duty)/(1.0 - self.duty)

    def swing_target(self, L, p_td, s):             # use the per-gait swing height
        a = s*s*s*(s*(6*s - 15) + 10)
        a = np.clip(a, 0, 1)
        xy = (1 - a)*self.p_lo[L][:2] + a*p_td[:2]
        z = (1 - s)*self.p_lo[L][2] + s*TD_Z + self.swing_h*np.sin(np.pi*np.clip(s, 0, 1))
        return np.array([xy[0], xy[1], z])

    def stance_forces(self, t, P, stance):
        """M3 force engine with a turning-aware wrench. MPCTeleopWalker overrides
        this with the predictive QP; the gait/swing/turning logic is shared."""
        bal = self.bal
        com, v, w, R, foot = P["com"], P["v"], P["w"], P["R"], P["foot"]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        self.int_z = float(np.clip(self.int_z + KI_Z*(WALK_H - com[2])*bal.dt, -120, 120))
        Fz = bal.mass*bal.g + KP_Z*(WALK_H - com[2]) - KD_Z*v[2] + self.int_z
        Fxy = KV_XY*(self._vcmd - v[:2])
        e_rp = np.cross(np.array([0, 0, 1.0]), R[:, 2])          # roll/pitch err (heading-free)
        e_ori = np.array([e_rp[0], e_rp[1], wrap(yaw - self.yaw_ref)])
        M_des = -KP_ANG*e_ori - KD_ANG*(w - np.array([0, 0, self._wz]))
        F_des = np.array([Fxy[0], Fxy[1], Fz])
        f = {L: np.zeros(3) for L in LEGS}
        if stance:
            A = np.zeros((6, 3*len(stance)))
            for i, L in enumerate(stance):
                A[0:3, 3*i:3*i+3] = np.eye(3)
                A[3:6, 3*i:3*i+3] = skew(foot[L] - com)
            fvec = A.T @ np.linalg.solve(A @ A.T + 1e-6*np.eye(6), np.concatenate([F_des, M_des]))
            for i, L in enumerate(stance):
                fi = fvec[3*i:3*i+3]; fi[2] = max(fi[2], 0.0); f[L] = fi
        return f

    def torques(self, d, t, percept=None):
        m, bal = self.m, self.bal
        P = percept if percept is not None else self.perceive(d, t)
        com, v, w, R = P["com"], P["v"], P["w"], P["R"]
        foot, hip, J, bias, qd = P["foot"], P["hip"], P["J"], P["bias"], P["qd"]

        self.c += (self.cmd - self.c)*0.01                       # smooth the command
        yaw = np.arctan2(R[1, 0], R[0, 0])
        cy, sy = np.cos(yaw), np.sin(yaw)
        self._vcmd = np.array([cy*self.c[0] - sy*self.c[1], sy*self.c[0] + cy*self.c[1]])  # body->world
        self._wz = self.c[2]
        self.yaw_ref += self._wz*bal.dt

        # --- gait classify + liftoff capture ---
        cls, s = {}, {}
        for L in LEGS:
            cls[L], s[L] = self.gait(t, L)
            if cls[L] == "swing" and self.prev_cls[L] == "stance":
                self.p_lo[L] = foot[L].copy()
                self.p_des_prev[L] = None
        stance = [L for L in LEGS if cls[L] == "stance"]

        # --- stance forces (M3 distribute, or MPC override) ---
        f = self.stance_forces(t, P, stance)

        # --- per-leg torques (stance: force map; swing: turning Raibert + impedance) ---
        tau = np.zeros(m.nu)
        for L in LEGS:
            Jl, a = J[L], bal.leg_act[L]
            if cls[L] == "stance":
                tau[a] = -Jl.T @ f[L] + bias[L]
            else:
                r_hip = hip[L][:2] - com[:2]
                perp = np.array([-r_hip[1], r_hip[0]])          # w x r direction
                v_hip = v[:2] + w[2]*perp                        # actual hip world vel
                v_hip_des = self._vcmd + self._wz*perp           # desired (incl turn)
                p_td = np.array([hip[L][0] + 0.5*self.duty*self.T_gait*v_hip[0] + K_RB*(v_hip[0] - v_hip_des[0]),
                                 hip[L][1] + 0.5*self.duty*self.T_gait*v_hip[1] + K_RB*(v_hip[1] - v_hip_des[1]),
                                 TD_Z])
                p_des = self.swing_target(L, p_td, s[L])
                if self.p_des_prev[L] is None:
                    self.p_des_prev[L] = p_des
                v_des = (p_des - self.p_des_prev[L])/bal.dt
                self.p_des_prev[L] = p_des
                fc = KP_SW*(p_des - foot[L]) + KD_SW*(v_des - Jl @ qd[L])
                tau[a] = Jl.T @ fc + bias[L]
        self.prev_cls = cls
        return np.clip(tau, bal.ctrl_lo, bal.ctrl_hi)


class MPCTeleopWalker(TeleopWalker):
    """Gait library + turning, with the M5 convex MPC computing stance forces and
    a contact schedule that includes FLIGHT (empty-stance) phases."""
    def __init__(self, m, gait="trot"):
        super().__init__(m, gait)
        d0 = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d0, m.key("home").id)
        mujoco.mj_forward(m, d0)
        _, _, I_body = composite_inertia(m, d0)
        self.mass = m.body_subtreemass[self.bal.base]
        self.mpc = SRBDMPC(self.mass, I_body)
        self._k = 0
        self._fc = {L: np.zeros(3) for L in LEGS}

    def _contact_sched(self, t):
        sched = np.zeros((N_HORIZON, 4), bool)
        for k in range(N_HORIZON):
            for i, L in enumerate(LEGS):
                sched[k, i] = self.gait(t + k*DT_MPC, L)[0] == "stance"
        return sched

    def stance_forces(self, t, P, stance):
        f = {L: np.zeros(3) for L in LEGS}
        if not stance:                                   # flight phase: no ground forces
            return f
        if self._k % MPC_EVERY == 0:
            com, R, v, w = P["com"], P["R"], P["v"], P["w"]
            psi = euler_zyx(R)[2]
            r_feet = np.zeros((4, 3))
            for i, L in enumerate(LEGS):
                if self.gait(t, L)[0] == "stance":
                    r_feet[i] = P["foot"][L] - com
                else:
                    hip = P["hip"][L]
                    r_hip = hip[:2] - com[:2]
                    perp = np.array([-r_hip[1], r_hip[0]])
                    vhd = self._vcmd + self._wz*perp
                    r_feet[i] = np.array([hip[0] + 0.5*self.duty*self.T_gait*vhd[0] - com[0],
                                          hip[1] + 0.5*self.duty*self.T_gait*vhd[1] - com[1],
                                          TD_Z - com[2]])
            x0 = np.concatenate([euler_zyx(R), com, w, v, [-9.81]])
            x_ref = np.array([0, 0, self.yaw_ref, com[0], com[1], WALK_H,
                              0, 0, self._wz, self._vcmd[0], self._vcmd[1], 0, -9.81])
            sol = self.mpc.solve(x0, psi, r_feet, self._contact_sched(t), x_ref)
            if sol is not None:
                for i, L in enumerate(LEGS):
                    self._fc[L] = sol[i]
        self._k += 1
        for L in stance:
            f[L] = self._fc[L]
        return f


def run_check(controller=TeleopWalker, label="M3"):
    m = mujoco.MjModel.from_xml_path(SCENE)
    print(f"--- {label} controller ---")
    for name in GAITS:
        d = mujoco.MjData(m)
        wk = controller(m, name)
        reset_home(m, d)
        wk.cmd[:] = [0.3, 0.0, 0.0]                 # drive straight at 0.3 m/s
        base = wk.bal.base
        x0 = float(d.subtree_com[base][0]); fell = False; tilt = 0.0
        while d.time < 6.0:
            d.ctrl[:] = wk.torques(d, d.time); mujoco.mj_step(m, d)
            com, R, v, w, e_R = wk.bal.body_state(d)
            if d.time > 2.0:
                tilt = max(tilt, np.degrees(np.linalg.norm(e_R)))
            if com[2] < 0.15:
                fell = True; break
        dx = float(d.subtree_com[base][0]) - x0
        print(f"  {name:7s}: {'walks' if not fell else 'FELL ':5} {dx:5.2f} m fwd, max tilt {tilt:4.1f} deg")
    # turning test (trot)
    d = mujoco.MjData(m); wk = controller(m, "trot"); reset_home(m, d)
    wk.cmd[:] = [0.2, 0.0, 0.6]                      # forward + turn left 0.6 rad/s
    y0 = None
    while d.time < 6.0:
        d.ctrl[:] = wk.torques(d, d.time); mujoco.mj_step(m, d)
        if d.time > 2.0 and y0 is None:
            y0 = np.arctan2(d.xmat[wk.bal.base].reshape(3, 3)[1, 0], d.xmat[wk.bal.base].reshape(3, 3)[0, 0])
    yaw = np.arctan2(d.xmat[wk.bal.base].reshape(3, 3)[1, 0], d.xmat[wk.bal.base].reshape(3, 3)[0, 0])
    fell = d.subtree_com[wk.bal.base][2] < 0.15
    print(f"  turn (trot, wz=0.6): heading changed {np.degrees(wrap(yaw-(y0 or 0))):.0f} deg over 4 s, fell={fell}")


def run_teleop(controller=TeleopWalker):
    import mujoco.viewer
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    wk = controller(m, "trot")
    reset_home(m, d)
    dt = m.opt.timestep
    DV, DW = 0.1, 0.2

    def on_key(key):
        k = chr(key) if 0 <= key < 0x110000 else ""
        if k == "W": wk.cmd[0] += DV
        elif k == "S": wk.cmd[0] -= DV
        elif k == "Q": wk.cmd[1] += DV
        elif k == "E": wk.cmd[1] -= DV
        elif k == "A": wk.cmd[2] += DW
        elif k == "D": wk.cmd[2] -= DW
        elif k == " ": wk.cmd[:] = 0.0
        elif k in GAIT_KEYS: wk.set_gait(GAIT_KEYS[k])
        print(f"  gait={wk.gait_name:6s} cmd vx={wk.cmd[0]:+.1f} vy={wk.cmd[1]:+.1f} yaw={wk.cmd[2]:+.1f}")

    print(__doc__.split("\n\n")[1])
    print("  Keys: W/S fwd  A/D turn  Q/E strafe  SPACE stop  1-5 gait (walk/trot/pace/bound/gallop)")
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
        while viewer.is_running():
            t0 = time.time()
            d.ctrl[:] = wk.torques(d, d.time)
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    if "--check-mpc" in sys.argv:
        run_check(MPCTeleopWalker, "M5 MPC")
    elif "--check" in sys.argv:
        run_check()
    elif "--mpc" in sys.argv:
        run_teleop(MPCTeleopWalker)
    else:
        run_teleop()
