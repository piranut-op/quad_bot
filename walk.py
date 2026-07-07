"""
Milestone 3 - first walk: trot gait on the Go2 (MuJoCo).

    python walk.py            # viewer, trots forward
    python walk.py --check    # headless: forward distance + stayed-up metrics

Built directly on M2. The body controller is the SAME wrench -> GRF -> J^T engine
(stand_balance.Balancer); two changes turn standing into walking:

  1) GAIT CLOCK - a per-leg phase splits the cycle into STANCE (foot down, holds
     the body via the M2 force controller) and SWING (foot in the air, tracking
     a trajectory to its next foothold). Trot = diagonal pairs FL+RR / FR+RL,
     duty 0.5: while one diagonal pushes, the other steps.

  2) The body controller now regulates HORIZONTAL VELOCITY instead of position,
     so the robot translates while still holding height + orientation. Swing feet
     land at the RAIBERT foothold:
         p_td = p_hip + (T_stance/2)*v + k*(v - v_des)
     the (T_st/2)*v term lands the foot under where the body is going, which is
     what lets the robot catch itself and re-center - the thing M2 could not do
     with planted feet.

Stance feet: tau = -J^T f   (M2 force control, wrench shared among stance feet)
Swing  feet: tau =  J^T (Kp(p*-p) + Kd(v*-v))   (Cartesian impedance to foothold)
"""
import sys
import time
import numpy as np
import mujoco
from stand_balance import Balancer, SCENE, LEGS, reset_home, skew

# --- gait ---------------------------------------------------------------------
T_GAIT = 0.40                                   # full cycle period (s)
DUTY   = 0.5                                     # stance fraction (trot)
SWING_H = 0.09                                  # foot lift height (m)
PHASE  = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}   # trot diagonal pairs
V_DES  = np.array([0.3, 0.0])                   # commanded body velocity (world x,y)
V_RAMP = 1.0                                     # ramp v_des 0->V_DES over this many s (smooth start)
WALK_H = 0.30                                   # target body height (m)
TD_Z   = 0.02                                   # foot-center height at touchdown

# --- body wrench gains --------------------------------------------------------
KP_Z, KD_Z, KI_Z = 2500.0, 150.0, 800.0        # height: PID
KV_XY = 250.0                                    # horizontal velocity regulation
KP_ANG = np.array([350.0, 350.0, 200.0])        # orientation: PD
KD_ANG = np.array([ 25.0,  25.0,  18.0])
# --- swing Cartesian impedance ------------------------------------------------
KP_SW = np.array([700.0, 700.0, 900.0])
KD_SW = np.array([ 18.0,  18.0,  22.0])
K_RB  = 0.18                                     # Raibert velocity feedback gain


def smoother(s):                                 # smootherstep 0->0, 1->1
    s = np.clip(s, 0.0, 1.0)
    return s*s*s*(s*(6*s - 15) + 10)


class Walker:
    def __init__(self, m):
        self.m = m
        self.bal = Balancer(m)
        self.hip_bid = {L: m.body(f"{L}_hip").id for L in LEGS}
        self.int_z = 0.0
        self.prev_cls = {L: "stance" for L in LEGS}
        self.p_lo = {L: np.zeros(3) for L in LEGS}      # liftoff foot pos
        self.p_des_prev = {L: None for L in LEGS}

    def gait(self, t, L):
        phi = (t/T_GAIT + PHASE[L]) % 1.0
        if phi < DUTY:
            return "stance", phi/DUTY
        return "swing", (phi - DUTY)/(1.0 - DUTY)

    def swing_target(self, L, p_td, s):
        a = smoother(s)
        xy = (1 - a)*self.p_lo[L][:2] + a*p_td[:2]
        z = (1 - s)*self.p_lo[L][2] + s*TD_Z + SWING_H*np.sin(np.pi*np.clip(s, 0, 1))
        return np.array([xy[0], xy[1], z])

    def perceive(self, d, t):
        """Ground-truth perception: everything the controller needs, read from the
        sim. The M4b closed loop passes a percept reconstructed from the estimator
        instead, so torques() never touches `d` directly."""
        m, bal = self.m, self.bal
        com, R, v, w, e_R = bal.body_state(d)
        foot, hip, J, bias, qd = {}, {}, {}, {}, {}
        jacp = np.zeros((3, m.nv))
        for L in LEGS:
            foot[L] = d.geom_xpos[bal.foot_gid[L]].copy()
            hip[L] = d.xpos[self.hip_bid[L]].copy()
            mujoco.mj_jac(m, d, jacp, None, foot[L], bal.calf_bid[L])
            J[L] = jacp[:, bal.leg_dof[L]].copy()
            bias[L] = d.qfrc_bias[bal.leg_dof[L]].copy()
            qd[L] = d.qvel[bal.leg_dof[L]].copy()
        return dict(com=com, R=R, v=v, w=w, e_R=e_R, foot=foot, hip=hip, J=J, bias=bias, qd=qd)

    def stance_forces(self, t, P, stance):
        """Ground reaction forces for the stance feet. M3 default = body-wrench PD
        + static least-norm distribution (the M2 force engine). M5's MPCWalker
        overrides this with a predictive QP; everything else (gait, swing, torque
        mapping) is shared."""
        bal = self.bal
        com, v, w, e_R, foot = P["com"], P["v"], P["w"], P["e_R"], P["foot"]
        v_cmd = V_DES * min(1.0, t/V_RAMP)
        self.int_z = float(np.clip(self.int_z + KI_Z*(WALK_H - com[2])*bal.dt, -120, 120))
        Fz = bal.mass*bal.g + KP_Z*(WALK_H - com[2]) - KD_Z*v[2] + self.int_z
        Fxy = KV_XY*(v_cmd - v[:2])
        F_des = np.array([Fxy[0], Fxy[1], Fz])
        M_des = -KP_ANG*e_R - KD_ANG*w
        f = {L: np.zeros(3) for L in LEGS}
        if stance:
            A = np.zeros((6, 3*len(stance)))
            for i, L in enumerate(stance):
                A[0:3, 3*i:3*i+3] = np.eye(3)
                A[3:6, 3*i:3*i+3] = skew(foot[L] - com)
            b = np.concatenate([F_des, M_des])
            fvec = A.T @ np.linalg.solve(A @ A.T + 1e-6*np.eye(6), b)
            for i, L in enumerate(stance):
                fi = fvec[3*i:3*i+3]
                fi[2] = max(fi[2], 0.0)
                f[L] = fi
        return f

    def torques(self, d, t, percept=None):
        m, bal = self.m, self.bal
        P = percept if percept is not None else self.perceive(d, t)
        com, v, w, e_R = P["com"], P["v"], P["w"], P["e_R"]
        foot, hip, J, bias, qd = P["foot"], P["hip"], P["J"], P["bias"], P["qd"]
        v_cmd = V_DES * min(1.0, t/V_RAMP)               # smooth startup ramp

        # --- classify legs, capture liftoff positions
        cls, s = {}, {}
        for L in LEGS:
            cls[L], s[L] = self.gait(t, L)
            if cls[L] == "swing" and self.prev_cls[L] == "stance":
                self.p_lo[L] = foot[L].copy()
                self.p_des_prev[L] = None
        stance = [L for L in LEGS if cls[L] == "stance"]

        # --- stance forces (swappable: M3 wrench/distribute, or M5 MPC) ---
        f = self.stance_forces(t, P, stance)

        # --- per-leg joint torques
        tau = np.zeros(m.nu)
        for L in LEGS:
            Jl = J[L]
            a = bal.leg_act[L]
            if cls[L] == "stance":
                tau[a] = -Jl.T @ f[L] + bias[L]                   # M2 force control
            else:
                p_td = np.array([hip[L][0] + 0.5*DUTY*T_GAIT*v[0] + K_RB*(v[0] - v_cmd[0]),
                                 hip[L][1] + 0.5*DUTY*T_GAIT*v[1] + K_RB*(v[1] - v_cmd[1]),
                                 TD_Z])
                p_des = self.swing_target(L, p_td, s[L])
                if self.p_des_prev[L] is None:
                    self.p_des_prev[L] = p_des
                v_des = (p_des - self.p_des_prev[L])/bal.dt
                self.p_des_prev[L] = p_des
                v_foot = Jl @ qd[L]
                fc = KP_SW*(p_des - foot[L]) + KD_SW*(v_des - v_foot)
                tau[a] = Jl.T @ fc + bias[L]                      # Cartesian impedance
        self.prev_cls = cls
        return np.clip(tau, bal.ctrl_lo, bal.ctrl_hi)


def run_check(T=8.0):
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    wk = Walker(m)
    reset_home(m, d)
    bid = wk.bal.base
    x0 = float(d.subtree_com[bid][0])
    pk_tilt, pk_tau, fell = 0.0, 0.0, False
    ss_v, ss_tilt, ss_h, ss_tau = [], [], [], 0.0     # steady state, after the ramp
    while d.time < T:
        d.ctrl[:] = wk.torques(d, d.time)
        mujoco.mj_step(m, d)
        com, R, v, w, e_R = wk.bal.body_state(d)
        tilt = np.degrees(np.linalg.norm(e_R))
        pk_tilt, pk_tau = max(pk_tilt, tilt), max(pk_tau, np.abs(d.ctrl).max())
        if d.time > 2.0:                               # past the startup ramp
            ss_v.append(v[0]); ss_tilt.append(tilt); ss_h.append(com[2])
            ss_tau = max(ss_tau, np.abs(d.ctrl).max())
        if com[2] < 0.15:
            fell = True
            break
    dx = float(d.subtree_com[bid][0]) - x0
    print(f"trot: walked {dx:.2f} m in {d.time:.1f} s, fell={fell}")
    print(f"  steady (t>2s): speed {np.mean(ss_v):.2f} m/s (cmd {V_DES[0]:.1f}), "
          f"tilt {np.mean(ss_tilt):.1f} deg, height {1e3*np.mean(ss_h):.0f} mm, peak tau {ss_tau:.1f} Nm")
    print(f"  startup peak:  tilt {pk_tilt:.1f} deg, tau {pk_tau:.1f} Nm")


def run_viewer():
    import mujoco.viewer
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    wk = Walker(m)
    reset_home(m, d)
    dt = m.opt.timestep
    print(f"Viewer open. Trotting forward at {V_DES[0]:.1f} m/s. Close window to stop.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            t0 = time.time()
            d.ctrl[:] = wk.torques(d, d.time)
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_check()
    else:
        run_viewer()
