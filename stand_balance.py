"""
Milestone 2 - stand & balance on a floating base (Unitree Go2, MuJoCo).

    python stand_balance.py            # viewer + periodic shoves
    python stand_balance.py --check    # headless, prints tracking/recovery metrics

This is the first control problem with a FLOATING BASE. The body is no longer
bolted to the world (freejoint), so we must actively choose ground reaction
forces (GRFs) at the four feet that hold the body level at a target height -
and push back when shoved.

The whole controller is three steps (see balance_torques):

  1) BODY WRENCH   - a PD in the world frame asks "what net force + torque on
     the body would drive it back to the desired pose?"
         F_des = m*g_up + Kp_lin*(p* - p_com) + Kd_lin*(v* - v_com)
         M_des =          Kp_ang*(R* err R)   + Kd_ang*(w* - w)

  2) FORCE DISTRIBUTION - split that wrench among the 4 stance feet as GRFs:
         sum f_i = F_des ,  sum r_i x f_i = M_des        (r_i = foot - com)
     6 equations, 12 unknowns -> least-norm solve. (MPC later replaces this
     static solve with a predictive QP over a horizon + friction cones.)

  3) GRF -> JOINT TORQUE - the foot is pinned by contact, so a leg torque of
         tau_leg = -J_leg^T @ f_i
     produces ground reaction force f_i on the body. Same Jacobian-transpose
     map the M5 whole-body controller uses. J comes free from MuJoCo.

Standing is the *static special case* of the MPC. Same machine, simpler brain.
"""
import os, sys
import time
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "mujoco_menagerie", "unitree_go2", "scene.xml")
LEGS = ["FL", "FR", "RL", "RR"]

# --- balance gains (world frame) ---------------------------------------------
KP_LIN = np.array([600.0, 600.0, 2000.0])   # hold x, y, height
KD_LIN = np.array([ 70.0,  70.0,  140.0])
KI_LIN = np.array([  0.0,   0.0,  700.0])   # integral on HEIGHT only (gravity droop)
KI_LIM = np.array([  0.0,   0.0,   90.0])   # anti-windup clamp on integral force (N)
KP_ANG = np.array([220.0, 220.0, 120.0])    # hold roll, pitch, yaw level
KD_ANG = np.array([ 18.0,  18.0,  12.0])
KP_POS, KD_POS = 4.0, 0.4                    # tiny posture PD (keeps leg shape)
STAND_H = 0.28                                # target COM height (m); 0.30+ nears leg-reach limit


def skew(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


class Balancer:
    """Holds index maps + the model-derived constants the controller needs."""
    def __init__(self, m):
        self.m = m
        self.base = m.body("base").id
        self.mass = float(m.body_subtreemass[self.base])
        self.g = float(-m.opt.gravity[2])
        self.foot_gid = {L: m.geom(L).id for L in LEGS}
        self.calf_bid = {L: m.body(f"{L}_calf").id for L in LEGS}
        self.leg_dof = {L: np.array([m.joint(f"{L}_{j}_joint").dofadr[0]
                                     for j in ("hip", "thigh", "calf")]) for L in LEGS}
        self.leg_act = {L: np.array([m.actuator(f"{L}_{a}").id
                                     for a in ("hip", "thigh", "calf")]) for L in LEGS}
        self.q_home = m.key("home").qpos[7:19].copy()
        self.ctrl_lo = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[:, 1].copy()
        self.dt = float(m.opt.timestep)
        self.p_des = None                      # captured on first call (x,y); z = STAND_H
        self.int_f = np.zeros(3)               # integral of body-force error (N)

    def body_state(self, d):
        com = d.subtree_com[self.base].copy()              # whole-robot COM (world)
        R = d.xmat[self.base].reshape(3, 3).copy()         # body orientation (world)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.base, vel, 0)
        w_world, v_world = vel[0:3], vel[3:6]              # [rot; lin], world frame
        quat = d.qpos[3:7]                                  # (w,x,y,z)
        e_R = 2.0 * np.sign(quat[0]) * quat[1:4]            # small-angle orient error
        return com, R, v_world, w_world, e_R

    def distribute(self, F_des, M_des, feet_r):
        A = np.zeros((6, 12))
        for i, r in enumerate(feet_r):
            A[0:3, 3*i:3*i+3] = np.eye(3)
            A[3:6, 3*i:3*i+3] = skew(r)
        b = np.concatenate([F_des, M_des])
        f = A.T @ np.linalg.solve(A @ A.T + 1e-6*np.eye(6), b)   # least-norm GRFs
        f = f.reshape(4, 3)
        f[:, 2] = np.clip(f[:, 2], 0.0, None)                    # feet can't pull
        return f

    def balance_torques(self, d):
        m = self.m
        com, R, v, w, e_R = self.body_state(d)
        if self.p_des is None:
            self.p_des = np.array([com[0], com[1], STAND_H])

        # 1) desired body wrench (world). PID on force, PD on torque.
        p_err = self.p_des - com
        self.int_f = np.clip(self.int_f + KI_LIN*p_err*self.dt, -KI_LIM, KI_LIM)
        F_des = np.array([0, 0, self.mass*self.g]) + KP_LIN*p_err - KD_LIN*v + self.int_f
        M_des = -KP_ANG*e_R - KD_ANG*w

        # 2) distribute to the four feet
        feet_p = {L: d.geom_xpos[self.foot_gid[L]].copy() for L in LEGS}
        feet_r = [feet_p[L] - com for L in LEGS]
        F = self.distribute(F_des, M_des, feet_r)

        # 3) GRF -> joint torque via Jacobian transpose, + leg gravity comp + posture PD
        tau = np.zeros(m.nu)
        jacp = np.zeros((3, m.nv))
        for i, L in enumerate(LEGS):
            mujoco.mj_jac(m, d, jacp, None, feet_p[L], self.calf_bid[L])
            J = jacp[:, self.leg_dof[L]]                          # 3x3 foot Jacobian
            a = self.leg_act[L]
            q = d.qpos[7 + 3*i: 7 + 3*i + 3]
            qd = d.qvel[self.leg_dof[L]]
            tau[a] = (-J.T @ F[i]                                  # GRF mapping
                      + d.qfrc_bias[self.leg_dof[L]]              # leg gravity/Coriolis
                      + KP_POS*(self.q_home[3*i:3*i+3] - q) - KD_POS*qd)  # posture
        return np.clip(tau, self.ctrl_lo, self.ctrl_hi)


def reset_home(m, d):
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)


def run_check():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    bal = Balancer(m)
    reset_home(m, d)
    dt = m.opt.timestep

    def step():
        d.ctrl[:] = bal.balance_torques(d)
        mujoco.mj_step(m, d)

    for _ in range(int(2.0/dt)):      # settle
        step()
    # quiet-stand metrics
    h_err, tilt, tau_pk = [], [], 0.0
    for _ in range(int(3.0/dt)):
        step()
        com, R, v, w, e_R = bal.body_state(d)
        h_err.append(abs(com[2] - STAND_H))
        tilt.append(np.degrees(np.linalg.norm(e_R)))
        tau_pk = max(tau_pk, np.abs(d.ctrl).max())
    print(f"quiet stand: height err {1e3*np.mean(h_err):.2f} mm (max {1e3*np.max(h_err):.2f}),"
          f" tilt {np.mean(tilt):.2f} deg, peak tau {tau_pk:.1f} Nm")

    # shove test: 90 N sideways for 0.2 s (18 N.s, ~1.2 m/s on a 15 kg body)
    base = bal.base
    for _ in range(int(0.2/dt)):
        d.xfrc_applied[base, 0] = 90.0
        step()
    d.xfrc_applied[base, :] = 0.0
    max_dev, max_tilt = 0.0, 0.0
    for _ in range(int(3.0/dt)):
        step()
        com, R, v, w, e_R = bal.body_state(d)
        max_dev = max(max_dev, np.linalg.norm(com[:2] - bal.p_des[:2]))
        max_tilt = max(max_tilt, np.degrees(np.linalg.norm(e_R)))
    com, R, v, w, e_R = bal.body_state(d)
    print(f"shove (90N,0.2s -> 18 N.s): peak tilt {max_tilt:.1f} deg -> settled "
          f"{np.degrees(np.linalg.norm(e_R)):.2f} deg, height {1e3*com[2]:.0f} mm, "
          f"fell={com[2] < 0.15}")
    print(f"  horiz: peak dev {1e3*max_dev:.0f} mm, parks at {1e3*np.linalg.norm(com[:2]-bal.p_des[:2]):.0f} mm "
          f"offset (fixed stance can't re-center a hard shove -> that's what stepping/M3 is for)")


def run_viewer(shove=True):
    import mujoco.viewer
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    bal = Balancer(m)
    reset_home(m, d)
    dt = m.opt.timestep
    print("Viewer open. " + ("A shove is applied every 4 s (watch it recover)."
                             if shove else "No perturbation - quiet stand, robot holds still.")
          + " Close window to stop.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            t0 = time.time()
            if shove:
                phase = d.time % 4.0
                d.xfrc_applied[bal.base, :3] = [90.0, 60.0, 0.0] if phase < 0.2 else [0, 0, 0]
            d.ctrl[:] = bal.balance_torques(d)
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_check()
    else:
        run_viewer(shove="--still" not in sys.argv)
