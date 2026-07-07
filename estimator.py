"""
Milestone 4 - state estimation: close the loop (Go2, MuJoCo).

    python estimator.py --check    # trot, estimate body state from IMU+encoders,
                                    # compare to sim ground truth

Until now every controller read PERFECT body pose/velocity straight from the sim
(stand_balance.Balancer.body_state). Hardware has no such oracle. It has only:
  * IMU  - accelerometer (specific force) + gyro (angular rate), in the body frame
  * joint encoders - q, qd (the DAMIAO motors report these)
  * contact - which feet are on the ground (here: from the gait schedule)

This module reconstructs the floating-base state from ONLY those signals, and the
--check driver scores it against the sim's ground truth (the one thing sim gives
us that hardware can't). The controllers don't change; their *inputs* become
estimated instead of measured. That is the whole sim-to-real bridge.

Two estimators:
  1. ATTITUDE - complementary filter: integrate the gyro (good short-term), and
     gently pull roll/pitch toward the accelerometer's gravity direction (kills
     long-term drift). Yaw is unobservable from accel alone -> it drifts (no
     magnetometer), exactly as on real hardware.
  2. VELOCITY + HEIGHT - linear Kalman filter. PREDICT by integrating the
     accelerometer (strapdown). CORRECT with leg odometry: a foot in contact is
     stationary in the world, so v_body = -R(w x p_foot + J_foot qd) is an
     independent velocity measurement that anchors the drifting IMU integral.
     Height is corrected the same way (stance foot is on the floor, z=0).
"""
import sys
import time
import numpy as np
import mujoco
from stand_balance import LEGS, reset_home
from walk import Walker, SCENE as WALK_SCENE

SCENE = "mujoco_menagerie/unitree_go2/scene_sensors.xml"
FOOT_R = 0.022                                  # foot collision radius (rest height)


# --- quaternion helpers (Hamilton, w,x,y,z) ----------------------------------
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw - ax*bx - ay*by - az*bz,
                     aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw])


def quat2mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q/np.linalg.norm(q))
    return R.reshape(3, 3)


def quat_integrate(q, w, dt):                   # body-frame rate -> right multiply
    wn = np.linalg.norm(w)
    if wn < 1e-9:
        return q
    ang = wn*dt
    dq = np.array([np.cos(ang/2), *(w/wn*np.sin(ang/2))])
    return quat_mul(q, dq)


class LegKin:
    """Body-frame foot positions + Jacobians from joint angles ALONE.

    Uses an auxiliary MjData with the base pinned at the origin/identity, so the
    foot positions it reads are already in the body frame and depend only on q -
    exactly the forward kinematics a real robot computes from its encoders.
    """
    def __init__(self, m):
        self.m = m
        self.d = mujoco.MjData(m)
        self.base = m.body("base").id
        self.foot_gid = {L: m.geom(L).id for L in LEGS}
        self.calf_bid = {L: m.body(f"{L}_calf").id for L in LEGS}
        self.hip_bid = {L: m.body(f"{L}_hip").id for L in LEGS}
        self.leg_dof = {L: np.array([m.joint(f"{L}_{j}_joint").dofadr[0]
                                     for j in ("hip", "thigh", "calf")]) for L in LEGS}

    def compute(self, q):
        """Body-frame foot/hip positions, foot Jacobians, and whole-robot COM,
        all from q alone (base pinned at origin/identity)."""
        d = self.d
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0                          # base identity quat
        d.qpos[7:] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        foot_body, hip_body, J_body = {}, {}, {}
        jacp = np.zeros((3, self.m.nv))
        for L in LEGS:
            fp = d.geom_xpos[self.foot_gid[L]].copy()       # already body-frame
            mujoco.mj_jac(self.m, d, jacp, None, fp, self.calf_bid[L])
            foot_body[L] = fp
            hip_body[L] = d.xpos[self.hip_bid[L]].copy()
            J_body[L] = jacp[:, self.leg_dof[L]].copy()
        com_body = d.subtree_com[self.base].copy()
        return foot_body, J_body, hip_body, com_body

    def gravity_comp(self, q, qhat):
        """Per-leg gravity-compensation torque from encoder q + estimated
        orientation qhat (the feedforward the controller adds). Hardware-faithful:
        uses only measured q and the attitude estimate."""
        d = self.d
        d.qpos[:] = 0.0
        d.qpos[3:7] = qhat
        d.qpos[7:] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, d)
        return {L: d.qfrc_bias[self.leg_dof[L]].copy() for L in LEGS}


class StateEstimator:
    def __init__(self, dt, g=9.81):
        self.dt = dt
        self.g = g
        self.qhat = np.array([1.0, 0, 0, 0])     # body orientation
        self.p = np.zeros(3)                      # body position (world)
        self.v = np.zeros(3)                      # body velocity (world)
        self.P = np.eye(6)*1e-2
        self.gyro_bias = np.zeros(3)              # estimated gyro bias (Mahony integral)
        self.k_att = 1.0                          # attitude accel-correction gain (Mahony Kp)
        self.k_bias = 0.1                         # gyro-bias learning rate (Mahony Ki)
        self.Q = np.diag([1e-6]*3 + [1e-6]*3)    # process noise (pos, vel) - smooths IMU impact spikes
        self.rv = 1e-2                            # leg-odometry velocity meas noise
        self.rh = 1e-4                            # height meas noise

    def attitude(self, gyro, acc):
        Rhat = quat2mat(self.qhat)
        up_pred = Rhat.T @ np.array([0, 0, 1.0])         # gravity-up in body frame
        an = np.linalg.norm(acc)
        corr = np.cross(acc/an, up_pred) if an > 1e-6 else np.zeros(3)   # Mahony: cross(meas,pred)
        self.gyro_bias = self.gyro_bias - self.k_bias*corr*self.dt       # integral learns the bias
        w_eff = gyro - self.gyro_bias + self.k_att*corr                   # Mahony-style feedback
        self.qhat = quat_integrate(self.qhat, w_eff, self.dt)
        self.qhat /= np.linalg.norm(self.qhat)

    def update(self, gyro, acc, foot_body, J_body, qd_legs, stance):
        dt = self.dt
        self.attitude(gyro, acc)
        Rhat = quat2mat(self.qhat)

        # --- PREDICT: strapdown integration of the accelerometer
        a_world = Rhat @ acc + np.array([0, 0, -self.g])
        self.p = self.p + self.v*dt + 0.5*a_world*dt*dt
        self.v = self.v + a_world*dt
        F = np.eye(6); F[0:3, 3:6] = np.eye(3)*dt
        self.P = F @ self.P @ F.T + self.Q

        # --- CORRECT: leg odometry from feet in contact
        if stance:
            v_meas = np.mean([-Rhat @ (np.cross(gyro, foot_body[L]) + J_body[L] @ qd_legs[L])
                              for L in stance], axis=0)
            h_meas = np.mean([FOOT_R - (Rhat @ foot_body[L])[2] for L in stance])
            z = np.concatenate([v_meas, [h_meas]])
            H = np.zeros((4, 6)); H[0:3, 3:6] = np.eye(3); H[3, 2] = 1.0
            zhat = H @ np.concatenate([self.p, self.v])
            Rm = np.diag([self.rv, self.rv, self.rv, self.rh])
            S = H @ self.P @ H.T + Rm
            K = self.P @ H.T @ np.linalg.inv(S)
            x = np.concatenate([self.p, self.v]) + K @ (z - zhat)
            self.p, self.v = x[0:3], x[3:6]
            self.P = (np.eye(6) - K @ H) @ self.P


def euler_from_quat(q):                          # roll, pitch, yaw (rad)
    w, x, y, z = q/np.linalg.norm(q)
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.degrees([roll, pitch, yaw])


def run_check(T=8.0, acc_noise=0.0, gyro_bias=0.0):
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    wk = Walker(m)
    est = StateEstimator(m.opt.timestep)
    legkin = LegKin(m)
    reset_home(m, d)
    ai = m.sensor("acc").adr[0]
    gi = m.sensor("gyro").adr[0]
    base = wk.bal.base
    rng = np.random.default_rng(0)

    # initialize estimator at the true starting state
    com0, R0, v0, w0, _ = wk.bal.body_state(d)
    est.qhat = d.qpos[3:7].copy()
    est.p = d.xpos[base].copy()
    est.v = v0.copy()

    err_att, err_v, err_h, err_yaw = [], [], [], []
    while d.time < T:
        # control still runs on ground truth (open-loop estimator test)
        d.ctrl[:] = wk.torques(d, d.time)
        mujoco.mj_step(m, d)

        # ---- simulated hardware signals ----
        acc = d.sensordata[ai:ai+3] + acc_noise*rng.standard_normal(3)
        gyro = d.sensordata[gi:gi+3] + gyro_bias
        q = d.qpos[7:].copy()
        qd = {L: d.qvel[legkin.leg_dof[L]].copy() for L in LEGS}
        foot_body, J_body, _, _ = legkin.compute(q)
        # contact confidence: trust a foot for odometry only once it is firmly
        # planted (mid-stance), not during touchdown impact / push-off. On
        # hardware this gate would come from a foot-force threshold instead.
        stance = [L for L in LEGS for cls, s in [wk.gait(d.time, L)]
                  if cls == "stance" and 0.2 <= s <= 0.9]

        est.update(gyro, acc, foot_body, J_body, qd, stance)

        if d.time > 1.0:                                  # skip startup transient
            # ground truth
            com, R, v, w, _ = wk.bal.body_state(d)
            true_eul = euler_from_quat(d.qpos[3:7])
            est_eul = euler_from_quat(est.qhat)
            err_att.append(np.linalg.norm((est_eul - true_eul)[:2]))      # roll+pitch
            err_yaw.append(abs(est_eul[2] - true_eul[2]))
            err_v.append(np.linalg.norm(est.v - v))
            err_h.append(abs(est.p[2] - d.xpos[base][2]))

    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    print(f"estimator vs ground truth over {T:.0f}s trot "
          f"(acc_noise={acc_noise}, gyro_bias={gyro_bias}):")
    print(f"  roll/pitch error : RMS {rms(err_att):.2f} deg,  max {max(err_att):.2f} deg")
    print(f"  body velocity err: RMS {rms(err_v):.3f} m/s,  max {max(err_v):.3f} m/s")
    print(f"  height error     : RMS {1e3*rms(err_h):.1f} mm,  max {1e3*max(err_h):.1f} mm")
    print(f"  yaw drift        : {err_yaw[-1]:.2f} deg by end (unobservable w/o magnetometer)")


def closed_loop_ctrl(m, d, wk, est, legkin, ai, gi, acc_noise, gyro_bias, rng):
    """One closed-loop control step: read IMU+encoders, update the estimator,
    reconstruct the world-frame percept from estimate + kinematics, and set
    d.ctrl. Sets torques only - the caller does mj_step. Shared by the headless
    run_closed_loop and the viewer so they stay identical."""
    acc = d.sensordata[ai:ai+3] + acc_noise*rng.standard_normal(3)
    gyro = d.sensordata[gi:gi+3] + gyro_bias
    q = d.qpos[7:].copy()
    qd = {L: d.qvel[legkin.leg_dof[L]].copy() for L in LEGS}
    foot_body, J_body, hip_body, com_body = legkin.compute(q)
    grav = legkin.gravity_comp(q, est.qhat)
    stance_g = [L for L in LEGS for cls, s in [wk.gait(d.time, L)]
                if cls == "stance" and 0.2 <= s <= 0.9]
    est.update(gyro, acc, foot_body, J_body, qd, stance_g)

    Rhat = quat2mat(est.qhat)
    p = est.p
    percept = dict(
        com=p + Rhat @ com_body,
        R=Rhat,
        v=est.v.copy(),
        w=Rhat @ gyro,
        e_R=2*np.sign(est.qhat[0])*est.qhat[1:4],
        foot={L: p + Rhat @ foot_body[L] for L in LEGS},
        hip={L: p + Rhat @ hip_body[L] for L in LEGS},
        J={L: Rhat @ J_body[L] for L in LEGS},
        bias=grav,
        qd=qd,
    )
    d.ctrl[:] = wk.torques(d, d.time, percept)


def setup_closed_loop(controller=Walker):
    """Build model/data/controllers and init the estimator at the true state.
    `controller` is the walk controller class (Walker = M3/M4b; MPCWalker = M5
    full stack)."""
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    wk = controller(m)
    est = StateEstimator(m.opt.timestep)
    legkin = LegKin(m)
    reset_home(m, d)
    _, _, v0, _, _ = wk.bal.body_state(d)
    est.qhat = d.qpos[3:7].copy()
    est.p = d.xpos[wk.bal.base].copy()
    est.v = v0.copy()
    ai, gi = m.sensor("acc").adr[0], m.sensor("gyro").adr[0]
    return m, d, wk, est, legkin, ai, gi


def run_closed_loop(T=8.0, acc_noise=0.0, gyro_bias=0.0):
    """Close the control loop: the walk controller runs on the ESTIMATE, not the
    sim's ground truth. Every world quantity it needs is reconstructed from the
    estimator + leg kinematics; absolute horizontal position (which drifts and is
    unobservable) is common-mode and cancels in the relative geometry."""
    m, d, wk, est, legkin, ai, gi = setup_closed_loop()
    base = wk.bal.base
    rng = np.random.default_rng(0)
    x0 = float(d.subtree_com[base][0])

    pk_tilt, fell = 0.0, False
    ss_v, ss_tilt, ss_h, ev = [], [], [], []
    while d.time < T:
        closed_loop_ctrl(m, d, wk, est, legkin, ai, gi, acc_noise, gyro_bias, rng)
        mujoco.mj_step(m, d)

        com, R, v, w, e_R = wk.bal.body_state(d)
        tilt = np.degrees(np.linalg.norm(e_R))
        pk_tilt = max(pk_tilt, tilt)
        if d.time > 2.0:
            ss_v.append(v[0]); ss_tilt.append(tilt); ss_h.append(com[2])
            ev.append(np.linalg.norm(est.v - v))
        if com[2] < 0.15:
            fell = True
            break
    dx = float(d.subtree_com[base][0]) - x0
    rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if a else float("nan")
    print(f"CLOSED-LOOP trot on ESTIMATED state (acc_noise={acc_noise}, gyro_bias={gyro_bias}):")
    print(f"  walked {dx:.2f} m in {d.time:.1f} s, fell={fell}")
    print(f"  steady: speed {np.mean(ss_v):.2f} m/s, tilt {np.mean(ss_tilt):.1f} deg, "
          f"height {1e3*np.mean(ss_h):.0f} mm; est velocity err RMS {rms(ev):.3f} m/s")


def run_view(acc_noise=0.0, gyro_bias=0.0):
    """Watch the CLOSED-LOOP trot live: the robot walks on its own state estimate
    (no ground truth in the control path). Expect a slightly wobblier gait (~7
    deg) than `python walk.py`, which is the cost of running blind on sensors."""
    import mujoco.viewer
    m, d, wk, est, legkin, ai, gi = setup_closed_loop()
    rng = np.random.default_rng(0)
    dt = m.opt.timestep
    print(f"Viewer open. CLOSED-LOOP trot on the ESTIMATE "
          f"(acc_noise={acc_noise}, gyro_bias={gyro_bias}). Close window to stop.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            t0 = time.time()
            closed_loop_ctrl(m, d, wk, est, legkin, ai, gi, acc_noise, gyro_bias, rng)
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    if "--view" in sys.argv:
        run_view()                                       # watch the closed-loop trot
    elif "--view-noisy" in sys.argv:
        run_view(acc_noise=0.1, gyro_bias=0.005)         # watch it on realistic noisy IMU
    else:
        print("=== M4 open-loop: estimator vs ground truth (control on truth) ===")
        run_check()
        print()
        run_check(acc_noise=0.5, gyro_bias=0.01)         # even heavy noise: estimator tracks
        print("\n=== M4b closed-loop: control runs ON the estimate ===")
        run_closed_loop()                                # clean -> walks
        print()
        run_closed_loop(acc_noise=0.1, gyro_bias=0.005)  # realistic IMU -> still walks
        print()
        run_closed_loop(acc_noise=0.5, gyro_bias=0.01)   # 10x noise -> margin exceeded, falls
