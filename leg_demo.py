"""
Milestone 1 - single leg in MuJoCo: closed-form IK + impedance control.

    python leg_demo.py

A 3-DOF leg traces a circle with its foot. The control law is exactly
DAMIAO MIT mode:

    tau = kp*(q_des - q) + kd*(qd_des - qd) + tau_ff

Here we compute tau ourselves and feed it to MuJoCo. On the real arm/leg the
motor firmware computes this same equation - you just send q_des, qd_des,
kp, kd, tau_ff over CAN-FD. Sim controller == hardware interface.
"""
import os, time
import numpy as np
import mujoco
import mujoco.viewer

L1, L2 = 0.20, 0.20          # thigh, calf length (m) -- must match single_leg.xml
BASE_Z = 0.6                 # hip mount height in the model (for reference)

# --- joint-space impedance gains (your kp, kd): abad, hip, knee ---------------
KP = np.array([80.0, 120.0, 120.0])
KD = np.array([ 2.0,   3.0,   3.0])


def leg_ik(px, py, pz, l1=L1, l2=L2, knee_back=True):
    """Foot position in the HIP frame -> [abad, hip, knee] angles. Closed form.

    Verified against MuJoCo FK to <1e-6 m. Two steps:
      1) ab/ad rotates the leg plane sideways  -> alpha from (py, pz)
      2) collapse into the sagittal plane and solve the planar 2R (thigh+knee),
         exactly like a SCARA 2R: law of cosines for the knee, atan2 for the hip.
    """
    a = np.hypot(py, pz)                       # radial distance in the y-z plane
    alpha = np.arctan2(py, -pz)               # ab/ad angle
    X, Z = px, -a                              # planar target (Z < 0 = foot below)

    c2 = np.clip((X*X + Z*Z - l1*l1 - l2*l2) / (2.0*l1*l2), -1.0, 1.0)
    th2 = -np.arccos(c2) if knee_back else np.arccos(c2)   # knee branch choice
    k1, k2 = l1 + l2*np.cos(th2), l2*np.sin(th2)
    th1 = np.arctan2(-k1*X + k2*Z, -k2*X - k1*Z)
    return np.array([alpha, th1, th2])


def foot_target(t):
    """Foot trajectory in the HIP frame: a sagittal circle + gentle side sway."""
    w = 2.0*np.pi / 3.0                        # 3 s per loop
    return np.array([0.06*np.cos(w*t),
                     0.05*np.sin(0.7*w*t),
                     -0.30 + 0.06*np.sin(w*t)])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    model = mujoco.MjModel.from_xml_path(os.path.join(here, "single_leg.xml"))
    data = mujoco.MjData(model)
    dt = model.opt.timestep

    # start already on the trajectory so the leg doesn't snap at launch
    data.qpos[:] = leg_ik(*foot_target(0.0))
    mujoco.mj_forward(model, data)
    q_prev = leg_ik(*foot_target(0.0))

    print("MuJoCo viewer opening - close the window to stop.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            t = data.time

            q_des = leg_ik(*foot_target(t))
            qd_des = (q_des - q_prev) / dt         # velocity feedforward (qd_des)
            q_prev = q_des

            # MIT-mode law. data.qfrc_bias = gravity + Coriolis -> this is tau_ff.
            tau = KP*(q_des - data.qpos) + KD*(qd_des - data.qvel) + data.qfrc_bias
            data.ctrl[:] = np.clip(tau, -30.0, 30.0)

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - step_start)))   # real-time


if __name__ == "__main__":
    main()
