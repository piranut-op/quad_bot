"""
deploy_go2.py - run the M5 MPC + M4 estimator stack on a REAL Unitree Go2.

The hardware twin of `estimator.run_closed_loop` / `closed_loop_ctrl`: the SAME
StateEstimator, the SAME LegKin, the SAME Walker/MPCWalker, the SAME percept dict
(estimator.py:251) - but every I/O goes through `go2_hw.Go2Hardware` instead of
MuJoCo `d`. The control math is byte-for-byte the sim's; only sense/act change.

    python deploy_go2.py --iface eth0 --check-map     # wiggle-test the joint map (DO THIS FIRST)
    python deploy_go2.py --iface eth0 --stand         # M2 stand & hold (first real milestone)
    python deploy_go2.py --iface eth0                 # M3 trot on the estimate
    python deploy_go2.py --iface eth0 --mpc           # M5 MPC trot on the estimate
    python deploy_go2.py --dry-run                    # no robot: exercise the loop logic offline

Flags: --vx <m/s> commanded forward speed · --duration <s> · --no-sport-disable (skip if already off)

!!! READ go2_hw.py's safety header. UNTESTED ON HARDWARE. Air needs low-level access.
    Always run on a hoist/stand first, keep the handheld remote ready as an e-stop,
    and verify the joint map (--check-map) before any gait. Aborts to motor damping
    on excessive tilt/height error.
"""
import sys
import time
import numpy as np
import mujoco

from stand_balance import SCENE, LEGS, Balancer
from walk import Walker
from srbd_mpc import MPCWalker
from estimator import StateEstimator, LegKin, quat2mat
from go2_hw import Go2Hardware

# safety envelope: bail to damping if exceeded (robot is going down)
TILT_ABORT_DEG = 35.0
HEIGHT_ABORT_M = 0.12
STAND_SETTLE_S = 2.0          # ramp into the stand before starting the gait


def _arg(flag, default):
    return type(default)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def build(controller_cls, vx):
    """Construct model constants + estimator + controller once (no live sim)."""
    m = mujoco.MjModel.from_xml_path(SCENE)
    wk = controller_cls(m)                       # Walker or MPCWalker; carries .bal, .gait, .torques
    est = StateEstimator(float(m.opt.timestep))  # SAME dt the controller's gains assume
    legkin = LegKin(m)
    wk_set_vcmd(wk, vx)
    return m, wk, est, legkin


def wk_set_vcmd(wk, vx):
    """Override the module-level commanded velocity used by walk/srbd_mpc.
    walk.V_DES is read inside stance_forces/torques; set it for the run."""
    import walk
    walk.V_DES = np.array([vx, 0.0])


def init_estimator(est, hw, q):
    """Seed the estimator. Hardware has no ground truth, so: attitude from the
    robot's own IMU quaternion, height from STAND_H, velocity zero. The Mahony +
    KF then take over from these and the live IMU/encoder/contact stream."""
    from stand_balance import STAND_H
    est.qhat = hw.imu_quat()
    est.qhat = est.qhat / np.linalg.norm(est.qhat)
    est.p = np.array([0.0, 0.0, STAND_H])
    est.v = np.zeros(3)


def control_step(hw, wk, est, legkin, t, contact_mode):
    """One closed-loop tick: read -> estimate -> percept -> torque -> send.
    Mirrors estimator.closed_loop_ctrl (estimator.py:234) exactly, including a SINGLE
    legkin.compute() per tick. Returns the percept for monitoring."""
    acc, gyro, q, qd, contact_hw, _ = hw.read()
    foot_body, J_body, hip_body, com_body = legkin.compute(q)   # one FK per tick

    # contact for leg odometry: gait-schedule gate (verified in sim) or foot force.
    if contact_mode == "force":
        stance = contact_hw
    else:  # "gait" - reproduce closed_loop_ctrl exactly: firm mid-stance only
        stance = [L for L in LEGS for cls, s in [wk.gait(t, L)]
                  if cls == "stance" and 0.2 <= s <= 0.9]

    est.update(gyro, acc, foot_body, J_body, qd, stance)
    grav = legkin.gravity_comp(q, est.qhat)
    Rhat = quat2mat(est.qhat)
    p = est.p
    percept = dict(                              # IDENTICAL keys to closed_loop_ctrl
        com=p + Rhat @ com_body, R=Rhat, v=est.v.copy(), w=Rhat @ gyro,
        e_R=2*np.sign(est.qhat[0])*est.qhat[1:4],
        foot={L: p + Rhat @ foot_body[L] for L in LEGS},
        hip={L: p + Rhat @ hip_body[L] for L in LEGS},
        J={L: Rhat @ J_body[L] for L in LEGS},
        bias=grav, qd=qd,
    )
    tau = wk.torques(None, t, percept)           # d=None: percept path never touches sim
    hw.send_torque(tau)
    return percept


def run(controller_cls, iface, vx, duration, dry_run, do_sport_disable, contact_mode):
    m, wk, est, legkin = build(controller_cls, vx)
    dt = float(m.opt.timestep)
    hw = Go2Hardware(iface, dry_run=dry_run)

    if do_sport_disable:
        print("disabling sport mode (robot will stand down)...")
        hw.disable_sport_mode()

    # seed estimator from the first real packet
    _, _, q0, _, _, _ = hw.read()
    init_estimator(est, hw, q0)

    name = controller_cls.__name__
    print(f"starting {name} @ {round(1/dt)} Hz, vx={vx} m/s, contact={contact_mode}. "
          f"Ctrl-C or remote e-stop to abort.")
    t_start = time.monotonic()
    try:
        while True:
            t = time.monotonic() - t_start
            if duration and t > duration:
                break
            tick = time.monotonic()
            percept = control_step(hw, wk, est, legkin, t, contact_mode)

            # --- safety: estimated tilt + height ---
            tilt = np.degrees(np.linalg.norm(percept["e_R"]))
            if tilt > TILT_ABORT_DEG or percept["com"][2] < HEIGHT_ABORT_M:
                print(f"ABORT @ t={t:.2f}s: tilt {tilt:.1f} deg, height "
                      f"{percept['com'][2]*1e3:.0f} mm -> damping")
                hw.damping()
                return
            # pace the loop to the model timestep (matches the controller's gains)
            time.sleep(max(0.0, dt - (time.monotonic() - tick)))
            if dry_run and t > 0.05:
                print("dry-run: loop logic OK (percept keys: "
                      f"{sorted(percept)}); stopping.")
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        hw.damping()
        print("motors set to damping (safe). done.")


def main():
    iface = _arg("--iface", "eth0")
    vx = _arg("--vx", 0.3)
    duration = _arg("--duration", 0.0)         # 0 = run until interrupted
    dry_run = "--dry-run" in sys.argv
    do_sport_disable = "--no-sport-disable" not in sys.argv and not dry_run
    contact_mode = "force" if "--contact-force" in sys.argv else "gait"

    if "--check-map" in sys.argv:
        hw = Go2Hardware(iface, dry_run=dry_run)
        if not dry_run:
            hw.disable_sport_mode()
        hw.verify_joint_map()
        return

    if "--stand" in sys.argv:
        # M2: stand & hold. Balancer reads ground truth in sim; on hardware we run
        # the same wrench->GRF->J^T via the estimator percept. Use the Walker stack
        # but command zero velocity so it just holds the stand (no stepping).
        run(Walker, iface, 0.0, duration, dry_run, do_sport_disable, contact_mode)
        return

    controller_cls = MPCWalker if "--mpc" in sys.argv else Walker
    run(controller_cls, iface, vx, duration, dry_run, do_sport_disable, contact_mode)


if __name__ == "__main__":
    main()
