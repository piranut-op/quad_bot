"""
Track B - sim-to-real robustness: stress the controller until it breaks, and
turn each breaking point into a HARDWARE REQUIREMENT.

    python robustness.py            # run all three studies
    python robustness.py --latency  # control-latency sweep only
    python robustness.py --actuator # motor-bandwidth sweep only
    python robustness.py --random   # domain randomization only

The idealized sim hides the three things that most often break sim-to-real:
  1. CONTROL LATENCY   - sense->compute->CAN->motor takes time; the torque applied
     now was computed from an older state. Sweep -> max tolerable loop delay =
     your real-time / CAN-FD timing budget.
  2. ACTUATOR BANDWIDTH - a real motor can't change torque instantly (first-order
     current loop). Sweep the lag time-constant -> min motor bandwidth.
  3. MODEL ERROR        - the controller's model is never the real robot. Randomize
     payload, friction, sensor noise, and pushes -> survival rate = robustness
     margin against the inevitable real-world mismatch.

Latency + actuator are tested on the MPC (ground truth) to isolate the low-level
effect; domain randomization is tested on the FULL STACK (MPC on the estimate),
the configuration that actually ships.
"""
import sys
import numpy as np
import mujoco
import srbd_mpc as S
import estimator as E
from stand_balance import reset_home
from walk import LEGS, V_DES

FOOT_GEOMS = LEGS


class Actuator:
    """Models the real torque path: pure transport delay (latency) + first-order
    bandwidth lag. tau_applied lags the controller's command."""
    def __init__(self, nu, dt, latency_ms=0.0, lag_ms=0.0):
        self.dt = dt
        self.delay = int(round(latency_ms*1e-3/dt))
        self.buf = [np.zeros(nu) for _ in range(self.delay)]
        self.lag = lag_ms*1e-3
        self.tau = np.zeros(nu)

    def step(self, cmd):
        if self.delay > 0:
            self.buf.append(cmd.copy())
            cmd = self.buf.pop(0)
        if self.lag > 0:
            self.tau = self.tau + (cmd - self.tau)*(self.dt/self.lag)
        else:
            self.tau = np.array(cmd)
        return self.tau


def set_friction(m, mu):
    for g in [m.geom("floor").id] + [m.geom(L).id for L in FOOT_GEOMS]:
        m.geom_friction[g, 0] = mu


def trial_mpc(latency_ms=0.0, lag_ms=0.0, friction=None, payload=0.0,
              push=0.0, acc_noise=0.0, gyro_bias=0.0, full_stack=False, T=6.0, seed=0):
    """One trial. full_stack=False -> MPC on ground truth; True -> MPC on the M4
    estimate. Returns (distance, fell, mean_tilt, mean_speed)."""
    if full_stack:
        m, d, wk, est, legkin, ai, gi = E.setup_closed_loop(S.MPCWalker)
    else:
        m = mujoco.MjModel.from_xml_path(S.SCENE)
        d = mujoco.MjData(m)
        wk = S.MPCWalker(m)
        reset_home(m, d)
    if friction is not None:
        set_friction(m, friction)
    base = wk.bal.base
    act = Actuator(m.nu, m.opt.timestep, latency_ms, lag_ms)
    rng = np.random.default_rng(seed)
    tilts, speeds = [], []
    fell = False
    next_push = 1.5 + rng.uniform(0, 1.0) if push > 0 else 1e9
    while d.time < T:
        if full_stack:
            E.closed_loop_ctrl(m, d, wk, est, legkin, ai, gi, acc_noise, gyro_bias, rng)
            tau = d.ctrl.copy()
        else:
            tau = wk.torques(d, d.time)
        # disturbances applied to the trunk
        fz = -payload*9.81
        fx = 0.0
        if d.time >= next_push and d.time < next_push + 0.1:
            fx = push*(1 if int(next_push) % 2 else -1)
        elif d.time >= next_push + 0.1:
            next_push = d.time + 1.5 + rng.uniform(0, 1.0)
        d.xfrc_applied[base, :3] = [fx, 0.0, fz]
        d.ctrl[:] = act.step(tau)
        mujoco.mj_step(m, d)
        com, R, v, w, e_R = wk.bal.body_state(d)
        if d.time > 2.0:
            tilts.append(np.degrees(np.linalg.norm(e_R))); speeds.append(v[0])
        if com[2] < 0.15:
            fell = True
            break
    return (float(d.subtree_com[base][0]),
            fell, float(np.mean(tilts)) if tilts else 99.0,
            float(np.mean(speeds)) if speeds else 0.0)


def study_latency():
    print("=== 1. CONTROL LATENCY (MPC on truth) -> sets the loop/CAN-FD timing budget ===")
    print("  latency  | walks? | tilt | note")
    last_ok = 0
    for ms in [0, 2, 5, 10, 15, 20, 22, 26, 30]:
        dx, fell, tilt, spd = trial_mpc(latency_ms=ms)
        ok = not fell
        if ok:
            last_ok = ms
        print(f"   {ms:2d} ms   |  {'yes' if ok else 'NO ':3} {'    ' if ok else '(fell)'} | {tilt:4.1f} |")
    print(f"  -> REQUIREMENT: keep total sense->act latency under ~{last_ok} ms.\n")


def study_actuator():
    print("=== 2. ACTUATOR BANDWIDTH (MPC on truth) -> sets min motor torque bandwidth ===")
    print("  lag tau  | ~bandwidth | walks? | tilt")
    last_ok = 0
    for ms in [0, 5, 10, 20, 40, 70, 100]:
        dx, fell, tilt, spd = trial_mpc(lag_ms=ms)
        ok = not fell
        if ok:
            last_ok = ms
        bw = 1e3/(2*np.pi*ms) if ms > 0 else np.inf
        bws = "inf " if ms == 0 else f"{bw:4.0f} Hz"
        print(f"   {ms:2d} ms   |  {bws}   |  {'yes' if ok else 'NO ':3}{'' if ok else '(fell)'} | {tilt:4.1f}")
    bw_req = 1e3/(2*np.pi*last_ok) if last_ok > 0 else np.inf
    print(f"  -> REQUIREMENT: motor torque time-constant <= ~{last_ok} ms (bandwidth >= ~{bw_req:.0f} Hz).\n")


def study_random(n=12):
    print(f"=== 3. DOMAIN RANDOMIZATION ({n} trials, FULL STACK = MPC on estimate) -> robustness margin ===")
    rng = np.random.default_rng(1)
    survived = 0
    tilts = []
    for i in range(n):
        p = {
            "payload": rng.uniform(0, 3.0),          # kg of unmodeled load on the trunk
            "friction": rng.uniform(0.4, 1.0),       # foot/floor mu (controller assumes 0.5)
            "acc_noise": rng.uniform(0, 0.15),       # IMU accel noise
            "gyro_bias": rng.uniform(-0.008, 0.008), # IMU gyro bias
            "latency_ms": rng.uniform(0, 3.0),       # control delay
            "push": rng.uniform(0, 60.0),            # random sideways shoves (N, 0.1 s)
        }
        dx, fell, tilt, spd = trial_mpc(full_stack=True, seed=i, T=6.0, **p)
        survived += not fell
        if not fell:
            tilts.append(tilt)
        tag = "ok " if not fell else "FELL"
        print(f"  trial {i:2d}: {tag} | payload {p['payload']:.1f}kg mu {p['friction']:.2f} "
              f"accN {p['acc_noise']:.2f} bias {p['gyro_bias']:+.3f} lat {p['latency_ms']:.1f}ms "
              f"push {p['push']:.0f}N | tilt {tilt:4.1f} spd {spd:.2f}")
    print(f"  -> SURVIVAL {survived}/{n} = {100*survived/n:.0f}%; "
          f"mean tilt of survivors {np.mean(tilts) if tilts else float('nan'):.1f} deg.")
    print("     (each survivor walked through unmodeled payload + wrong friction + IMU noise + shoves.)\n")


if __name__ == "__main__":
    if "--latency" in sys.argv:
        study_latency()
    elif "--actuator" in sys.argv:
        study_actuator()
    elif "--random" in sys.argv:
        study_random()
    else:
        study_latency()
        study_actuator()
        study_random()
