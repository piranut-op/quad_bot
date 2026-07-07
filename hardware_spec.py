"""
Track C - read the actuator spec off the sim. Runs the MPC trot across a range
of speeds (plus a demanding push scenario) and logs, per joint TYPE (abduction /
hip / knee), the envelope a real motor must cover:

    peak |torque|   -> motor peak torque
    peak |speed|    -> motor speed (Kv) at the joint
    peak |power|    -> driver / phase-current rating
    RMS power       -> continuous (thermal) rating + battery draw

    python hardware_spec.py

Numbers are for the 15.2 kg Go2-class model. Torque scales ~linearly with robot
mass: a lighter build (e.g. 9 kg Mini-Cheetah class) needs ~0.6x these.
"""
import numpy as np
import mujoco
import srbd_mpc as S
import walk
from stand_balance import reset_home

# actuator/qvel indices per joint type (order FL,FR,RL,RR x hip=abad,thigh=hip,calf=knee)
CTRL = {"abduction": [0, 3, 6, 9], "hip": [1, 4, 7, 10], "knee": [2, 5, 8, 11]}
QVEL = {"abduction": [6, 9, 12, 15], "hip": [7, 10, 13, 16], "knee": [8, 11, 14, 17]}
GEAR_RATIO_GUESS = 1.0          # sim joints are gear=1 (direct); real QDD ~6-9:1 internal
MARGIN = 1.5                    # design margin over observed peak


def run_condition(vx, push=0.0, T=6.0):
    walk.V_DES = np.array([vx, 0.0]); S.V_DES = np.array([vx, 0.0])
    m = mujoco.MjModel.from_xml_path(S.SCENE)
    d = mujoco.MjData(m)
    wk = S.MPCWalker(m)
    reset_home(m, d)
    base = wk.bal.base
    rng = np.random.default_rng(0)
    rec = {jt: {"tau": [], "qd": [], "pwr": []} for jt in CTRL}
    tot_pwr = []
    nxt = 1.5
    while d.time < T:
        tau = wk.torques(d, d.time)
        if push > 0 and nxt <= d.time < nxt + 0.1:
            d.xfrc_applied[base, 0] = push*(1 if int(nxt) % 2 else -1)
        elif d.time >= nxt + 0.1:
            d.xfrc_applied[base, :3] = 0; nxt = d.time + 1.5
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        if d.time > 1.0:
            step_pwr = 0.0
            for jt in CTRL:
                t = np.abs(d.ctrl[CTRL[jt]])
                q = np.abs(d.qvel[QVEL[jt]])
                p = t*q
                rec[jt]["tau"].append(t.max())
                rec[jt]["qd"].append(q.max())
                rec[jt]["pwr"].append(p.max())
                step_pwr += (np.abs(d.ctrl[CTRL[jt]])*np.abs(d.qvel[QVEL[jt]])).sum()
            tot_pwr.append(step_pwr)
    return rec, tot_pwr


def main():
    conditions = [("trot 0.2 m/s", 0.2, 0), ("trot 0.3", 0.3, 0), ("trot 0.4", 0.4, 0),
                  ("trot 0.5", 0.5, 0), ("trot 0.4 + 50N pushes", 0.4, 50)]
    env = {jt: {"tau": 0.0, "qd": 0.0, "pwr": 0.0} for jt in CTRL}
    all_tot = []
    print("per-condition peak knee torque (Nm):")
    for name, vx, push in conditions:
        rec, tot = run_condition(vx, push)
        for jt in CTRL:
            env[jt]["tau"] = max(env[jt]["tau"], max(rec[jt]["tau"]))
            env[jt]["qd"] = max(env[jt]["qd"], max(rec[jt]["qd"]))
            env[jt]["pwr"] = max(env[jt]["pwr"], max(rec[jt]["pwr"]))
        all_tot += tot
        print(f"  {name:24s}: {max(rec['knee']['tau']):.1f}")

    print("\n=== ENVELOPE (max over all conditions) — what each joint must deliver ===")
    print(f"{'joint':10s} {'peak torque':>12s} {'peak speed':>12s} {'peak speed':>12s} {'peak power':>11s}")
    print(f"{'':10s} {'(Nm)':>12s} {'(rad/s)':>12s} {'(rpm)':>12s} {'(W)':>11s}")
    for jt in ("abduction", "hip", "knee"):
        e = env[jt]
        print(f"{jt:10s} {e['tau']:12.1f} {e['qd']:12.1f} {e['qd']*9.55:12.0f} {e['pwr']:11.0f}")

    print(f"\n=== MOTOR SPEC (envelope x {MARGIN} design margin) ===")
    for jt in ("abduction", "hip", "knee"):
        e = env[jt]
        print(f"  {jt:10s}: >= {e['tau']*MARGIN:4.0f} Nm peak,  >= {e['qd']*MARGIN*9.55:4.0f} rpm,  >= {e['pwr']*MARGIN:4.0f} W")

    tot = np.array(all_tot)
    mech_mean, mech_peak = tot.mean(), tot.max()
    eta = 0.6                                       # QDD electrical efficiency (mech->elec, w/ holding I2R)
    elec_mean = mech_mean/eta
    print(f"\n=== POWER & BATTERY ===")
    print(f"  total mechanical power: mean {mech_mean:.0f} W, peak {mech_peak:.0f} W")
    print(f"  est. electrical draw (eta={eta}): mean ~{elec_mean:.0f} W")
    for minutes in (15, 30):
        wh = elec_mean*minutes/60                   # 6S Li-ion ~22.2 V nominal
        print(f"  {minutes} min runtime -> {wh:.0f} Wh  (~6S {wh/22.2:.1f} Ah pack)")


if __name__ == "__main__":
    main()
