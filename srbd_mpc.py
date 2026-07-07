"""
Milestone 5 - convex MPC for dynamic locomotion (Go2, MuJoCo). The end goal.

    python srbd_mpc.py --check     # headless: trot under MPC, speed/tilt metrics
    python srbd_mpc.py --view      # watch it
    python srbd_mpc.py --selftest  # QP sanity checks (standing -> mg/4 per foot)

Replaces M2's one-shot static force `distribute()` with a PREDICTIVE QP over a
horizon. The robot is modelled as a SINGLE RIGID BODY (the MIT Cheetah convex
MPC, Di Carlo et al. 2018): mass + composite inertia, legs are massless force
vectors. State x = [theta, p, omega, v, g] in R^13 (gravity augmented so the
dynamics are linear). Over an N-step horizon the QP chooses ground reaction
forces f_i that:
    minimise   sum ||x_k - x_ref||_Q^2  +  sum ||u_k||_R^2
    s.t.       x_{k+1} = A x_k + B u_k          (SRBD dynamics)
               friction cone |f_xy| <= mu f_z,  0 <= f_z <= f_max
               swing-foot forces = 0            (from the gait contact schedule)
The first step's stance forces are mapped to joint torques with tau = -J^T f
(the same M2 mapping); swing legs + gait are inherited unchanged from M3.

Why it beats the M3 heuristic: it plans forces over the future contact schedule
instead of just balancing the instantaneous PD wrench, so it tracks commanded
velocity and stays level through the trot's two-foot phases with look-ahead.
"""
import sys
import time
import numpy as np
import scipy.sparse as sp
import osqp
import mujoco
from stand_balance import LEGS, reset_home, skew
from walk import (Walker, SCENE, T_GAIT, DUTY, V_DES, V_RAMP, WALK_H, TD_Z, K_RB)

# --- MPC config ---------------------------------------------------------------
N_HORIZON = 10
DT_MPC = 0.03                                   # s per horizon step (0.3 s look-ahead)
MU = 0.5                                         # friction coefficient
F_MAX = 250.0                                    # per-foot max normal force (N)
MPC_EVERY = 10                                   # re-solve the QP every K control steps
# state weights: [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
Q_DIAG = np.array([120, 120, 120,  0, 0, 2000,  1, 1, 1,  12, 12, 12,  0], float)
R_FORCE = 1e-4                                    # force-magnitude weight (low droop needs high Qz/Rf ratio)


def Rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def composite_inertia(m, d):
    """Whole-robot mass, COM, and rotational inertia about the COM (world frame)."""
    M, C = 0.0, np.zeros(3)
    for i in range(1, m.nbody):
        M += m.body_mass[i]
        C += m.body_mass[i]*d.xipos[i]
    C /= M
    I = np.zeros((3, 3))
    for i in range(1, m.nbody):
        mi = m.body_mass[i]
        if mi < 1e-9:
            continue
        Ri = d.ximat[i].reshape(3, 3)
        Ii = Ri @ np.diag(m.body_inertia[i]) @ Ri.T
        r = d.xipos[i] - C
        I += Ii + mi*(r @ r*np.eye(3) - np.outer(r, r))
    return M, C, I


def euler_zyx(R):
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


class SRBDMPC:
    """Builds and solves the sparse convex MPC QP."""
    def __init__(self, mass, I_body):
        self.m = mass
        self.I_body = I_body
        self.N = N_HORIZON
        self.nx, self.nu = 13, 12

    def _dynamics(self, psi, r_feet):
        A = np.zeros((13, 13))
        A[0:3, 6:9] = Rz(psi).T
        A[3:6, 9:12] = np.eye(3)
        A[11, 12] = 1.0                          # v_z += g (augmented gravity state)
        Iw = Rz(psi) @ self.I_body @ Rz(psi).T
        Iw_inv = np.linalg.inv(Iw)
        B = np.zeros((13, 12))
        for i in range(4):
            B[6:9, 3*i:3*i+3] = Iw_inv @ skew(r_feet[i])
            B[9:12, 3*i:3*i+3] = np.eye(3)/self.m
        Ad = np.eye(13) + A*DT_MPC
        Bd = B*DT_MPC
        return Ad, Bd

    def solve(self, x0, psi, r_feet, contact, x_ref):
        """x0 (13), yaw psi, r_feet (4x3 foot-minus-COM), contact (N x 4 bool),
        x_ref (13). Returns first-step forces (4x3)."""
        N, nx, nu = self.N, self.nx, self.nu
        Ad, Bd = self._dynamics(psi, r_feet)
        nz = N*nx + N*nu                          # [x_1..x_N, u_0..u_{N-1}]
        ix = lambda k: slice((k-1)*nx, k*nx)      # x_k, k=1..N
        iu = lambda k: slice(N*nx + k*nu, N*nx + (k+1)*nu)   # u_k, k=0..N-1

        # --- cost ---
        P = np.zeros((nz, nz)); q = np.zeros(nz)
        Q = np.diag(Q_DIAG)
        for k in range(1, N+1):
            P[ix(k), ix(k)] = 2*Q
            q[ix(k)] = -2*Q @ x_ref
        for k in range(N):
            P[iu(k), iu(k)] = 2*R_FORCE*np.eye(nu)

        # --- dynamics equality: x_{k+1} = Ad x_k + Bd u_k ---
        Aeq = np.zeros((N*nx, nz)); beq = np.zeros(N*nx)
        for k in range(N):                        # row block k -> x_{k+1}
            row = slice(k*nx, (k+1)*nx)
            Aeq[row, ix(k+1)] = np.eye(nx)
            Aeq[row, iu(k)] = -Bd
            if k == 0:
                beq[row] = Ad @ x0
            else:
                Aeq[row, ix(k)] = -Ad
        # --- force inequalities (friction cone + unilateral) ---
        rows = []
        lo, hi = [], []
        for k in range(N):
            for i in range(4):
                base = N*nx + k*nu + 3*i
                fmax = F_MAX if contact[k, i] else 0.0
                for cx, cz, hib in [([1, 0, -MU], 0.0, 0.0),    # fx - mu fz <= 0
                                    ([-1, 0, -MU], 0.0, 0.0),   # -fx - mu fz <= 0
                                    ([0, 1, -MU], 0.0, 0.0),    # fy - mu fz <= 0
                                    ([0, -1, -MU], 0.0, 0.0)]:  # -fy - mu fz <= 0
                    r = np.zeros(nz); r[base:base+3] = cx
                    rows.append(r); lo.append(-np.inf); hi.append(hib)
                r = np.zeros(nz); r[base+2] = 1.0               # 0 <= fz <= fmax
                rows.append(r); lo.append(0.0); hi.append(fmax)
        Aineq = np.array(rows) if rows else np.zeros((0, nz))

        Acon = sp.csc_matrix(np.vstack([Aeq, Aineq]))
        l = np.concatenate([beq, np.array(lo)])
        u = np.concatenate([beq, np.array(hi)])
        prob = osqp.OSQP()
        prob.setup(sp.csc_matrix(P), q, Acon, l, u, verbose=False,
                   eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, polish=False)
        res = prob.solve()
        if res.info.status_val not in (1, 2):     # solved / solved-inaccurate
            return None
        u0 = res.x[N*nx: N*nx + nu]
        return u0.reshape(4, 3)


class MPCWalker(Walker):
    """Walk controller with the M5 MPC for stance forces (everything else from M3)."""
    def __init__(self, m):
        super().__init__(m)
        d0 = mujoco.MjData(m)                     # nominal config for the composite inertia
        mujoco.mj_resetDataKeyframe(m, d0, m.key("home").id)
        mujoco.mj_forward(m, d0)
        _, _, I_body = composite_inertia(m, d0)
        self.mass = m.body_subtreemass[self.bal.base]
        self.mpc = SRBDMPC(self.mass, I_body)
        self._k = 0
        self._f_cache = {L: np.zeros(3) for L in LEGS}

    def _contact_schedule(self, t):
        sched = np.zeros((N_HORIZON, 4), bool)
        for k in range(N_HORIZON):
            tk = t + k*DT_MPC
            for i, L in enumerate(LEGS):
                sched[k, i] = self.gait(tk, L)[0] == "stance"
        return sched

    def stance_forces(self, t, P, stance):
        f = {L: np.zeros(3) for L in LEGS}
        if not stance:
            return f
        if self._k % MPC_EVERY == 0:              # re-solve the QP (decimated)
            com, R, v, w = P["com"], P["R"], P["v"], P["w"]
            psi = euler_zyx(R)[2]
            v_cmd = V_DES * min(1.0, t/V_RAMP)
            # foot positions relative to COM: stance->current, swing->Raibert foothold
            r_feet = np.zeros((4, 3))
            for i, L in enumerate(LEGS):
                if self.gait(t, L)[0] == "stance":
                    r_feet[i] = P["foot"][L] - com
                else:
                    hip = P["hip"][L]
                    r_feet[i] = np.array([hip[0] + 0.5*DUTY*T_GAIT*v[0] - com[0],
                                          hip[1] + 0.5*DUTY*T_GAIT*v[1] - com[1],
                                          TD_Z - com[2]])
            x0 = np.concatenate([euler_zyx(R), com, w, v, [-9.81]])
            x_ref = np.array([0, 0, psi, com[0], com[1], WALK_H,
                              0, 0, 0, v_cmd[0], v_cmd[1], 0, -9.81])
            sol = self.mpc.solve(x0, psi, r_feet, self._contact_schedule(t), x_ref)
            if sol is not None:
                for i, L in enumerate(LEGS):
                    self._f_cache[L] = sol[i]
        self._k += 1
        for L in stance:
            f[L] = self._f_cache[L]
        return f


# -----------------------------------------------------------------------------
def selftest():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    reset_home(m, d)
    mass, C, I_body = composite_inertia(m, d)
    print(f"mass {mass:.2f} kg, inertia diag {np.round(np.diag(I_body),3)}")
    mpc = SRBDMPC(mass, I_body)
    # standing: level, zero velocity, 4 symmetric feet, all in contact
    com = np.array([0, 0, WALK_H])
    r_feet = np.array([[0.19, 0.13, -WALK_H], [0.19, -0.13, -WALK_H],
                       [-0.19, 0.13, -WALK_H], [-0.19, -0.13, -WALK_H]])
    contact = np.ones((N_HORIZON, 4), bool)
    x0 = np.concatenate([[0, 0, 0], com, [0, 0, 0], [0, 0, 0], [-9.81]])
    x_ref = np.array([0, 0, 0, 0, 0, WALK_H, 0, 0, 0, 0, 0, 0, -9.81])
    f = mpc.solve(x0, 0.0, r_feet, contact, x_ref)
    print("standing forces per foot (N):")
    for L, fi in zip(LEGS, f):
        print(f"  {L}: {np.round(fi,1)}")
    print(f"  sum fz = {f[:,2].sum():.1f} N  (expect ~mg = {mass*9.81:.1f})")
    print(f"  mean fz = {f[:,2].mean():.1f} N  (expect ~mg/4 = {mass*9.81/4:.1f})")


def run_check(T=8.0):
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    wk = MPCWalker(m)
    reset_home(m, d)
    base = wk.bal.base
    x0 = float(d.subtree_com[base][0])
    pk_tilt, fell = 0.0, False
    ss_v, ss_tilt, ss_h, ss_tau = [], [], [], 0.0
    t_wall = time.time()
    while d.time < T:
        d.ctrl[:] = wk.torques(d, d.time)
        mujoco.mj_step(m, d)
        com, R, v, w, e_R = wk.bal.body_state(d)
        tilt = np.degrees(np.linalg.norm(e_R))
        pk_tilt = max(pk_tilt, tilt)
        if d.time > 2.0:
            ss_v.append(v[0]); ss_tilt.append(tilt); ss_h.append(com[2])
            ss_tau = max(ss_tau, np.abs(d.ctrl).max())
        if com[2] < 0.15:
            fell = True
            break
    dx = float(d.subtree_com[base][0]) - x0
    print(f"MPC trot: walked {dx:.2f} m in {d.time:.1f} s, fell={fell} "
          f"({(time.time()-t_wall):.1f}s wall)")
    print(f"  steady (t>2s): speed {np.mean(ss_v):.2f} m/s (cmd {V_DES[0]:.1f}), "
          f"tilt {np.mean(ss_tilt):.1f} deg, height {1e3*np.mean(ss_h):.0f} mm, peak tau {ss_tau:.1f} Nm")
    print(f"  startup peak tilt {pk_tilt:.1f} deg")


def run_view():
    import mujoco.viewer
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    wk = MPCWalker(m)
    reset_home(m, d)
    dt = m.opt.timestep
    print(f"Viewer open. MPC trot at {V_DES[0]:.1f} m/s. Close window to stop.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            t0 = time.time()
            d.ctrl[:] = wk.torques(d, d.time)
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


def run_full_stack(T=8.0, acc_noise=0.0, gyro_bias=0.0):
    """FULL STACK: M5 MPC + M3 swing/gait running on the M4 ESTIMATE (no ground
    truth anywhere in the control path). The complete hardware-faithful controller
    - the configuration that will actually ship on the robot."""
    import estimator as E
    m, d, wk, est, legkin, ai, gi = E.setup_closed_loop(MPCWalker)
    base = wk.bal.base
    rng = np.random.default_rng(0)
    x0 = float(d.subtree_com[base][0])
    pk_tilt, fell = 0.0, False
    ss_v, ss_tilt, ss_h, ev = [], [], [], []
    t_wall = time.time()
    while d.time < T:
        E.closed_loop_ctrl(m, d, wk, est, legkin, ai, gi, acc_noise, gyro_bias, rng)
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
    print(f"FULL STACK (M4 estimator + M5 MPC), acc_noise={acc_noise}, gyro_bias={gyro_bias}:")
    print(f"  walked {dx:.2f} m in {d.time:.1f} s, fell={fell} ({time.time()-t_wall:.1f}s wall)")
    print(f"  steady: speed {np.mean(ss_v):.2f} m/s (cmd {V_DES[0]:.1f}), tilt {np.mean(ss_tilt):.1f} deg, "
          f"height {1e3*np.mean(ss_h):.0f} mm; est vel err RMS {rms(ev):.3f} m/s")


def run_full_stack_view(acc_noise=0.0, gyro_bias=0.0):
    import mujoco.viewer
    import estimator as E
    m, d, wk, est, legkin, ai, gi = E.setup_closed_loop(MPCWalker)
    rng = np.random.default_rng(0)
    dt = m.opt.timestep
    print("Viewer: FULL STACK - MPC running on the state estimate. Close window to stop.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            t0 = time.time()
            E.closed_loop_ctrl(m, d, wk, est, legkin, ai, gi, acc_noise, gyro_bias, rng)
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--view" in sys.argv:
        run_view()
    elif "--fullstack-view" in sys.argv:
        run_full_stack_view()
    elif "--fullstack" in sys.argv:
        run_full_stack()                                 # clean
        print()
        run_full_stack(acc_noise=0.1, gyro_bias=0.005)   # realistic IMU
    else:
        run_check()
