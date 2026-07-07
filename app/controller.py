"""AppWalker - thin wrapper over the existing TeleopWalker (M3 gait controller).

The gait/swing/turning code is NOT touched. AppWalker only:
  * overrides the ONE sanctioned extension point `stance_forces` to use an
    adjustable body HEIGHT and a roll/pitch/yaw POSE offset instead of the fixed
    WALK_H / level reference (the spec explicitly allows body-pose offsets as a
    wrapper);
  * adds a "stand" mode where every foot is a stance foot (no stepping) so the
    robot holds still - this is the M2 static balance recovered as a special case,
    reusing the very same force engine.

Everything else (Raibert foothold, swing impedance, Jacobian-transpose mapping,
gait library, turning) is inherited unchanged from TeleopWalker.
"""
import numpy as np
from teleop import TeleopWalker, wrap
from walk import KP_Z, KD_Z, KI_Z, KV_XY, KP_ANG, KD_ANG
from stand_balance import LEGS, skew


class AppWalker(TeleopWalker):
    def __init__(self, m, cfg, gait="trot"):
        super().__init__(m, gait)
        cc = cfg["controller"]
        self.stand_h = float(cc["stand_height"])
        self.height = self.stand_h            # live body-height target (m)
        self.roll_off = 0.0                   # body-pose roll offset  (rad)
        self.pitch_off = 0.0                  # body-pose pitch offset (rad)
        self.walk_mode = False                # True: gait active; False: stand (all feet planted)

    # --- gait gate: in stand mode every leg is a stance leg (no swing) --------
    def gait(self, t, L):
        if not self.walk_mode:
            return "stance", 0.5
        return super().gait(t, L)

    # --- desired body-z (up) direction for the current roll/pitch pose, in the
    #     robot's heading frame so it stays heading-independent (like the base) --
    def _desired_up(self, yaw):
        n = np.array([np.sin(self.pitch_off), -np.sin(self.roll_off), 1.0])
        n = n / np.linalg.norm(n)
        cy, sy = np.cos(yaw), np.sin(yaw)
        return np.array([cy * n[0] - sy * n[1], sy * n[0] + cy * n[1], n[2]])   # Rz(yaw) @ n

    # --- stance forces: TeleopWalker's engine, but with adjustable height + pose
    def stance_forces(self, t, P, stance):
        bal = self.bal
        com, v, w, R, foot = P["com"], P["v"], P["w"], P["R"], P["foot"]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        self.int_z = float(np.clip(self.int_z + KI_Z * (self.height - com[2]) * bal.dt, -120, 120))
        Fz = bal.mass * bal.g + KP_Z * (self.height - com[2]) - KD_Z * v[2] + self.int_z
        Fxy = KV_XY * (self._vcmd - v[:2])
        n_des = self._desired_up(yaw)
        e_rp = np.cross(n_des, R[:, 2])                       # drive body-z -> desired up
        e_ori = np.array([e_rp[0], e_rp[1], wrap(yaw - self.yaw_ref)])
        M_des = -KP_ANG * e_ori - KD_ANG * (w - np.array([0, 0, self._wz]))
        F_des = np.array([Fxy[0], Fxy[1], Fz])
        f = {L: np.zeros(3) for L in LEGS}
        if stance:
            A = np.zeros((6, 3 * len(stance)))
            for i, L in enumerate(stance):
                A[0:3, 3 * i:3 * i + 3] = np.eye(3)
                A[3:6, 3 * i:3 * i + 3] = skew(foot[L] - com)
            fvec = A.T @ np.linalg.solve(A @ A.T + 1e-6 * np.eye(6),
                                         np.concatenate([F_des, M_des]))
            for i, L in enumerate(stance):
                fi = fvec[3 * i:3 * i + 3]
                fi[2] = max(fi[2], 0.0)
                f[L] = fi
        return f
