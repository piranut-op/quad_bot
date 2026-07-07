"""
go2_hw.py - Hardware Abstraction Layer (HAL) for running this repo's controllers
on a REAL Unitree Go2 over the unitree_sdk2 DDS interface.

THE SIM-TO-REAL SEAM. In sim, `estimator.closed_loop_ctrl` reads acc/gyro from
`d.sensordata` and q/qd from `d.qpos/d.qvel`, then writes torque to `d.ctrl`.
This module provides the identical I/O against the real robot:

    hw.read()            -> (acc, gyro, q, qd_legs, contact, t)   # replaces d.sensordata/qpos/qvel
    hw.send_torque(tau)                                            # replaces d.ctrl[:] = tau

Everything BETWEEN those two ends - LegKin, StateEstimator, Walker/MPCWalker, the
OSQP QP - is pure numpy/scipy/osqp and runs UNCHANGED. That is the whole point of
the perception seam (see CLAUDE.md "Perception seam").

=============================== READ THIS FIRST ===============================
!! UNTESTED ON HARDWARE. This is written against the documented unitree_sdk2_python
   API but has NOT been run on a robot. Before it can do anything:

   1. LOW-LEVEL ACCESS. The Go2 *Air* does NOT expose LowCmd out of the box - it is
      native only on the Go2 EDU, or on an Air with a community firmware unlock.
      Without low-level access none of this works (see the plan / CLAUDE.md).
   2. SPORT MODE OFF. Call disable_sport_mode() first, or the built-in controller
      fights your commands -> violent shaking. Lay the robot down first.
   3. VERIFY THE JOINT MAP. The sim/menagerie leg order is FL,FR,RL,RR; the Unitree
      SDK order is FR,FL,RR,RL. SIM2SDK below encodes that permutation, but the
      SIGN and OFFSET of each joint, and the IMU axis convention, MUST be confirmed
      on YOUR robot with verify_joint_map() (one joint at a time, tiny stiffness)
      BEFORE commanding any torque. A wrong sign at full torque can break the robot
      or hurt someone. Start every session on a hoist/stand.
==============================================================================
"""
import time
import numpy as np
from stand_balance import SCENE, LEGS   # LEGS = ["FL","FR","RL","RR"], SCENE = Go2 xml
import mujoco

# --- joint mapping: sim (menagerie) order  <->  Unitree SDK motor index --------
# Sim/actuator order (this repo): FL,FR,RL,RR each (hip, thigh, calf) -> 0..11
#   FL_hip FL_thigh FL_calf  FR_hip FR_thigh FR_calf  RL_...  RR_...
# Unitree Go2 SDK motor index (unitree_go::msg::LowCmd.motor_cmd[]):
#   0 FR_hip 1 FR_thigh 2 FR_calf | 3 FL_hip 4 FL_thigh 5 FL_calf
#   6 RR_hip 7 RR_thigh 8 RR_calf | 9 RL_hip 10 RL_thigh 11 RL_calf
# SIM2SDK[i] = SDK motor index of sim joint i.  (VERIFY ON YOUR ROBOT.)
SIM2SDK = np.array([3, 4, 5,   # FL -> SDK 3,4,5
                    0, 1, 2,   # FR -> SDK 0,1,2
                    9, 10, 11, # RL -> SDK 9,10,11
                    6, 7, 8])  # RR -> SDK 6,7,8
SDK2SIM = np.argsort(SIM2SDK)  # inverse permutation: sim index of SDK joint j

# Per-joint sign and zero offset to reconcile sim convention with the motor's.
# The menagerie model derives from Unitree's URDF, so these *should* be identity -
# but DO NOT trust that; confirm each with verify_joint_map(). q_sim = SIGN*q_sdk + OFFSET.
SIGN   = np.ones(12)
OFFSET = np.zeros(12)

FOOT_FORCE_CONTACT_N = 20.0   # foot-force threshold for "in contact" (tune on robot)
ROBOT_IP_DEFAULT = "192.168.123.161"   # informational; SDK binds by network iface


def _load_model_constants(model_path=SCENE):
    """Torque limits + home pose from the Go2 model (no live sim needed)."""
    m = mujoco.MjModel.from_xml_path(model_path)
    tau_lim = np.array([abs(m.actuator_ctrlrange[i, 1]) for i in range(12)])
    q_home = m.key("home").qpos[7:19].copy()
    dt = float(m.opt.timestep)
    return tau_lim, q_home, dt


class Go2Hardware:
    """Read sensors / write motor commands on a real Go2 via unitree_sdk2_python.

    Frames/units delivered by read() match exactly what StateEstimator expects:
      * acc  : accelerometer specific force, BODY frame, m/s^2 (reads ~[0,0,+9.81] level)
      * gyro : body angular rate, rad/s
      * q    : 12 joint angles, SIM order (FL,FR,RL,RR x hip,thigh,calf), rad
      * qd   : dict {leg: 3-vector joint velocity}, SIM order, rad/s
      * contact : list of legs currently in contact (foot-force threshold)
    """

    def __init__(self, net_iface="eth0", model_path=SCENE, dry_run=False):
        self.iface = net_iface
        self.dry_run = dry_run
        self.tau_lim, self.q_home, self.dt = _load_model_constants(model_path)
        self._t0 = time.monotonic()
        self._sdk = None          # holds the lazily-imported SDK handles
        self._low_state = None
        if not dry_run:
            self._connect()

    # --- connection / SDK setup ------------------------------------------------
    def _connect(self):
        """Lazily import unitree_sdk2_python and wire up the LowCmd/LowState channels.

        Imports are local so this file loads (and dry_run works) without the SDK
        installed. Class/field names follow unitree_sdk2_python; pin the version you
        test against - the IDL has shifted across releases."""
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber)
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(0, self.iface)
        self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._pub.Init()
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_low_state, 10)
        self._crc = CRC()
        self._LowCmd = unitree_go_msg_dds__LowCmd_
        # prebuild a command message with the Go2 low-level header
        self._cmd = self._LowCmd()
        self._cmd.head = [0xFE, 0xEF]
        self._cmd.level_flag = 0xFF                # low-level control
        for mc in self._cmd.motor_cmd:
            mc.mode = 0x01                          # 0x01 = FOC/servo enabled
            mc.q = mc.dq = mc.kp = mc.kd = mc.tau = 0.0
        self._sdk = True
        # wait for the first state packet
        for _ in range(1000):
            if self._low_state is not None:
                break
            time.sleep(0.002)
        if self._low_state is None:
            raise RuntimeError("no LowState received - check iface, low-level access, "
                               "and that sport mode is reachable")

    def _on_low_state(self, msg):
        self._low_state = msg

    def t(self):
        return time.monotonic() - self._t0

    # --- READ (replaces d.sensordata / d.qpos / d.qvel) -----------------------
    def read(self):
        """Latest sensor snapshot, converted into the estimator's frames/order."""
        if self.dry_run:
            # deterministic stub so deploy_go2.py logic can be exercised offline
            q = self.q_home.copy()
            qd = {L: np.zeros(3) for L in LEGS}
            acc = np.array([0.0, 0.0, 9.81])
            gyro = np.zeros(3)
            return acc, gyro, q, qd, list(LEGS), self.t()

        s = self._low_state
        imu = s.imu_state
        acc = np.array(imu.accelerometer, float)       # body frame, m/s^2 (specific force)
        gyro = np.array(imu.gyroscope, float)          # body frame, rad/s

        q_sdk = np.array([s.motor_state[j].q for j in range(12)], float)
        dq_sdk = np.array([s.motor_state[j].dq for j in range(12)], float)
        q = SIGN * q_sdk[SIM2SDK] + OFFSET             # SDK order -> sim order
        dq = SIGN * dq_sdk[SIM2SDK]
        qd = {L: dq[3*i:3*i+3].copy() for i, L in enumerate(LEGS)}

        # foot force -> contact. foot_force[] is in SDK leg order FR,FL,RR,RL.
        ff_sdk = np.array(s.foot_force, float)         # 4 values, SDK leg order
        ff = ff_sdk[[1, 0, 3, 2]]                       # -> sim leg order FL,FR,RL,RR
        contact = [L for i, L in enumerate(LEGS) if ff[i] > FOOT_FORCE_CONTACT_N]
        return acc, gyro, q, qd, contact, self.t()

    def imu_quat(self):
        """Robot's own fused attitude quaternion (w,x,y,z) - handy to INITIALIZE the
        estimator's qhat. Not used in the control path."""
        if self.dry_run:
            return np.array([1.0, 0, 0, 0])
        return np.array(self._low_state.imu_state.quaternion, float)

    # --- WRITE (replaces d.ctrl[:] = tau) -------------------------------------
    def send_torque(self, tau_sim):
        """Send a pure feedforward torque vector (12, SIM order), kp=kd=0.

        Faithfully replays the sim's net torque (the controller computes the full
        tau itself). Simplest bring-up path. Downside: no motor-side damping between
        updates - run the loop fast (500 Hz) and prefer send_impedance() once the
        controller is split into target + feedforward."""
        tau_sim = np.clip(tau_sim, -self.tau_lim, self.tau_lim)
        if self.dry_run:
            return
        tau_sdk = np.zeros(12)
        tau_sdk[SIM2SDK] = SIGN * tau_sim              # sim order -> SDK order
        for j in range(12):
            mc = self._cmd.motor_cmd[j]
            mc.mode = 0x01
            mc.q = 0.0; mc.dq = 0.0; mc.kp = 0.0; mc.kd = 0.0
            mc.tau = float(tau_sdk[j])
        self._publish()

    def send_impedance(self, q_des, dq_des, kp, kd, tau_ff):
        """Impedance command: the motor's ~1 kHz inner loop computes
        tau = kp*(q_des-q) + kd*(dq_des-dq) + tau_ff. This is the project's stated
        hardware control law (CLAUDE.md locked decisions) and is SAFER than pure
        torque because the motor keeps damping between control updates. All args are
        12-vectors in SIM order (kp,kd are gains in the motor's reduced-gear units -
        retune, don't reuse the sim's Jacobian-space gains directly)."""
        q_des = np.asarray(q_des, float); dq_des = np.asarray(dq_des, float)
        kp = np.asarray(kp, float); kd = np.asarray(kd, float)
        tau_ff = np.clip(np.asarray(tau_ff, float), -self.tau_lim, self.tau_lim)
        if self.dry_run:
            return
        # to SDK order
        qd_sdk = np.zeros(12); dqd_sdk = np.zeros(12)
        kp_sdk = np.zeros(12); kd_sdk = np.zeros(12); tff_sdk = np.zeros(12)
        qd_sdk[SIM2SDK]  = SIGN * (q_des - OFFSET)
        dqd_sdk[SIM2SDK] = SIGN * dq_des
        kp_sdk[SIM2SDK]  = kp
        kd_sdk[SIM2SDK]  = kd
        tff_sdk[SIM2SDK] = SIGN * tau_ff
        for j in range(12):
            mc = self._cmd.motor_cmd[j]
            mc.mode = 0x01
            mc.q = float(qd_sdk[j]); mc.dq = float(dqd_sdk[j])
            mc.kp = float(kp_sdk[j]); mc.kd = float(kd_sdk[j]); mc.tau = float(tff_sdk[j])
        self._publish()

    def _publish(self):
        self._cmd.crc = self._crc.Crc(self._cmd)
        self._pub.Write(self._cmd)

    # --- safe stops ------------------------------------------------------------
    def damping(self, kd=5.0):
        """Soft stop: zero stiffness, light damping on all joints (motors resist
        motion but don't hold a pose). The safe state to fall back to on any fault."""
        self.send_impedance(np.zeros(12), np.zeros(12),
                            np.zeros(12), np.full(12, kd), np.zeros(12))

    def zero_torque(self):
        self.send_torque(np.zeros(12))

    # --- lifecycle: must disable the high-level service before low-level ctrl --
    def disable_sport_mode(self):
        """Stand the robot down and release the built-in locomotion service so
        rt/lowcmd takes effect. Lay clear space first - the robot will sit."""
        if self.dry_run:
            return
        from unitree_sdk2py.go2.sport.sport_client import SportClient
        from unitree_sdk2py.go2.motion_switcher.motion_switcher_client import MotionSwitcherClient
        sport = SportClient(); sport.Init()
        sport.StandDown()
        time.sleep(1.0)
        ms = MotionSwitcherClient(); ms.Init()
        # release whatever high-level mode is currently selected
        try:
            ms.ReleaseMode()
        except Exception:
            pass
        time.sleep(0.5)

    # --- calibration helper ----------------------------------------------------
    def verify_joint_map(self, amp=0.1, kp=8.0, kd=0.3, hold=1.5):
        """Wiggle ONE joint at a time by `amp` rad with a gentle PD, holding the rest
        at home. Run on a hoist; watch that the joint that moves, and its direction,
        match the printed sim name. Fix SIM2SDK / SIGN until they agree. This is the
        single most important pre-flight check - do not skip it."""
        if self.dry_run:
            print("dry_run: verify_joint_map is a no-op")
            return
        names = [f"{L}_{j}" for L in LEGS for j in ("hip", "thigh", "calf")]
        kp_v = np.full(12, kp); kd_v = np.full(12, kd)
        for i in range(12):
            q_des = self.q_home.copy()
            print(f"[{i}] moving SIM joint {names[i]} by +{amp} rad ... watch the robot")
            t_end = time.monotonic() + hold
            while time.monotonic() < t_end:
                qd = q_des.copy(); qd[i] += amp
                self.send_impedance(qd, np.zeros(12), kp_v, kd_v, np.zeros(12))
                time.sleep(self.dt)
            input("  press Enter if the RIGHT joint moved the RIGHT way (Ctrl-C to abort)... ")
        self.damping()
