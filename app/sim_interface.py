"""SimInterface - owns the MuJoCo sim + control loop in a BACKGROUND THREAD.

The control loop runs at a fixed rate, fully decoupled from the GUI. The GUI only
ever (a) writes commands through the thread-safe setters and (b) reads the latest
snapshot / encoded frames. It never touches MjData and never blocks the loop.

Control-command priority each tick:
    E-STOP        -> zero cmd + joint damping (overrides everything)
    power OFF     -> controlled lie-down to sit height, then rest
    posture SIT   -> hold a low crouch
    AUTOPILOT     -> mission/autonomy supplies [vx,vy,wz]  (modes auto/follow)
    TELEOP        -> operator [vx,vy,wz] from the sliders/keys
    IDLE          -> stand still (all feet planted)

All locomotion torque comes from the untouched TeleopWalker engine via AppWalker.
"""
import os
import time
import threading
import numpy as np
import mujoco

from .config import CFG, abspath
from .controller import AppWalker
from .sensors import Camera, Lidar, Battery, read_imu, base_pose
from .safety import EventLog, Watchdog, is_fallen

import cv2

from stand_balance import reset_home, LEGS

_DAMP_KD = 4.0                      # joint damping used by e-stop / rest (Nm per rad/s)


class SimInterface:
    def __init__(self, cfg=CFG, viewer=False):
        self.cfg = cfg
        self.viewer_enabled = bool(viewer)   # open the interactive MuJoCo window (ROS bringup)
        self._viewer = None
        os.environ.setdefault("MUJOCO_GL", cfg["sim"].get("mujoco_gl", "egl"))
        self.m = mujoco.MjModel.from_xml_path(abspath(cfg["sim"]["world"]))
        self.d = mujoco.MjData(self.m)
        reset_home(self.m, self.d)
        self.dt = float(self.m.opt.timestep)
        self.substeps = max(1, round(0.01 / self.dt))          # ~100 Hz outer loop
        self.outer_dt = self.substeps * self.dt
        # recompute control every N physics substeps (physics ~500 Hz): 2 -> ~250 Hz
        # control, a stable + cheaper alternative to re-solving every substep.
        self._ctrl_decim = max(1, int(cfg["sim"].get("control_decim", 2)))

        cc = cfg["controller"]
        self.walker = AppWalker(self.m, cfg, cc["default_gait"])
        self.cam = Camera(self.m, cfg)
        self.lidar = Lidar(self.m, cfg)
        self.batt = Battery(cfg)
        self.events = EventLog(abspath(cfg["logging"]["csv_path"]))
        self.watchdog = Watchdog(cfg["safety"]["watchdog_s"])

        # mocap handles
        self.mocap = {n: int(self.m.body(n).mocapid[0]) for n in ("mover1", "mover2", "leader")}
        self._mover_home = {n: self.d.mocap_pos[self.mocap[n]].copy() for n in self.mocap}
        self.leader_offset = np.zeros(2)     # operator/mission nudge to the leader path
        self._follow_start = 0.0             # sim time follow mode began (leader starts moving)

        # ---- command state (guarded by _clock) ----
        self._clock = threading.Lock()
        self.power = False
        self.estop = False
        self.mode = "idle"                   # idle | teleop | auto | follow
        self.posture = "stand"               # stand | sit
        self.careful = False
        self.gait = cc["default_gait"]
        self.speed_frac = 0.7                # speed slider (0..1)
        self.teleop_cmd = np.zeros(3)        # normalized [-1..1] fwd, strafe, yaw
        self.pose = dict(height=self.walker.stand_h, roll=0.0, pitch=0.0, yaw=0.0)
        self._yaw_pose_pending = None        # set only when operator moves the yaw slider
        self.v_max = float(cc["v_max"])
        self.yaw_rate_max = float(cc["yaw_rate_max"])
        self.sit_h = float(cc["sit_height"])
        self.stand_h = float(cc["stand_height"])
        self.careful_h = float(cc["careful_height"])
        self.careful_scale = float(cc["careful_speed_scale"])

        # ---- outputs (guarded by _out) ----
        self._out = threading.Lock()
        self._snapshot = {}
        self._cam_jpeg = _blank_jpeg()
        self._over_jpeg = _blank_jpeg()
        self._scan = None
        self.min_range = self.lidar.range_max
        self.forward_range = self.lidar.range_max   # min clearance in the travel direction
        self.dyn_clearance = self.lidar.range_max   # min clearance to a moving obstacle (any bearing)
        self.fallen = False

        self._pending = None                 # action to run INSIDE the loop thread
        # autonomy hook: callable(self) -> None, sets self.auto_cmd each tick
        self.autopilot = None
        self.auto_cmd = np.zeros(3)          # [vx, vy, wz] from autopilot (m/s, rad/s)
        self.auto_status = ""                # short status string from autopilot

        self._running = False
        self._thread = None
        self._render_i = 0
        self.ros_mode = False                # when True, /cmd_vel (auto_cmd, m/s) drives
                                             # ALL non-idle modes (teleop included)
        self.on_tick = None                  # optional callback(self) run each loop iteration
                                             # in the sim thread (ROS publishes from here)
        self.events.log("system", "sim initialised", self.d.time)

    # ================= lifecycle =================
    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        # NB: the watchdog thread is started from inside the loop AFTER the
        # one-time renderer warmup, so shader compilation can't false-trip it.

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

    # ================= command API (thread-safe) =================
    def set_power(self, on):
        with self._clock:
            if bool(on) != self.power:
                self.power = bool(on)
                self.posture = "stand" if self.power else self.posture
                if self.power:
                    self.mode = "idle"
        self.events.log("power", f"power {'ON' if on else 'OFF'}", self.d.time)

    def set_estop(self, on):
        with self._clock:
            self.estop = bool(on)
        self.events.log("estop", f"E-STOP {'ENGAGED' if on else 'released'}", self.d.time)

    def set_mode(self, mode):
        with self._clock:
            if mode == "follow" and self.mode != "follow":
                self._follow_start = self.d.time
            self.mode = mode
            if mode == "teleop":
                _, _, yaw = base_pose(self.m, self.d)
                self.pose["yaw"] = yaw
        self.events.log("mode", f"mode -> {mode}", self.d.time)

    def set_teleop(self, fwd, strafe, yaw):
        with self._clock:
            self.teleop_cmd[:] = [np.clip(fwd, -1, 1), np.clip(strafe, -1, 1), np.clip(yaw, -1, 1)]
            if self.mode != "teleop":
                self.mode = "teleop"

    def set_gait(self, name):
        from teleop import GAITS
        if name not in GAITS:
            return
        with self._clock:
            self.gait = name
        self.events.log("gait", f"gait -> {name}", self.d.time)

    def set_speed_frac(self, frac):
        with self._clock:
            self.speed_frac = float(np.clip(frac, 0.0, 1.0))

    def set_careful(self, on):
        with self._clock:
            self.careful = bool(on)
        self.events.log("mode", f"careful mode {'ON' if on else 'OFF'}", self.d.time)

    def set_pose(self, height=None, roll=None, pitch=None, yaw=None):
        rng = self.cfg["controller"]["pose_height_range"]
        rp = float(np.radians(self.cfg["controller"]["pose_rp_range_deg"]))
        with self._clock:
            if height is not None:
                self.pose["height"] = float(np.clip(height, rng[0], rng[1]))
            if roll is not None:
                self.pose["roll"] = float(np.clip(np.radians(roll), -rp, rp))
            if pitch is not None:
                self.pose["pitch"] = float(np.clip(np.radians(pitch), -rp, rp))
            if yaw is not None:
                self.pose["yaw"] = float(np.radians(yaw))
                self._yaw_pose_pending = self.pose["yaw"]    # apply this heading once

    def behavior(self, name):
        """Behaviour buttons. Return-Home is handled by the mission layer."""
        if name == "stand":
            self.set_power(True)
            with self._clock:
                self.posture = "stand"; self.mode = "idle"; self.teleop_cmd[:] = 0
            self.events.log("behavior", "stand up", self.d.time)
        elif name == "sit":
            with self._clock:
                self.posture = "sit"; self.mode = "idle"; self.teleop_cmd[:] = 0
            self.events.log("behavior", "sit / lie down", self.d.time)
        elif name == "self_right":
            self.request_action("self_right")
        elif name == "stop":
            with self._clock:
                self.teleop_cmd[:] = 0; self.mode = "idle"

    def request_action(self, name):
        """Queue an action that mutates MjData; it runs inside the control-loop
        thread (MjData is NOT thread-safe - mutating it from the GUI thread while
        the loop steps corrupts memory / segfaults)."""
        with self._clock:
            self._pending = name

    def _do_action(self, name):
        if name == "self_right":
            self._self_right(manual=True)
        elif name == "tipover":                  # test/demo hook: force a tip-over
            self.d.qpos[3:7] = [0.55, 0.8, 0.0, 0.0]
            self.d.qvel[:] = 0.0
            mujoco.mj_forward(self.m, self.d)
        elif name == "reset":                    # test/demo hook: respawn at HOME
            mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
            mujoco.mj_forward(self.m, self.d)
            self.walker.int_z = 0.0; self.walker.yaw_ref = 0.0

    def _self_right(self, manual=False):
        """Sim self-right: restore the base to an upright standing pose in place
        (a recovery reset - a full get-up maneuver is out of scope; documented).
        MUST run in the loop thread (mutates MjData)."""
        x, y = float(self.d.qpos[0]), float(self.d.qpos[1])
        self.d.qpos[0:3] = [x, y, self.stand_h + 0.02]
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[7:19] = self.walker.bal.q_home
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.walker.int_z = 0.0
        _, _, yaw = base_pose(self.m, self.d)
        with self._clock:
            self.posture = "stand"; self.walker.yaw_ref = yaw; self.pose["yaw"] = yaw
        self.fallen = False
        self.events.log("self_right", "self-right recovery" + (" (manual)" if manual else ""),
                        self.d.time, x, y)

    # ================= control loop =================
    def _loop(self):
        try:
            self._loop_body()
        except Exception as e:
            import traceback
            self.events.log("fault", f"control loop crashed: {e}", self.d.time)
            print("CONTROL LOOP CRASH:", e); traceback.print_exc()
            with self._clock:
                self.estop = True
            self._running = False

    def _loop_body(self):
        # one-time renderer creation + shader compile happens here, in the render
        # thread (GL context is thread-bound). Do it BEFORE arming the watchdog.
        try:
            self.cam.render_onboard(self.d)
            self.cam.render_overview(self.d)
        except Exception as e:
            self.events.log("fault", f"renderer warmup failed: {e}", self.d.time)
        # open the interactive MuJoCo viewer IN THIS (loop) thread so its GL context
        # and the offscreen camera renderer share the thread (both are thread-bound).
        if self.viewer_enabled:
            try:
                import mujoco.viewer as mjv        # 'as' alias: do NOT shadow module-level `mujoco`
                self._viewer = mjv.launch_passive(self.m, self.d)
                # obstacles/movers/leader live in a dedicated geom group; the viewer
                # hides it by default (only draws groups 0-2), so the boxes/walls that
                # ARE visible in the camera feed were missing from the window. Enable
                # that group here so the viewer matches the camera view.
                try:
                    grp = int(self.cfg["lidar"]["obstacle_group"])
                    with self._viewer.lock():
                        self._viewer.opt.geomgroup[grp] = 1
                except Exception:
                    pass
                self.events.log("system", "MuJoCo viewer window opened", self.d.time)
            except Exception as e:
                self.events.log("fault", f"viewer open failed: {e}", self.d.time)
                self._viewer = None
        self.watchdog.beat()
        threading.Thread(target=self._watch_loop, daemon=True).start()

        while self._running:
            t0 = time.time()
            with self._clock:
                cmd = self._read_cmd()
                action = self._pending
                self._pending = None
            if action:                            # MjData mutations run here, safely
                self._do_action(action)
            # autopilot supplies auto_cmd for auto/follow modes
            if self.autopilot is not None and cmd["mode"] in ("auto", "follow") \
                    and cmd["power"] and not cmd["estop"]:
                try:
                    self.autopilot(self)
                except Exception as e:              # never let autonomy crash the loop
                    self.auto_status = f"autopilot error: {e}"
            # Recompute control every `_ctrl_decim` physics substeps and hold the
            # torque in between, instead of re-solving the gait+force QP on every
            # 500 Hz substep (which was ~50% of the loop cost). 100 Hz was too slow
            # (the trot fell); ~250 Hz keeps the gait stable at ~half the cost. The
            # controller code is unchanged — only how often the wrapper calls it.
            ctrl = self._control(cmd)
            for i in range(self.substeps):
                if i and i % self._ctrl_decim == 0:
                    ctrl = self._control(cmd)
                self.d.ctrl[:] = ctrl
                mujoco.mj_step(self.m, self.d)
            self._update_movers()
            self.batt.update(self.d.ctrl, self.d.qvel[6:18], self.outer_dt,
                             powered=(cmd["power"] and not cmd["estop"]))
            self._postprocess(cmd)
            if self._viewer is not None and self._render_i % 3 == 0:   # ~33 Hz window refresh
                if self._viewer.is_running():
                    self._viewer.sync()
                else:
                    self._viewer = None             # user closed the window; run on headless
            if self.on_tick is not None:            # ROS publishing (sim thread; no exec contention)
                try:
                    self.on_tick(self)
                except Exception as e:
                    self.auto_status = f"on_tick error: {e}"
            self.watchdog.beat()
            if self.cfg["sim"].get("realtime", True):
                time.sleep(max(0.0, self.outer_dt - (time.time() - t0)))

    def limit_speed(self, v):
        """Linear speed limit inside the LiDAR warning radius; full stop at the
        stop radius (proximity speed-limiting for autonomy - CP8). Uses the latest
        min obstacle range."""
        a = self.cfg["avoidance"]
        warn, stop, floor = float(a["warning_radius"]), float(a["stop_radius"]), float(a["min_speed_scale"])
        # static obstacles ahead (forward sector) OR any moving obstacle (any bearing)
        mr = min(self.forward_range, self.dyn_clearance) if a.get("dynamic_brake", True) \
            else self.forward_range
        if mr <= stop:
            return 0.0
        if mr < warn:
            frac = (mr - stop) / max(1e-3, warn - stop)
            return v * (floor + (1.0 - floor) * frac)
        return v

    def yield_from_movers(self):
        """If a moving obstacle's surface is within the yield radius, return a
        BODY-frame velocity command that drives directly away from it (a kinematic
        mover would ram a robot that merely stopped). Returns None when clear."""
        a = self.cfg["avoidance"]
        yr = float(a.get("yield_radius", 0.45))
        mrad = float(a.get("mover_radius", 0.22))
        p, R, yaw = base_pose(self.m, self.d)
        nearest, dmin = None, 1e9
        for n in ("mover1", "mover2"):
            mp = self.d.mocap_pos[self.mocap[n]][:2]
            d = float(np.hypot(p[0] - mp[0], p[1] - mp[1]))
            if d < dmin:
                dmin, nearest = d, mp
        if nearest is None or (dmin - mrad) > yr:
            return None
        away = np.array([p[0] - nearest[0], p[1] - nearest[1]])
        nrm = np.linalg.norm(away)
        away = away / nrm if nrm > 1e-6 else np.array([-1.0, 0.0])
        cy, sy = np.cos(yaw), np.sin(yaw)
        vx_b = cy * away[0] + sy * away[1]        # world -> body
        vy_b = -sy * away[0] + cy * away[1]
        return [0.28 * vx_b, 0.28 * vy_b, 0.0]

    def _gait_band(self, gait):
        band = self.cfg["controller"].get("gait_speed", {}).get(gait)
        return (band[0], band[1]) if band else (0.06, self.v_max)

    def _read_cmd(self):
        yp = self._yaw_pose_pending
        self._yaw_pose_pending = None
        return dict(power=self.power, estop=self.estop, mode=self.mode, posture=self.posture,
                    careful=self.careful, gait=self.gait, speed=self.speed_frac,
                    teleop=self.teleop_cmd.copy(), pose=dict(self.pose), yaw_pending=yp)

    def _control(self, cmd):
        w = self.walker
        qd_legs = self.d.qvel[6:18]
        if cmd["estop"]:
            return np.clip(-_DAMP_KD * qd_legs, w.bal.ctrl_lo, w.bal.ctrl_hi)
        if not cmd["power"]:
            w.walk_mode = False
            w.height = self.sit_h
            w.cmd[:] = 0
            w.roll_off = w.pitch_off = 0.0
            return w.torques(self.d, self.d.time)

        # powered: pose + height
        if cmd["posture"] == "sit":
            w.height = self.sit_h
        elif cmd["careful"]:
            w.height = self.careful_h
        else:
            w.height = cmd["pose"]["height"]
        w.roll_off = cmd["pose"]["roll"]
        w.pitch_off = cmd["pose"]["pitch"]

        # resolve commanded velocity + whether the operator/autonomy wants motion
        if cmd["posture"] == "sit":
            vx = vy = wz = 0.0; moving = False
        elif self.ros_mode:
            vx, vy, wz = self.auto_cmd           # /cmd_vel (m/s) drives whenever powered;
            moving = (abs(vx) + abs(vy) + abs(wz)) > 1e-3   # a staleness timeout zeros it
        elif cmd["mode"] in ("auto", "follow") and self.autopilot is not None:
            vx, vy, wz = self.auto_cmd
            moving = (abs(vx) + abs(vy) + abs(wz)) > 1e-3
        elif cmd["mode"] == "teleop":
            scale = self.careful_scale if cmd["careful"] else 1.0
            tv = cmd["teleop"]
            lo, hi = self._gait_band(cmd["gait"])
            v = lo + cmd["speed"] * (hi - lo)          # slider maps within the stable band
            vx = tv[0] * v * scale
            vy = tv[1] * v * scale
            wz = tv[2] * self.yaw_rate_max
            moving = (abs(tv[0]) + abs(tv[1]) + abs(tv[2])) > 0.02
        else:                                   # idle
            vx = vy = wz = 0.0; moving = False

        if cmd["gait"] != w.gait_name:
            w.set_gait(cmd["gait"])
        # Decelerate THROUGH the gait: when motion stops, keep the gait running
        # with a zero velocity command until the body is actually slow (in BOTH
        # linear AND yaw rate), then drop to stand. Flipping straight to all-feet-
        # stance mid-stride, or while still spinning, would tip the robot.
        vel6 = _body_vel6(self.m, self.d)
        lin_spd = float(np.hypot(vel6[3], vel6[4]))
        yaw_rate = abs(float(vel6[2]))
        w.walk_mode = moving or (cmd["posture"] != "sit" and (lin_spd > 0.12 or yaw_rate > 0.2))
        # While standing, yaw_ref HOLDS the current heading (it was integrated to
        # the true yaw during any turn). Only snap it when the operator actively
        # commands a yaw pose - otherwise a stale target would wrench the body.
        if not w.walk_mode and cmd["yaw_pending"] is not None:
            w.yaw_ref = cmd["yaw_pending"]
        w.cmd[:] = [vx, vy, wz]
        return w.torques(self.d, self.d.time)

    def _update_movers(self):
        t = self.d.time
        # mover1 (cylinder): slow sweep in y across the mid approach
        p1 = self._mover_home["mover1"].copy()
        p1[1] = -0.3 + 0.85 * np.sin(0.35 * t)
        self.d.mocap_pos[self.mocap["mover1"]] = p1
        # mover2 (box): slow sweep in y on the far side
        p2 = self._mover_home["mover2"].copy()
        p2[1] = -0.1 + 0.7 * np.sin(0.30 * t + 1.0)
        self.d.mocap_pos[self.mocap["mover2"]] = p2
        # leader: in FOLLOW mode it walks a slow forward lane (so following is
        # demonstrable); otherwise it rests near home (+ any operator nudge).
        pl = self._mover_home["leader"].copy()
        if self.mode == "follow":
            tf = t - self._follow_start
            pl[0] = 1.5 + min(3.0, 0.16 * tf)
            pl[1] = -0.7 + 0.5 * np.sin(0.22 * tf)
        pl[0] += self.leader_offset[0]
        pl[1] += self.leader_offset[1]
        self.d.mocap_pos[self.mocap["leader"]] = pl

    def _postprocess(self, cmd):
        imu = read_imu(self.m, self.d)
        p, R, yaw = base_pose(self.m, self.d)
        scan = self.lidar.scan(self.m, self.d)
        min_range = scan["min_range"]
        # forward-sector clearance (+/-60 deg of body heading): what actually
        # impedes forward travel. Speed limiting uses this so an obstacle beside
        # or behind the robot doesn't needlessly throttle it.
        ba = (scan["angles"] - yaw + np.pi) % (2 * np.pi) - np.pi
        fwd = scan["ranges"][np.abs(ba) < np.pi / 3]
        self.forward_range = float(fwd.min()) if len(fwd) else self.lidar.range_max
        # omnidirectional clearance to moving obstacles (a mover can approach from
        # the side, outside the forward sector) - brake on this regardless of bearing.
        mr = float(self.cfg["avoidance"].get("mover_radius", 0.22))
        self.dyn_clearance = min(
            (float(np.hypot(p[0] - self.d.mocap_pos[self.mocap[n]][0],
                            p[1] - self.d.mocap_pos[self.mocap[n]][1])) - mr
             for n in ("mover1", "mover2")), default=self.lidar.range_max)
        # a deliberately low posture (sit / powered-off) is not a fall; a real
        # fall always shows large tilt, which is detected regardless of posture.
        intentional_low = (cmd["posture"] == "sit") or (not cmd["power"])
        fallen = is_fallen(imu["tilt_deg"], imu["height"] if not intentional_low else 1.0,
                           self.cfg)
        if fallen and not self.fallen:
            self.events.log("fall", f"FALL detected (tilt {imu['tilt_deg']:.0f} deg)",
                            self.d.time, p[0], p[1])
        self.fallen = fallen

        actual_v = _body_vel(self.m, self.d)
        warn = min_range < self.cfg["avoidance"]["warning_radius"]

        # decimated rendering
        self._render_i += 1
        cam_every = max(1, round((1.0 / self.outer_dt) / self.cfg["camera"]["fps"]))
        over_every = max(1, round((1.0 / self.outer_dt) / self.cfg["camera"]["overview_fps"]))
        if self._render_i % cam_every == 0:
            frame = self.cam.render_onboard(self.d)
            perc = getattr(self, "perception", None)
            if perc is not None:               # ArUco overlay + recording (loop thread)
                frame = perc.process(frame, self)
            with self._out:
                self._cam_frame = frame
                self._cam_jpeg = _jpeg(frame)
        if self._render_i % over_every == 0:
            over = self.cam.render_overview(self.d)
            with self._out:
                self._over_jpeg = _jpeg(over)

        snap = dict(
            t=round(self.d.time, 2), x=round(float(p[0]), 3), y=round(float(p[1]), 3),
            yaw=round(float(np.degrees(yaw)), 1), tilt=round(imu["tilt_deg"], 1),
            roll=round(imu["roll"], 1), pitch=round(imu["pitch"], 1),
            height=round(imu["height"], 3), battery=round(self.batt.pct, 1),
            watts=round(self.batt.watts, 0),
            power=cmd["power"], estop=cmd["estop"], mode=cmd["mode"], posture=cmd["posture"],
            careful=cmd["careful"], gait=cmd["gait"], fallen=fallen,
            speed_cmd=round(float(np.hypot(self.auto_cmd[0], self.auto_cmd[1])
                                  if cmd["mode"] in ("auto", "follow")
                                  else self.v_max * cmd["speed"] * abs(cmd["teleop"][0])), 3),
            speed_act=round(float(np.hypot(actual_v[0], actual_v[1])), 3),
            min_range=round(float(min_range), 2), proximity_warn=bool(warn),
            auto_status=self.auto_status,
        )
        perc = getattr(self, "perception", None)
        snap["markers"] = list(perc.last_ids) if perc is not None else []
        # publish mover/leader world positions in the snapshot so the GUI thread
        # never has to read MjData (mocap_pos) concurrently with the loop.
        snap["movers"] = [self.d.mocap_pos[self.mocap[n]][:2].round(3).tolist()
                          for n in ("mover1", "mover2")]
        snap["leader"] = self.d.mocap_pos[self.mocap["leader"]][:2].round(3).tolist()

        # feed the occupancy mapper (continuous, so the map builds as you drive)
        mapper = getattr(self, "mapper", None)
        if mapper is not None:
            mapper.set_dynamic(snap["movers"])           # fresh moving-obstacle disks every tick
            if self._render_i % 6 == 0:
                mapper.update(scan, (float(p[0]), float(p[1])), float(yaw))

        with self._out:
            self._snapshot = snap
            self._scan = scan
            self.min_range = min_range

    def _watch_loop(self):
        while self._running:
            if self.watchdog.check():
                with self._clock:
                    self.estop = True
                self.events.log("fault", "WATCHDOG: control loop stalled -> safe stop",
                                self.d.time)
            time.sleep(0.1)

    # ================= output accessors =================
    def snapshot(self):
        with self._out:
            return dict(self._snapshot)

    def camera_jpeg(self):
        with self._out:
            return self._cam_jpeg

    def camera_frame(self):
        with self._out:
            return getattr(self, "_cam_frame", None)

    def overview_jpeg(self):
        with self._out:
            return self._over_jpeg

    def scan(self):
        with self._out:
            return self._scan

    def robot_xyyaw(self):
        p, R, yaw = base_pose(self.m, self.d)
        return float(p[0]), float(p[1]), float(yaw)

    def mocap_world(self, name):
        return self.d.mocap_pos[self.mocap[name]].copy()


# ---- helpers ----
def _body_vel6(m, d):
    vel = np.zeros(6)                 # [wx, wy, wz, vx, vy, vz], world frame
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, m.body("base").id, vel, 0)
    return vel


def _body_vel(m, d):
    return _body_vel6(m, d)[3:6]


def _jpeg(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else _blank_jpeg()


def _blank_jpeg():
    img = np.zeros((240, 320, 3), np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()
