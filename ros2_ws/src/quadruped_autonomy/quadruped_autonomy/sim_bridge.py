"""SimBridge — presents the exact `si.*` surface that the REUSED native
`Mapper` / `Planner` / `Mission` classes expect, but backed by ROS 2.

The autonomy node fills the read-side (pose, battery, fallen, detected markers,
movers, leader, clock) from subscriptions and wires the act-side (auto_cmd ->
/cmd_vel; behavior/snapshot/gait/mode/reset -> sim services) through the callbacks
passed in `actuators`. This lets the verified mission FSM run unchanged as a
decoupled ROS node instead of inside SimInterface.
"""
import os
import sys
import numpy as np

ROOT = os.environ.get("QUADBOT_ROOT", "/home/piranut/quad_bot")
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from app.config import CFG, abspath


class _Clock:
    def __init__(self): self.time = 0.0


class _Lidar:
    def __init__(self): self.range_max = float(CFG["lidar"]["range_max"])


class _Batt:
    def __init__(self): self.pct = 100.0


class _Events:
    """Mirrors app.safety.EventLog.log signature; publishes each event to /events."""
    def __init__(self, publish):
        self._publish = publish
        self.events = []

    def log(self, etype, message, sim_time=0.0, x=0.0, y=0.0):
        import time as _t
        ev = dict(wall=_t.strftime("%H:%M:%S"), t=round(float(sim_time), 2), type=etype,
                  message=message, x=round(float(x), 2), y=round(float(y), 2))
        self.events.append(ev)
        try:
            self._publish(ev)
        except Exception:
            pass
        return ev

    def recent(self, n=40):
        return list(self.events[-n:])

    def all(self):
        return list(self.events)


class _Perception:
    def __init__(self, snapshot_call):
        self._snap = snapshot_call
        self.last_ids = []

    def save_snapshot(self, prefix="snap", meta=None):
        return self._snap(prefix)          # -> {ok, name, path, ids}


class _Geom:
    def __init__(self, pos): self.pos = pos


class _Model:
    """Just enough of MjModel for Mission.__init__'s marker lookup (si.m.geom)."""
    def __init__(self, path):
        self._m = mujoco.MjModel.from_xml_path(path)

    def geom(self, name):
        g = self._m.geom(name)
        return _Geom(np.array(g.pos, float))


class SimBridge:
    def __init__(self, actuators):
        # actuators: dict of callables the node provides
        self._act = actuators
        self.d = _Clock()
        self.lidar = _Lidar()
        self.batt = _Batt()
        self.events = _Events(actuators["publish_event"])
        self.perception = _Perception(actuators["snapshot"])
        self.m = _Model(abspath(CFG["sim"]["world"]))
        self.cfg = CFG

        # state fed by subscriptions
        self.x = 0.0; self.y = 0.0; self.yaw = 0.0
        self.height = 0.30; self.tilt = 0.0; self.fallen = False
        self.mode = "idle"
        self.auto_cmd = np.zeros(3)
        self.auto_status = ""
        self.min_range = self.lidar.range_max
        self.forward_range = self.lidar.range_max
        self.dyn_clearance = self.lidar.range_max
        self._movers = {"mover1": np.zeros(3), "mover2": np.zeros(3), "leader": np.zeros(3)}
        self.mapper = None
        self.mission = None
        self._mr = float(CFG["avoidance"].get("mover_radius", 0.22))

    # ---- read side (populated by the node) ----
    def robot_xyyaw(self):
        return self.x, self.y, self.yaw

    def mocap_world(self, name):
        return self._movers.get(name, np.zeros(3))

    def snapshot(self):
        return dict(t=self.d.time, x=self.x, y=self.y, yaw=self.yaw, tilt=self.tilt,
                    height=self.height, fallen=self.fallen, mode=self.mode,
                    battery=self.batt.pct, markers=list(self.perception.last_ids),
                    auto_status=self.auto_status,
                    movers=[self._movers["mover1"][:2].tolist(), self._movers["mover2"][:2].tolist()],
                    leader=self._movers["leader"][:2].tolist())

    def set_pose_from_odom(self, x, y, yaw):
        self.x, self.y, self.yaw = x, y, yaw

    def set_scan(self, angles, ranges):
        self._angles, self._ranges = angles, ranges
        self.min_range = float(min(ranges)) if len(ranges) else self.lidar.range_max
        ba = (np.asarray(angles) - self.yaw + np.pi) % (2 * np.pi) - np.pi
        fwd = np.asarray(ranges)[np.abs(ba) < np.pi / 3]
        self.forward_range = float(fwd.min()) if len(fwd) else self.lidar.range_max

    def set_movers(self, m1, m2):
        self._movers["mover1"][:2] = m1
        self._movers["mover2"][:2] = m2
        self.dyn_clearance = min(
            (float(np.hypot(self.x - mp[0], self.y - mp[1])) - self._mr) for mp in (m1, m2))

    def set_leader(self, lx, ly):
        self._movers["leader"][:2] = [lx, ly]

    # ---- limit_speed / yield (ported from SimInterface) ----
    def limit_speed(self, v):
        a = self.cfg["avoidance"]
        warn, stop, floor = float(a["warning_radius"]), float(a["stop_radius"]), float(a["min_speed_scale"])
        mr = min(self.forward_range, self.dyn_clearance) if a.get("dynamic_brake", True) else self.forward_range
        if mr <= stop:
            return 0.0
        if mr < warn:
            frac = (mr - stop) / max(1e-3, warn - stop)
            return v * (floor + (1.0 - floor) * frac)
        return v

    def yield_from_movers(self):
        a = self.cfg["avoidance"]
        yr = float(a.get("yield_radius", 0.45))
        nearest, dmin = None, 1e9
        for n in ("mover1", "mover2"):
            mp = self._movers[n]
            d = float(np.hypot(self.x - mp[0], self.y - mp[1]))
            if d < dmin:
                dmin, nearest = d, mp
        if nearest is None or (dmin - self._mr) > yr:
            return None
        away = np.array([self.x - nearest[0], self.y - nearest[1]])
        nrm = np.linalg.norm(away)
        away = away / nrm if nrm > 1e-6 else np.array([-1.0, 0.0])
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        return [0.28 * (cy * away[0] + sy * away[1]), 0.28 * (-sy * away[0] + cy * away[1]), 0.0]

    # ---- act side (-> sim services/topics via the node's callbacks) ----
    def set_gait(self, name): self._act["set_gait"](name)
    def set_mode(self, mode): self.mode = mode; self._act["set_mode"](mode)
    def set_power(self, on): self._act["power"](bool(on))
    def behavior(self, name): self._act["behavior"](name)

    def request_action(self, name):
        if name == "reset":
            self._act["reset"]()
        else:                                # 'self_right' -> sim behavior handler
            self._act["behavior"](name)
