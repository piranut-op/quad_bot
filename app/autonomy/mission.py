"""Mission executor - waypoint list + the full mission/safety state machine.

Autopilot (run every control tick in the sim thread while in auto/follow mode):

    IDLE -> STANDUP -> NAVIGATE(wp_i) -> [INSPECT] -> REACHED -> next
         -> MISSION_COMPLETE, plus FOLLOW, RETURN_HOME, and FALLEN->SELF_RIGHT->resume.

Priority each tick: fall recovery (self-right, then resume) > low-battery return-home
> follow mode > the waypoint FSM. Navigation is A* (static + geofence + live moving-
obstacle disks) with pure-pursuit tracking, replanning, and forward/omni speed limits.
INSPECT rotates to face the nearest ArUco marker, snapshots it, and logs id+time+pose.
"""
import threading
import numpy as np

from ..config import CFG
from .planner import Planner


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Mission:
    def __init__(self, si):
        self.si = si
        self.planner = Planner(si.mapper)
        self._lock = threading.Lock()
        self.waypoints = []
        self.path = []
        self.state = "IDLE"
        self.cur = 0
        self.patrol = False
        self.paused = False
        self.dist_remaining = 0.0
        self.inspections = []
        self.started_wall = None
        self.batt_start = None
        self.report_path = None
        self._last_plan_t = -1e9
        self._phase_t = 0.0
        self._inspect_t = 0.0
        self._resume_state = None
        self._rth_done = False        # low-battery RTH latched once
        self._home = (0.0, 0.0)

        p, a, c = CFG["planner"], CFG["avoidance"], CFG["controller"]
        self.tol = float(p["waypoint_tol"])
        self.replan_period = float(p["replan_period_s"])
        self.goal_slow = float(p["goal_slowdown"])
        self.cruise = float(a["approach_speed"])
        self.hgain = float(a["heading_gain"])
        self.yaw_max = float(c["yaw_rate_max"])
        self.low_batt = float(CFG["battery"]["low_return_pct"])
        self.Ld = 0.55
        f = CFG["follow"]
        self.follow_dist = float(f["distance"]); self.follow_tol = float(f["distance_tol"])
        self.follow_vmax = float(f["max_speed"])

        # ArUco marker world positions (geom pos; marker mkN carries ArUco id N)
        self.markers = {}
        for i in range(4):
            try:
                g = si.m.geom(f"mk{i}")
                self.markers[i] = (float(g.pos[0]), float(g.pos[1]))
            except Exception:
                pass

    # ================= waypoint editing (Flask thread) =================
    def edit_waypoints(self, payload):
        op = payload.get("op")
        with self._lock:
            if op == "add":
                self.waypoints.append(dict(x=float(payload["x"]), y=float(payload["y"]),
                                           inspect=bool(payload.get("inspect", False)),
                                           done=False, reached_t=None))
                self.si.events.log("waypoint", f"waypoint {len(self.waypoints)} added"
                                   + (" [INSPECT]" if payload.get("inspect") else ""),
                                   self.si.d.time, payload["x"], payload["y"])
            elif op == "delete":
                i = int(payload["i"])
                if 0 <= i < len(self.waypoints):
                    self.waypoints.pop(i)
            elif op == "toggle_inspect":
                i = int(payload["i"])
                if 0 <= i < len(self.waypoints):
                    self.waypoints[i]["inspect"] = not self.waypoints[i]["inspect"]
            elif op == "reorder":
                order = [int(k) for k in payload["order"]]
                if sorted(order) == list(range(len(self.waypoints))):
                    self.waypoints = [self.waypoints[k] for k in order]
            elif op == "clear":
                self.waypoints = []; self.path = []
                self.si.events.log("waypoint", "waypoints cleared", self.si.d.time)
        return dict(ok=True, waypoints=self.waypoint_list())

    def waypoint_list(self):
        with self._lock:
            return [dict(x=round(w["x"], 2), y=round(w["y"], 2), inspect=w["inspect"], done=w["done"])
                    for w in self.waypoints]

    # ================= mission commands (Flask thread) =================
    def command(self, cmd, payload):
        if cmd == "execute":
            self._start(bool(payload.get("patrol", False)))
        elif cmd == "pause":
            self.paused = True; self.si.events.log("mission", "paused", self.si.d.time)
        elif cmd == "resume":
            self.paused = False; self.si.events.log("mission", "resumed", self.si.d.time)
        elif cmd == "abort":
            self._abort()
        elif cmd == "patrol":
            self.patrol = bool(payload.get("patrol", False))
        elif cmd == "return_home":
            self._begin_rth(manual=True)
        return dict(ok=True)

    def _start(self, patrol):
        with self._lock:
            if not self.waypoints:
                return
            self.patrol = patrol
            for w in self.waypoints:
                w["done"] = False; w["reached_t"] = None
            self.cur = 0; self.paused = False
            self.path = []; self.inspections = []; self.report_path = None
            self._rth_done = False
            self.state = "STANDUP"; self._phase_t = self.si.d.time
            self.started_wall = self.si.d.time
            self.batt_start = self.si.batt.pct
        self.si.set_power(True)
        self.si.set_gait(CFG["controller"]["default_gait"])   # autonomy uses the stable trot
        self.si.set_mode("auto")
        self.si.events.log("mission", f"mission started ({len(self.waypoints)} wp"
                           + (", patrol" if patrol else "") + ")", self.si.d.time)

    def _abort(self):
        self.state = "ABORT"; self.path = []
        self.si.set_mode("idle"); self.si.auto_cmd[:] = 0
        self.si.events.log("mission", "ABORT", self.si.d.time)
        self._finish("ABORT")

    def _begin_rth(self, manual=False):
        self._resume_state = None
        self.state = "RETURN_HOME"; self.path = []; self._last_plan_t = -1e9
        self.si.set_power(True)
        self.si.set_gait(CFG["controller"]["default_gait"])
        self.si.set_mode("auto")
        self.si.events.log("mission", "RETURN HOME" + (" (manual)" if manual else " (low battery)"),
                           self.si.d.time)

    # ================= autopilot (sim thread) =================
    def autopilot(self, si):
        x, y, yaw = si.robot_xyyaw()
        t = si.d.time
        b = si.batt.pct

        # --- fall recovery (overrides everything) ---
        if si.fallen and self.state not in ("SELF_RIGHT", "IDLE", "MISSION_COMPLETE", "ABORT"):
            self._resume_state = self.state
            self.state = "SELF_RIGHT"; self._phase_t = t
            si.request_action("self_right")
            si.events.log("fall", "FALL during mission -> self-right", t, x, y)
        if self.state == "SELF_RIGHT":
            si.auto_cmd[:] = 0.0; si.auto_status = "self-righting"
            snap = si.snapshot()
            if (not si.fallen) and snap.get("height", 0) > 0.25 and (t - self._phase_t) > 1.2:
                self.state = self._resume_state or "IDLE"
                self._last_plan_t = -1e9
                si.events.log("mission", f"recovered -> resuming {self.state}", t, x, y)
            return

        # --- yield to a moving obstacle (any active state): back away so a
        #     kinematic mover cannot ram us. FSM state is preserved and resumes. ---
        active = (si.mode == "follow") or \
            (self.state not in ("SELF_RIGHT", "IDLE", "MISSION_COMPLETE", "ABORT"))
        if active and not si.fallen:
            yv = si.yield_from_movers()
            if yv is not None:
                si.auto_cmd[:] = yv
                si.auto_status = "yielding to moving obstacle"
                return

        # --- low-battery auto return-home (latched) ---
        if (not self._rth_done) and b < self.low_batt and \
                self.state not in ("RETURN_HOME", "IDLE", "MISSION_COMPLETE", "ABORT"):
            self._rth_done = True
            si.events.log("battery", f"LOW BATTERY {b:.0f}% -> auto return home", t, x, y)
            self._begin_rth()

        # --- follow mode (a driving mode, not the waypoint mission) ---
        if si.mode == "follow":
            self._follow_leader(si, x, y, yaw, t)
            return

        if self.paused or self.state in ("IDLE", "ABORT", "MISSION_COMPLETE"):
            si.auto_cmd[:] = 0.0; si.auto_status = self.state.lower()
            return

        if self.state == "STANDUP":
            si.auto_cmd[:] = 0.0; si.auto_status = "standing up"
            snap = si.snapshot()
            if snap.get("height", 0) > 0.25 and snap.get("tilt", 90) < 20 and (t - self._phase_t) > 1.0:
                self.state = "NAVIGATE"; self._last_plan_t = -1e9
            return

        if self.state == "NAVIGATE":
            wp = self._cur_wp()
            if wp is None:
                self._complete(si); return
            reached = self._drive_to(si, x, y, yaw, t, (wp["x"], wp["y"]),
                                     status=f"navigate wp {self.cur+1}/{len(self.waypoints)}")
            if reached:
                self._reach(si, wp, t, x, y)
            return

        if self.state == "INSPECT":
            self._inspect(si, x, y, yaw, t)
            return

        if self.state == "RETURN_HOME":
            reached = self._drive_to(si, x, y, yaw, t, self._home, status="return home")
            if reached:
                si.auto_cmd[:] = 0.0
                si.behavior("sit")
                self.state = "IDLE"
                si.events.log("mission", "HOME reached - parked", t, x, y)
                self._finish("RETURN_HOME")
            return

    # ---- shared drive-to-goal (plan + pure-pursuit + speed limit) ----
    def _drive_to(self, si, x, y, yaw, t, goal, status=""):
        blocked = self.planner.path_blocked(self.path) if self.path else False
        if (not self.path) or (t - self._last_plan_t > self.replan_period) or blocked:
            newp = self.planner.plan((x, y), goal)
            if blocked and newp:
                si.events.log("replan", "path blocked -> replanned", t, x, y)
            if newp:
                self.path = newp
            self._last_plan_t = t
        if not self.path:
            si.auto_cmd[:] = 0.0; si.auto_status = "no path - waiting"
            return False
        dist_goal = float(np.hypot(goal[0] - x, goal[1] - y))
        self.dist_remaining = self._path_len(x, y)
        if dist_goal < self.tol:
            return True
        tgt = self._lookahead(x, y, goal)
        herr = wrap(np.arctan2(tgt[1] - y, tgt[0] - x) - yaw)
        v = self.cruise
        if dist_goal < self.goal_slow:
            v *= max(0.3, dist_goal / self.goal_slow)
        v *= max(0.0, np.cos(herr))
        wz = float(np.clip(self.hgain * herr, -self.yaw_max, self.yaw_max))
        v = si.limit_speed(v)
        si.auto_cmd[:] = [v, 0.0, wz]
        si.auto_status = status
        return False

    def _cur_wp(self):
        with self._lock:
            if 0 <= self.cur < len(self.waypoints):
                return self.waypoints[self.cur]
        return None

    def _lookahead(self, x, y, goal):
        if not self.path:
            return goal
        d = [np.hypot(p[0] - x, p[1] - y) for p in self.path]
        j = int(np.argmin(d))
        while j < len(self.path) - 1 and np.hypot(self.path[j][0] - x, self.path[j][1] - y) < self.Ld:
            j += 1
        return self.path[j]

    def _path_len(self, x, y):
        if not self.path:
            return 0.0
        pts = [[x, y]] + self.path
        return float(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])))

    # ---- waypoint reached / inspect / advance ----
    def _reach(self, si, wp, t, x, y):
        with self._lock:
            wp["done"] = True; wp["reached_t"] = round(t, 2)
        si.auto_cmd[:] = 0.0
        si.events.log("waypoint", f"reached waypoint {self.cur+1}", t, x, y)
        if wp["inspect"]:
            self.state = "INSPECT"; self._inspect_t = t
        else:
            self._advance(si, t)

    def _inspect(self, si, x, y, yaw, t):
        si.auto_cmd[:] = 0.0
        if not self.markers:
            self._advance(si, t); return
        mid, (mx, my) = min(self.markers.items(), key=lambda kv: np.hypot(kv[1][0] - x, kv[1][1] - y))
        herr = wrap(np.arctan2(my - y, mx - x) - yaw)
        si.auto_cmd[:] = [0.0, 0.0, float(np.clip(self.hgain * herr, -self.yaw_max, self.yaw_max))]
        si.auto_status = f"inspecting marker {mid}"
        detected = si.snapshot().get("markers", [])
        facing = abs(herr) < 0.18
        timed_out = (t - self._inspect_t) > 6.0
        if (facing and detected) or timed_out:
            seen = detected[0] if detected else None
            r = si.perception.save_snapshot(prefix="inspect", meta=seen)
            rec = dict(marker=(seen if seen is not None else "none"), t=round(t, 2),
                       x=round(x, 2), y=round(y, 2), snapshot=r.get("name"))
            self.inspections.append(rec)
            si.events.log("inspect", f"INSPECT marker {rec['marker']} -> {rec['snapshot']}", t, x, y)
            self._advance(si, t)

    def _advance(self, si, t):
        self.path = []
        with self._lock:
            self.cur += 1
            n = len(self.waypoints)
            if self.cur >= n:
                if self.patrol:
                    for w in self.waypoints:
                        w["done"] = False; w["reached_t"] = None
                    self.cur = 0
                    si.events.log("mission", "patrol loop - restarting", t)
                    self.state = "NAVIGATE"; self._last_plan_t = -1e9
                    return
                self.cur = n; done = True
            else:
                done = False
        if done:
            self._complete(si)
        else:
            self.state = "NAVIGATE"; self._last_plan_t = -1e9

    def _complete(self, si):
        self.state = "MISSION_COMPLETE"; self.path = []
        si.auto_cmd[:] = 0.0; si.set_mode("idle")
        si.events.log("mission", "MISSION COMPLETE", si.d.time)
        self._finish("COMPLETE")

    # ---- follow mode ----
    def _follow_leader(self, si, x, y, yaw, t):
        lx, ly = si.mocap_world("leader")[:2]
        dist = float(np.hypot(lx - x, ly - y))
        herr = wrap(np.arctan2(ly - y, lx - x) - yaw)
        err = dist - self.follow_dist
        if abs(err) < self.follow_tol:
            v = 0.0
        elif err > 0:                                     # too far -> approach (higher gain
            v = min(self.follow_vmax, 1.8 * err) * max(0.0, np.cos(herr))   # cuts standoff lag)
            v = si.limit_speed(v)                          # keep avoidance active
        else:                                             # too close -> back off
            v = max(-0.5 * self.follow_vmax, 1.8 * err)
        wz = float(np.clip(self.hgain * herr, -self.yaw_max, self.yaw_max))
        si.auto_cmd[:] = [v, 0.0, wz]
        si.auto_status = f"follow (d={dist:.1f}m)"

    # ================= telemetry / report =================
    def status(self):
        with self._lock:
            n = len(self.waypoints)
            done = sum(1 for w in self.waypoints if w["done"])
        return dict(mission_state=self.state,
                    mission_progress=(f"{done}/{n}" if n else "—"),
                    dist_remaining=round(self.dist_remaining, 2))

    def _finish(self, how):
        try:
            from ..reporting import build_report
            self.report_path = build_report(self, self.si, how)
            if self.report_path:
                self.si.events.log("report", f"mission report -> {self.report_path}", self.si.d.time)
        except Exception as e:                            # reporting is optional (CP10)
            self.si.events.log("report", f"report skipped: {e}", self.si.d.time)

    def generate_report(self):
        if not self.report_path:
            self._finish(self.state)
        return self.report_path
