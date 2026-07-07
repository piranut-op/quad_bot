"""Occupancy-grid mapping from the 2-D LiDAR + no-go zone geofencing.

A log-odds occupancy grid is built continuously from the LiDAR as the robot moves
(free along each ray, occupied at the endpoint). The same grid, inflated by a
safety radius and unioned with operator-drawn no-go zones, is what the A* planner
(CP7) and the local avoidance (CP8) treat as blocked. Grid <-> world uses the
extents in config `mapping.size_m`.
"""
import base64
import threading
import numpy as np
import cv2

from ..config import CFG

try:
    from scipy.ndimage import binary_dilation
except Exception:                      # pragma: no cover - fallback if scipy missing
    binary_dilation = None


class Mapper:
    def __init__(self, si):
        self.si = si
        mc = CFG["mapping"]
        self.res = float(mc["resolution"])
        self.xmin, self.xmax, self.ymin, self.ymax = [float(v) for v in mc["size_m"]]
        self.nx = int(round((self.xmax - self.xmin) / self.res))
        self.ny = int(round((self.ymax - self.ymin) / self.res))
        self.hit = float(mc["hit_logodds"])
        self.miss = float(mc["miss_logodds"])
        self.occ_thr_lo = np.log(float(mc["occ_threshold"]) / (1 - float(mc["occ_threshold"])))
        self.L = np.zeros((self.ny, self.nx), np.float32)      # log-odds
        self.LCLAMP = 6.0
        self._lock = threading.Lock()
        self.zones = []                    # [x0,x1,y0,y1] world-rect no-go zones
        self.trail = []                    # recent robot xy
        self._static_cache = None          # cached static (occupancy inflated + zones)
        self._infl_dirty = True
        r = float(CFG["planner"]["inflation_radius"]) / self.res
        self._infl_iters = max(1, int(round(r)))
        self._dynamic = []                 # current moving-obstacle centres [(x,y)]
        self._dyn_r = float(CFG["avoidance"]["dynamic_radius"])
        self._dyn_skip = 0.35              # lidar hits within this of a mover are NOT baked
                                           # into the static grid (kept as a dynamic disk)

    # ---------- world <-> cell ----------
    def w2c(self, x, y):
        ix = int((x - self.xmin) / self.res)
        iy = int((y - self.ymin) / self.res)
        return ix, iy

    def c2w(self, ix, iy):
        return self.xmin + (ix + 0.5) * self.res, self.ymin + (iy + 0.5) * self.res

    def in_bounds(self, ix, iy):
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    # ---------- update (sim thread) ----------
    def set_dynamic(self, movers):
        """Latest moving-obstacle centres (from mocap ground truth)."""
        self._dynamic = [(float(x), float(y)) for x, y in movers]

    def _near_dynamic(self, x, y):
        r2 = self._dyn_skip * self._dyn_skip
        return any((x - mx) ** 2 + (y - my) ** 2 < r2 for (mx, my) in self._dynamic)

    def update(self, scan, robot_xy, yaw):
        ox, oy = float(scan["origin"][0]), float(scan["origin"][1])
        angles, ranges = scan["angles"], scan["ranges"]
        rmax = self.si.lidar.range_max
        with self._lock:
            for a, r in zip(angles, ranges):
                hit = r < rmax - 1e-3
                ex, ey = ox + r * np.cos(a), oy + r * np.sin(a)
                # keep moving obstacles OUT of the static grid (no smear); they are
                # handled as live dynamic disks in inflated(). Still free the ray.
                self._raycast(ox, oy, ex, ey, hit and not self._near_dynamic(ex, ey))
            self._infl_dirty = True
        # trail
        if not self.trail or (robot_xy[0] - self.trail[-1][0]) ** 2 + \
                (robot_xy[1] - self.trail[-1][1]) ** 2 > 0.04:
            self.trail.append([round(robot_xy[0], 2), round(robot_xy[1], 2)])
            if len(self.trail) > 600:
                self.trail = self.trail[-600:]

    def _raycast(self, x0, y0, x1, y1, hit):
        dist = np.hypot(x1 - x0, y1 - y0)
        n = max(1, int(dist / (self.res * 0.5)))
        for k in range(n):                              # free cells along the beam
            t = k / n
            ix, iy = self.w2c(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if self.in_bounds(ix, iy):
                self.L[iy, ix] = max(-self.LCLAMP, self.L[iy, ix] + self.miss)
        if hit:
            ix, iy = self.w2c(x1, y1)
            if self.in_bounds(ix, iy):
                self.L[iy, ix] = min(self.LCLAMP, self.L[iy, ix] + self.hit)

    # ---------- queries for planner / avoidance ----------
    def occupied(self):
        return self.L > self.occ_thr_lo

    def _static_blocked(self):
        """Cached static blocked grid = inflated occupancy UNION no-go zones."""
        with self._lock:
            if self._infl_dirty or self._static_cache is None:
                occ = self.occupied()
                blocked = binary_dilation(occ, iterations=self._infl_iters) \
                    if binary_dilation is not None else occ.copy()
                for (x0, x1, y0, y1) in self.zones:
                    ix0, iy0 = self.w2c(x0, y0); ix1, iy1 = self.w2c(x1, y1)
                    ix0, ix1 = sorted((max(0, ix0), min(self.nx - 1, ix1)))
                    iy0, iy1 = sorted((max(0, iy0), min(self.ny - 1, iy1)))
                    blocked[iy0:iy1 + 1, ix0:ix1 + 1] = True
                self._static_cache = blocked
                self._infl_dirty = False
            return self._static_cache

    def inflated(self):
        """Full blocked grid = static (cached) OR live moving-obstacle disks.
        Recomputed each call so the planner routes around movers' CURRENT position
        (not a smeared trail) - dynamic avoidance is replanning against this."""
        blocked = self._static_blocked().copy()
        if self._dynamic:
            ys, xs = np.ogrid[0:self.ny, 0:self.nx]
            rc = self._dyn_r / self.res
            for (mx, my) in self._dynamic:
                cx = (mx - self.xmin) / self.res
                cy = (my - self.ymin) / self.res
                blocked |= ((xs - cx) ** 2 + (ys - cy) ** 2) <= rc * rc
        return blocked

    def is_blocked(self, x, y):
        ix, iy = self.w2c(x, y)
        if not self.in_bounds(ix, iy):
            return True
        return bool(self.inflated()[iy, ix])

    def in_zone(self, x, y):
        return any(x0 <= x <= x1 and y0 <= y <= y1 for (x0, x1, y0, y1) in self.zones)

    # ---------- zones editing (Flask thread) ----------
    def edit_zones(self, payload):
        op = payload.get("op")
        if op == "add":
            z = [float(payload["x0"]), float(payload["x1"]), float(payload["y0"]), float(payload["y1"])]
            if abs(z[1] - z[0]) > 0.05 and abs(z[3] - z[2]) > 0.05:
                self.zones.append(z); self._infl_dirty = True
                self.si.events.log("zone", f"no-go zone added [{z[0]:.1f},{z[1]:.1f}]x[{z[2]:.1f},{z[3]:.1f}]",
                                   self.si.d.time)
        elif op == "clear":
            self.zones = []; self._infl_dirty = True
            self.si.events.log("zone", "no-go zones cleared", self.si.d.time)
        return dict(ok=True, zones=self.zones)

    # ---------- render for the GUI ----------
    def _grid_png(self):
        occ = self.occupied()
        blocked = self.inflated()
        img = np.full((self.ny, self.nx, 3), (18, 24, 32), np.uint8)      # unknown
        free = self.L < -0.3
        img[free] = (36, 44, 56)
        img[blocked] = (70, 60, 40)                                       # inflation halo
        img[occ] = (40, 30, 120)                                          # occupied (BGR-ish -> reddish in RGB)
        img = np.flipud(img)                                              # row0 = ymax (canvas top)
        ok, buf = cv2.imencode(".png", img)
        return base64.b64encode(buf).decode() if ok else None

    def web_state(self, si):
        snap = si.snapshot()
        mission = getattr(si, "mission", None)
        d = dict(
            ready=True,
            grid=self._grid_png(),
            zones=list(self.zones),
            trail=self.trail[-400:],
            movers=snap.get("movers", []),
            leader=snap.get("leader"),
            waypoints=mission.waypoint_list() if mission else [],
            path=mission.path if (mission and mission.path) else [],
        )
        return d
