"""Global path planner - A* over the inflated occupancy grid.

Plans in grid cells (8-connected, Euclidean cost + heuristic) across the Mapper's
inflated grid (obstacles grown by the safety radius, unioned with no-go zones), so
a returned path never crosses an occupied/inflated cell or a geofenced zone. The
raw grid path is string-pulled (line-of-sight) into a short list of world waypoints
for smooth pure-pursuit following. If start or goal sits in a blocked cell (robot
hugging an obstacle, goal near a wall) the nearest free cell is substituted.
"""
import heapq
import numpy as np

_SQRT2 = 1.41421356


class Planner:
    def __init__(self, mapper):
        self.m = mapper

    # ---- helpers ----
    def _nearest_free(self, blocked, ix, iy, max_r=25):
        ny, nx = blocked.shape
        if 0 <= ix < nx and 0 <= iy < ny and not blocked[iy, ix]:
            return ix, iy
        for r in range(1, max_r):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    for (cx, cy) in ((ix + dx, iy + dy), (ix + dy, iy + dx)):
                        if 0 <= cx < nx and 0 <= cy < ny and not blocked[cy, cx]:
                            return cx, cy
        return None

    def _los(self, blocked, a, b):
        """True if the straight grid line a->b is clear (Bresenham)."""
        (x0, y0), (x1, y1) = a, b
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err = dx - dy
        while True:
            if blocked[y0, x0]:
                return False
            if (x0, y0) == (x1, y1):
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy; x0 += sx
            if e2 < dx:
                err += dx; y0 += sy

    # ---- A* ----
    def plan(self, start_xy, goal_xy):
        m = self.m
        blocked = m.inflated()
        ny, nx = blocked.shape
        six, siy = m.w2c(*start_xy)
        gix, giy = m.w2c(*goal_xy)
        s = self._nearest_free(blocked, six, siy)
        g = self._nearest_free(blocked, gix, giy)
        if s is None or g is None:
            return None
        openh = [(0.0, s)]
        came = {}
        gcost = {s: 0.0}
        goal = g
        NB = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
              (-1, -1, _SQRT2), (-1, 1, _SQRT2), (1, -1, _SQRT2), (1, 1, _SQRT2)]
        while openh:
            _, cur = heapq.heappop(openh)
            if cur == goal:
                break
            cx, cy = cur
            base = gcost[cur]
            for dx, dy, w in NB:
                nxc, nyc = cx + dx, cy + dy
                if not (0 <= nxc < nx and 0 <= nyc < ny) or blocked[nyc, nxc]:
                    continue
                if dx and dy and (blocked[cy, nxc] or blocked[nyc, cx]):
                    continue                                   # no corner-cutting
                ng = base + w
                nc = (nxc, nyc)
                if ng < gcost.get(nc, 1e18):
                    gcost[nc] = ng; came[nc] = cur
                    h = np.hypot(nxc - goal[0], nyc - goal[1])
                    heapq.heappush(openh, (ng + h, nc))
        if goal not in came and goal != s:
            return None
        # reconstruct
        cells = [goal]
        while cells[-1] != s:
            cells.append(came[cells[-1]])
        cells.reverse()
        # string-pull to line-of-sight waypoints
        simplified = [cells[0]]
        i = 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self._los(blocked, cells[i], cells[j]):
                j -= 1
            simplified.append(cells[j]); i = j
        pts = [list(m.c2w(ix, iy)) for (ix, iy) in simplified]
        pts[-1] = [float(goal_xy[0]), float(goal_xy[1])]        # exact goal
        return pts

    def path_blocked(self, path):
        """True if any segment of an existing world path now crosses a blocked cell."""
        if not path or len(path) < 2:
            return False
        blocked = self.m.inflated()
        for a, b in zip(path[:-1], path[1:]):
            if not self._los(blocked, self.m.w2c(*a), self.m.w2c(*b)):
                return True
        return False
