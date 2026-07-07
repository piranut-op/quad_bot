"""Simulated sensors: onboard camera, 2-D LiDAR, IMU/orientation, battery.

All rendering here uses an OFFSCREEN mujoco.Renderer and must be created + called
from the thread that owns the MjData (the sim thread) - MuJoCo's GL context is
thread-bound. The GUI only ever consumes the numpy frames these produce.

Localization note: the map/telemetry use the simulator's GROUND-TRUTH base pose
(data.xpos/xmat of `base`). This stands in for a perfect external localization
system (mocap / RTK-GPS) so the autonomy stack can be demonstrated; it is the one
place we deliberately use sim truth (documented in the README).
"""
import numpy as np
import mujoco


def make_scene_option(obstacle_group=4):
    """A render option that shows obstacles (their geom group) plus the normal
    visual group, while keeping the robot's collision geoms (group 3) hidden."""
    opt = mujoco.MjvOption()
    opt.geomgroup[obstacle_group] = 1
    return opt


def base_pose(model, data):
    """Ground-truth base pose: (pos[3], R[3x3], yaw)."""
    bid = model.body("base").id
    p = data.xpos[bid].copy()
    R = data.xmat[bid].reshape(3, 3).copy()
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return p, R, yaw


class Camera:
    """Onboard forward camera + a 3rd-person world overview, both offscreen."""
    def __init__(self, model, cfg):
        self.model = model
        c = cfg["camera"]
        self.w, self.h = int(c["width"]), int(c["height"])
        self.fwd = float(c["fwd_offset"])
        self.elev = float(c["elevation_deg"])
        self.dist = float(c["distance"])
        self.opt = make_scene_option(cfg["lidar"]["obstacle_group"])
        self.r = None            # renderers are created lazily IN THE RENDER THREAD:
        self.r_over = None       # MuJoCo's GL/EGL context is thread-bound.
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._over = mujoco.MjvCamera()
        self._over.type = mujoco.mjtCamera.mjCAMERA_FREE

    def _ensure(self):
        if self.r is None:
            self.r = mujoco.Renderer(self.model, self.h, self.w)
            self.r_over = mujoco.Renderer(self.model, 480, 640)

    @staticmethod
    def _fast_flags(renderer):
        # planar floor reflection at grazing angles is pathologically slow; the
        # shadow pass adds little to an operator feed. Off -> ~40x faster.
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

    def render_onboard(self, data):
        """Forward-facing onboard RGB view, rigidly derived from base pose."""
        self._ensure()
        p, R, yaw = base_pose(self.model, data)
        cam = self._cam
        cam.lookat[:] = [p[0] + np.cos(yaw) * self.fwd,
                         p[1] + np.sin(yaw) * self.fwd,
                         p[2] + 0.03]
        cam.azimuth = float(np.degrees(yaw))
        cam.elevation = self.elev
        cam.distance = self.dist
        self.r.update_scene(data, camera=cam, scene_option=self.opt)
        self._fast_flags(self.r)
        return self.r.render()                                  # (h, w, 3) uint8

    def render_overview(self, data, focus=None):
        """3rd-person chase view that tracks the robot."""
        self._ensure()
        p, R, yaw = base_pose(self.model, data)
        cam = self._over
        cam.lookat[:] = p if focus is None else focus
        cam.azimuth = float(np.degrees(yaw)) + 150.0
        cam.elevation = -30.0
        cam.distance = 3.2
        self.r_over.update_scene(data, camera=cam, scene_option=self.opt)
        self._fast_flags(self.r_over)
        return self.r_over.render()


class Lidar:
    """Planar 360-deg ray-cast LiDAR, masked to the obstacle geom group so it
    returns obstacle/mover ranges only (never the robot or the floor)."""
    def __init__(self, model, cfg):
        self.model = model
        c = cfg["lidar"]
        self.n = int(c["n_beams"])
        self.range_max = float(c["range_max"])
        self.z = float(c["height"])
        self.angles = np.linspace(0.0, 2 * np.pi, self.n, endpoint=False)
        self.mask = np.zeros(6, np.uint8)
        self.mask[int(c["obstacle_group"])] = 1
        self._gid = np.zeros(1, np.int32)

    def scan(self, model, data):
        """Returns dict: ranges (n,), points_world (m,2), points_body (m,2),
        angles (n,), min_range, origin (2,). Non-hits -> range = range_max."""
        p, R, yaw = base_pose(model, data)
        origin = np.array([p[0], p[1], self.z])
        ranges = np.full(self.n, self.range_max)
        pts_w, pts_b = [], []
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        for i, a in enumerate(self.angles):
            vec = np.array([np.cos(a), np.sin(a), 0.0])
            dist = mujoco.mj_ray(model, data, origin, vec, self.mask, 1, -1, self._gid)
            if 0.0 <= dist <= self.range_max:
                ranges[i] = dist
                wx, wy = p[0] + dist * vec[0], p[1] + dist * vec[1]
                pts_w.append((wx, wy))
                # body frame (for the top-down panel): rotate world offset by -yaw
                dx, dy = dist * vec[0], dist * vec[1]
                pts_b.append((cy * dx - sy * dy, sy * dx + cy * dy))
        return dict(
            ranges=ranges, angles=self.angles.copy(),
            points_world=np.array(pts_w).reshape(-1, 2),
            points_body=np.array(pts_b).reshape(-1, 2),
            min_range=float(ranges.min()), origin=origin[:2].copy(),
        )


def read_imu(model, data):
    """Body-frame accel + gyro from the model's IMU sensors, plus ground-truth
    roll/pitch/yaw and body height (used for fall detection + telemetry)."""
    ai = model.sensor("acc").adr[0]
    gi = model.sensor("gyro").adr[0]
    acc = data.sensordata[ai:ai + 3].copy()
    gyro = data.sensordata[gi:gi + 3].copy()
    _, R, yaw = base_pose(model, data)
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    pitch = float(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    up_tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))   # angle of body-z from world-up
    bid = model.body("base").id
    return dict(acc=acc, gyro=gyro, roll=np.degrees(roll), pitch=np.degrees(pitch),
                yaw=np.degrees(yaw), tilt_deg=up_tilt, height=float(data.xpos[bid][2]))


class Battery:
    """Energy model: idle draw + joint mechanical power / efficiency, integrated
    to Wh and reported as % of pack capacity. `drain_scale` accelerates it so the
    low-battery return-home behaviour is demonstrable in a short session."""
    def __init__(self, cfg):
        c = cfg["battery"]
        self.capacity_wh = float(c["capacity_wh"])
        self.idle_w = float(c["idle_watts"])
        self.eff = float(c["motion_efficiency"])
        self.scale = float(c["drain_scale"])
        self.consumed_wh = 0.0
        self.watts = self.idle_w

    def update(self, tau, qvel, dt, powered=True):
        if not powered:
            self.watts = 0.0
            return
        mech = float(np.abs(np.asarray(tau) * np.asarray(qvel)).sum())   # |tau.qd| (W)
        self.watts = self.idle_w + mech / max(self.eff, 1e-3)
        self.consumed_wh += self.watts * self.scale * dt / 3600.0

    @property
    def pct(self):
        return max(0.0, 100.0 * (1.0 - self.consumed_wh / self.capacity_wh))

    def reset(self):
        self.consumed_wh = 0.0
