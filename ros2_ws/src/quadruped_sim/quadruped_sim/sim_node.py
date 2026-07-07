"""quadruped_sim / sim_node — the NATIVE sim-bridge.

Wraps the working native stack (MuJoCo physics + gait controller + sensors +
perception + safety, all inside `SimInterface`) and exposes it to ROS 2. The tight
control/physics loop stays NATIVE (in SimInterface's own thread, which also opens
the visible MuJoCo viewer); this node only PUBLISHES standard messages, SUBSCRIBES
/cmd_vel, and offers command services. The gait controller is never modified.

Clock authority: this node is the /clock source, so it runs on WALL time
(use_sim_time=false) and publishes sim time from `si.d.time`; every OTHER node
runs use_sim_time:=true.
"""
import os
import sys
import json
import math

ROOT = os.environ.get("QUADBOT_ROOT", "/home/piranut/quad_bot")
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
from rclpy.callback_groups import ReentrantCallbackGroup

from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, CompressedImage, CameraInfo, LaserScan, Imu, JointState, BatteryState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseArray, Pose, PoseStamped, TransformStamped
from std_msgs.msg import String, Int32MultiArray, Float32MultiArray
from std_srvs.srv import SetBool, Trigger
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from quadruped_interfaces.srv import Snapshot

from app.sim_interface import SimInterface
from app.perception import Perception
from app.sensors import base_pose, read_imu

LEGS = ["FL", "FR", "RL", "RR"]
JOINTS = [f"{L}_{j}" for L in LEGS for j in ("hip", "thigh", "calf")]

SENSOR_QOS = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                        history=QoSHistoryPolicy.KEEP_LAST, depth=5)
LATCHED = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE,
                     durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                     history=QoSHistoryPolicy.KEEP_LAST, depth=1)
STATE_QOS = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE,
                       history=QoSHistoryPolicy.KEEP_LAST, depth=5)


class SimNode(Node):
    def __init__(self):
        super().__init__("sim_node")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=False)])  # clock source
        self.declare_parameter("viewer", True)
        show_viewer = self.get_parameter("viewer").value
        if isinstance(show_viewer, str):
            show_viewer = show_viewer.lower() in ("true", "1", "yes")

        self.si = SimInterface(viewer=show_viewer)
        self.si.perception = Perception(self.si)
        self.si.ros_mode = True
        self.si.autopilot = lambda si: None       # /cmd_vel drives auto_cmd; no local FSM
        # The sim loop shares a process with the ROS executor + GUI/autonomy nodes;
        # measured loop jitter is ~30 ms, but a modest watchdog buffer (1.0 s vs the
        # native 0.5 s) absorbs multi-process scheduling spikes while still catching a
        # genuinely dead loop. Physics is deterministic per-step, so a wall-clock
        # stall is not a control hazard. Documented in ARCHITECTURE.md.
        self.si.watchdog.timeout = 1.0
        self.si.start()
        m = self.si.m
        self.marker_world = []
        for i in range(4):
            try:
                g = m.geom(f"mk{i}")
                self.marker_world.append((i, float(g.pos[0]), float(g.pos[1]), float(g.pos[2])))
            except Exception:
                pass
        cw, ch = int(self.si.cfg["camera"]["width"]), int(self.si.cfg["camera"]["height"])
        fovy = float(m.vis.global_.fovy)
        self.fx = self.fy = ch / (2.0 * math.tan(math.radians(fovy) / 2.0))
        self.cx, self.cy, self.cam_w, self.cam_h = cw / 2.0, ch / 2.0, cw, ch

        # ---- publishers ----
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        # publish the camera as compressed JPEG (the sim already encodes it): ~15 KB
        # vs a 500 KB raw Image -> far less serialization in the sim thread + no
        # re-encode in the GUI. image_transport convention: <base>/compressed.
        self.pub_img = self.create_publisher(CompressedImage, "/camera/image_raw/compressed", SENSOR_QOS)
        self.pub_caminfo = self.create_publisher(CameraInfo, "/camera/camera_info", LATCHED)
        self.pub_scan = self.create_publisher(LaserScan, "/scan", SENSOR_QOS)
        self.pub_odom = self.create_publisher(Odometry, "/odom", SENSOR_QOS)
        self.pub_imu = self.create_publisher(Imu, "/imu", SENSOR_QOS)
        self.pub_joints = self.create_publisher(JointState, "/joint_states", SENSOR_QOS)
        self.pub_batt = self.create_publisher(BatteryState, "/battery", STATE_QOS)
        self.pub_state = self.create_publisher(String, "/robot_state", STATE_QOS)
        self.pub_movers = self.create_publisher(PoseArray, "/movers", SENSOR_QOS)
        self.pub_leader = self.create_publisher(PoseStamped, "/leader", SENSOR_QOS)
        self.pub_gt = self.create_publisher(PoseStamped, "/ground_truth_pose", SENSOR_QOS)
        # noisy odom is only meaningful for the navigation+AMCL demo; mapping (SLAM)
        # and the ground_truth-localization fallback both use clean odom.
        loc = self.si.cfg["sim"].get("localization_source", "amcl")
        nav = os.environ.get("QUADBOT_MODE", "mapping") == "navigation"
        self.odom_source = self.si.cfg["sim"].get("odom_source", "ground_truth") if (nav and loc == "amcl") else "ground_truth"
        self.odom_drift = float(self.si.cfg["sim"].get("odom_drift", 0.03))
        self._drift = np.zeros(3)      # accumulated odom drift [x, y, yaw] (noisy mode)
        self._prev_true = None
        self.pub_markers = self.create_publisher(PoseArray, "/markers", LATCHED)
        self.pub_detected = self.create_publisher(Int32MultiArray, "/detected_markers", STATE_QOS)
        self.pub_events = self.create_publisher(String, "/events", STATE_QOS)
        self._ev_i = 0
        self.tf = TransformBroadcaster(self)
        self.tf_static = StaticTransformBroadcaster(self)

        # ---- subscriptions (commands) ----
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(String, "/set_gait", lambda msg: self.si.set_gait(msg.data), 10)
        self.create_subscription(String, "/set_mode", lambda msg: self.si.set_mode(msg.data), 10)
        self.create_subscription(String, "/behavior", lambda msg: self.si.behavior(msg.data), 10)
        self.create_subscription(Float32MultiArray, "/set_pose", self.on_set_pose, 10)

        # ---- services ----
        self.create_service(SetBool, "/power", lambda r, s: self._sb(self.si.set_power, r, s))
        self.create_service(SetBool, "/estop", lambda r, s: self._sb(self.si.set_estop, r, s))
        self.create_service(SetBool, "/careful", lambda r, s: self._sb(self.si.set_careful, r, s))
        self.create_service(SetBool, "/record", self.on_record)
        self.create_service(Trigger, "/reset", self.on_reset)
        self.create_service(Snapshot, "/snapshot", self.on_snapshot)
        # test/demo hooks (mirror the native SimInterface tipover + battery drain)
        self.create_service(Trigger, "/tipover", self.on_tipover)
        self.create_service(Trigger, "/drain_battery", self.on_drain_battery)

        # ALL sensor publishing runs in the SimInterface loop thread (via on_tick),
        # decimated by tick count. Publishing from executor timers instead made those
        # threads contend with the sim loop for the Python GIL and capped the sim at
        # ~0.46x real time; doing it inline in the one sim thread removes that
        # contention (the heavy camera frame was already published this way).
        self._pub_i = 0
        self.si.on_tick = self._sim_tick
        cbg = ReentrantCallbackGroup()
        self._last_cmd_t = 0.0                    # /cmd_vel staleness -> stand
        self.create_timer(0.1, self.tick_cmd_watchdog, callback_group=cbg)
        self.publish_static_tf()
        self.publish_markers()
        self.publish_caminfo()
        self.get_logger().info("sim_node up: viewer + sensor/state publishing")

    # ---------- command handlers ----------
    def on_cmd_vel(self, msg):
        import time as _t
        self.si.auto_cmd[:] = [msg.linear.x, msg.linear.y, msg.angular.z]
        self._last_cmd_t = _t.monotonic()

    def tick_cmd_watchdog(self):
        import time as _t
        if _t.monotonic() - self._last_cmd_t > 0.4:   # publisher stopped -> stand
            self.si.auto_cmd[:] = 0.0

    def on_set_pose(self, msg):
        d = list(msg.data) + [None] * 4
        self.si.set_pose(height=d[0], roll=d[1], pitch=d[2], yaw=d[3])

    def _sb(self, fn, req, resp):
        fn(bool(req.data)); resp.success = True; resp.message = "ok"
        return resp

    def on_record(self, req, resp):
        r = self.si.perception.set_recording(bool(req.data))
        resp.success = True; resp.message = f"recording={r.get('recording')}"
        return resp

    def on_reset(self, req, resp):
        self.si.request_action("reset"); resp.success = True; resp.message = "reset"
        return resp

    def on_tipover(self, req, resp):
        self.si.request_action("tipover"); resp.success = True; resp.message = "tipover"
        return resp

    def on_drain_battery(self, req, resp):
        self.si.batt.consumed_wh = self.si.batt.capacity_wh * 0.85   # -> ~15%
        resp.success = True; resp.message = "battery drained"
        return resp

    def on_snapshot(self, req, resp):
        r = self.si.perception.save_snapshot(prefix=req.prefix or "snap")
        resp.ok = bool(r.get("ok")); resp.path = r.get("path", "") or ""
        ids = r.get("ids", [])
        resp.marker = int(ids[0]) if ids else -1
        return resp

    # ---------- publishing (runs in the SimInterface loop thread) ----------
    def now(self):
        return rclpy.time.Time(seconds=float(self.si.d.time)).to_msg()

    def _sim_tick(self, si):
        # sim thread: publish everything here (decimated by tick count) so no
        # executor timer competes with the sim loop for the GIL. The loop runs at
        # ~100 Hz sim, so i%4 -> ~25 Hz sim, i%5 -> ~20 Hz (camera), etc.
        i = self._pub_i = self._pub_i + 1
        try:
            if i % 4 == 0:  self.tick_clock()
            if i % 4 == 1:  self.tick_fast()        # odom/tf/imu/joints (offset phase)
            if i % 5 == 0:  self.tick_camera()
            if i % 8 == 3:  self.tick_scan()
            if i % 10 == 5: self.tick_state()
            if i % 33 == 0: self.tick_slow()
        except Exception as e:
            self.si.auto_status = f"publish error: {e}"

    def tick_clock(self):
        c = Clock(); c.clock = self.now(); self.pub_clock.publish(c)

    def tick_fast(self):
        stamp = self.now()
        p, R, yaw = base_pose(self.si.m, self.si.d)
        vel = self.si.d.qvel
        # ground-truth pose (world == map frame) for AMCL seeding + telemetry
        gt = PoseStamped(); gt.header.stamp = stamp; gt.header.frame_id = "map"
        gt.pose.position.x, gt.pose.position.y = float(p[0]), float(p[1])
        gt.pose.orientation.w = math.cos(yaw / 2.0); gt.pose.orientation.z = math.sin(yaw / 2.0)
        self.pub_gt.publish(gt)
        # odom pose: ground truth, or (noisy) truth + accumulated drift so SLAM/AMCL
        # correction is demonstrable. Drift is a random walk scaled by motion.
        ox, oy, oyaw = float(p[0]), float(p[1]), float(yaw)
        if self.odom_source == "noisy":
            if self._prev_true is not None:
                dm = math.hypot(ox - self._prev_true[0], oy - self._prev_true[1])
                # systematic yaw bias (odom frame slowly rotates) + small random walk;
                # grows with distance travelled so AMCL's correction is visible.
                self._drift[2] += self.odom_drift * dm
                self._drift[0] += np.random.normal(0.0, 0.5 * self.odom_drift * dm)
                self._drift[1] += np.random.normal(0.0, 0.5 * self.odom_drift * dm)
            self._prev_true = (ox, oy, oyaw)
            c, s = math.cos(self._drift[2]), math.sin(self._drift[2])
            ox, oy, oyaw = (c * ox - s * oy + self._drift[0],
                            s * ox + c * oy + self._drift[1], oyaw + self._drift[2])
        oq_w, oq_z = math.cos(oyaw / 2.0), math.sin(oyaw / 2.0)
        od = Odometry()
        od.header.stamp = stamp; od.header.frame_id = "odom"; od.child_frame_id = "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = ox, oy, float(p[2])
        od.pose.pose.orientation.w = oq_w; od.pose.pose.orientation.z = oq_z
        od.twist.twist.linear.x = float(vel[0]); od.twist.twist.linear.y = float(vel[1]); od.twist.twist.linear.z = float(vel[2])
        od.twist.twist.angular.x = float(vel[3]); od.twist.twist.angular.y = float(vel[4]); od.twist.twist.angular.z = float(vel[5])
        self.pub_odom.publish(od)
        tfm = TransformStamped()
        tfm.header.stamp = stamp; tfm.header.frame_id = "odom"; tfm.child_frame_id = "base_link"
        tfm.transform.translation.x, tfm.transform.translation.y, tfm.transform.translation.z = ox, oy, float(p[2])
        tfm.transform.rotation = od.pose.pose.orientation
        self.tf.sendTransform([tfm])     # lidar_link is a static base_link child
        imu = read_imu(self.si.m, self.si.d)
        im = Imu(); im.header.stamp = stamp; im.header.frame_id = "imu_link"
        im.orientation = od.pose.pose.orientation
        im.linear_acceleration.x, im.linear_acceleration.y, im.linear_acceleration.z = [float(x) for x in imu["acc"]]
        im.angular_velocity.x, im.angular_velocity.y, im.angular_velocity.z = [float(x) for x in imu["gyro"]]
        self.pub_imu.publish(im)
        js = JointState(); js.header.stamp = stamp; js.name = JOINTS
        js.position = [float(x) for x in self.si.d.qpos[7:19]]
        js.velocity = [float(x) for x in self.si.d.qvel[6:18]]
        self.pub_joints.publish(js)

    def tick_camera(self):
        jpg = self.si.camera_jpeg()
        if not jpg:
            return
        ci = CompressedImage(); ci.header.stamp = self.now(); ci.header.frame_id = "camera_link"
        ci.format = "jpeg"; ci.data = jpg if isinstance(jpg, (bytes, bytearray)) else bytes(jpg)
        self.pub_img.publish(ci)

    def tick_scan(self):
        scan = self.si.scan()
        if scan is None:
            return
        n = len(scan["angles"])
        # re-index the world-referenced ranges into the BODY frame so the scan
        # rotates with the robot (slam_toolbox scan-matching needs this to estimate
        # heading). lidar_link is a rigid base_link child; body angle 0 = forward.
        _, _, yaw = base_pose(self.si.m, self.si.d)
        inc = 2 * math.pi / n
        shift = int(round(yaw / inc)) % n
        ranges = np.roll(np.asarray(scan["ranges"], float), -shift)
        ls = LaserScan(); ls.header.stamp = self.now(); ls.header.frame_id = "lidar_link"
        ls.angle_min = 0.0
        ls.angle_increment = float(inc)
        ls.angle_max = float(2 * math.pi - inc)
        ls.range_min = 0.0; ls.range_max = float(self.si.lidar.range_max)
        ls.ranges = [float(r) for r in ranges]
        self.pub_scan.publish(ls)

    def tick_state(self):
        stamp = self.now()
        self.pub_state.publish(String(data=json.dumps(self.si.snapshot())))
        pa = PoseArray(); pa.header.stamp = stamp; pa.header.frame_id = "odom"
        for n in ("mover1", "mover2"):
            mp = self.si.mocap_world(n)
            ps = Pose(); ps.position.x, ps.position.y, ps.position.z = float(mp[0]), float(mp[1]), float(mp[2])
            ps.orientation.w = 1.0; pa.poses.append(ps)
        self.pub_movers.publish(pa)
        lp = self.si.mocap_world("leader")
        ld = PoseStamped(); ld.header.stamp = stamp; ld.header.frame_id = "odom"
        ld.pose.position.x, ld.pose.position.y, ld.pose.position.z = float(lp[0]), float(lp[1]), float(lp[2])
        ld.pose.orientation.w = 1.0
        self.pub_leader.publish(ld)
        ids = getattr(self.si.perception, "last_ids", []) if self.si.perception else []
        self.pub_detected.publish(Int32MultiArray(data=[int(i) for i in ids]))

    def tick_slow(self):
        b = BatteryState(); b.header.stamp = self.now()
        b.percentage = float(self.si.batt.pct) / 100.0
        b.voltage = float("nan"); b.present = True
        b.power_supply_status = 2 if self.si.snapshot().get("power") else 3
        self.pub_batt.publish(b)
        # publish any new sim-side events (power/estop/fall/watchdog/...) to /events
        evs = self.si.events.events
        while self._ev_i < len(evs):
            self.pub_events.publish(String(data=json.dumps(evs[self._ev_i]))); self._ev_i += 1

    # ---------- latched one-shots ----------
    def publish_static_tf(self):
        stamp = self.now(); tfs = []
        for child, xyz in (("camera_link", (0.3, 0.0, 0.05)), ("imu_link", (-0.02, 0.0, 0.04)),
                           ("lidar_link", (0.0, 0.0, 0.0))):
            t = TransformStamped()
            t.header.stamp = stamp; t.header.frame_id = "base_link"; t.child_frame_id = child
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
            t.transform.rotation.w = 1.0
            tfs.append(t)
        self.tf_static.sendTransform(tfs)

    def publish_markers(self):
        pa = PoseArray(); pa.header.stamp = self.now(); pa.header.frame_id = "odom"
        for (i, x, y, z) in self.marker_world:
            ps = Pose(); ps.position.x, ps.position.y, ps.position.z = x, y, z
            ps.orientation.w = 1.0; pa.poses.append(ps)
        self.pub_markers.publish(pa)

    def publish_caminfo(self):
        ci = CameraInfo(); ci.header.frame_id = "camera_link"
        ci.width, ci.height = self.cam_w, self.cam_h
        ci.k = [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]
        ci.p = [self.fx, 0.0, self.cx, 0.0, 0.0, self.fy, self.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        ci.distortion_model = "plumb_bob"; ci.d = [0.0] * 5
        self.pub_caminfo.publish(ci)

    def destroy_node(self):
        try:
            self.si.stop()
        except Exception:
            pass
        super().destroy_node()


def main():
    from rclpy.executors import MultiThreadedExecutor
    rclpy.init()
    node = SimNode()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
