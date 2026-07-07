"""quadruped_autonomy / autonomy_node.

Runs the REUSED native Mapper + Planner + Mission (FSM) as a decoupled ROS 2 node
via the SimBridge facade. Builds the occupancy map from /scan + /odom, plans A*,
runs the mission autopilot and publishes /cmd_vel, and exposes waypoints/zones as
services and the mission as a RunMission action. Standard messages (/map, /path)
go out for RViz/tooling; /autonomy_map (JSON = mapper.web_state) feeds the GUI.
"""
import os
import sys
import json
import math
import time

ROOT = os.environ.get("QUADBOT_ROOT", "/home/piranut/quad_bot")
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy

from sensor_msgs.msg import LaserScan, BatteryState
from nav_msgs.msg import Odometry, OccupancyGrid, Path
from geometry_msgs.msg import Twist, PoseArray, PoseStamped, Pose
from std_msgs.msg import String, Int32MultiArray
from std_srvs.srv import SetBool, Trigger
from rosgraph_msgs.msg import Clock

from quadruped_interfaces.srv import AddWaypoint, AddZone, Snapshot
from quadruped_interfaces.action import RunMission

from quadruped_autonomy.sim_bridge import SimBridge
from app.config import CFG
from app.autonomy.mapping import Mapper
from app.autonomy.mission import Mission

BEST = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT, history=QoSHistoryPolicy.KEEP_LAST, depth=5)
LATCHED = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                     history=QoSHistoryPolicy.KEEP_LAST, depth=1)
REL = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, history=QoSHistoryPolicy.KEEP_LAST, depth=5)


def quat_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class AutonomyNode(Node):
    def __init__(self):
        super().__init__("autonomy_node")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])  # before timers
        # act-side clients / publishers to the sim
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_gait = self.create_publisher(String, "/set_gait", 10)
        self.pub_mode = self.create_publisher(String, "/set_mode", 10)
        self.pub_beh = self.create_publisher(String, "/behavior", 10)
        self.cli_power = self.create_client(SetBool, "/power")
        self.cli_reset = self.create_client(Trigger, "/reset")
        self.cli_snap = self.create_client(Snapshot, "/snapshot")

        # bridge wired to those actuators
        self.bridge = SimBridge(dict(
            publish_event=self._publish_event,
            snapshot=self._call_snapshot,
            set_gait=lambda n: self.pub_gait.publish(String(data=n)),
            set_mode=lambda m: self.pub_mode.publish(String(data=m)),
            behavior=lambda n: self.pub_beh.publish(String(data=n)),
            power=lambda on: self._call_sb(self.cli_power, on),
            reset=lambda: self._call_trigger(self.cli_reset),
        ))
        self.mapper = Mapper(self.bridge)
        self.bridge.mapper = self.mapper
        self.mission = Mission(self.bridge)
        self.bridge.mission = self.mission

        # published outputs
        # /map is owned by slam_toolbox (mapping) / map_server (navigation); the
        # autonomy's own occupancy grid (RViz debug) goes on a separate topic.
        self.pub_map = self.create_publisher(OccupancyGrid, "/autonomy_grid", LATCHED)
        self.pub_path = self.create_publisher(Path, "/path", REL)
        self.pub_amap = self.create_publisher(String, "/autonomy_map", REL)   # GUI (web_state JSON)
        self.pub_status = self.create_publisher(String, "/mission_status", REL)
        self.pub_events = self.create_publisher(String, "/events", REL)

        # subscriptions (read side)
        self.create_subscription(Odometry, "/odom", self.on_odom, BEST)
        self.create_subscription(LaserScan, "/scan", self.on_scan, BEST)
        self.create_subscription(PoseArray, "/movers", self.on_movers, BEST)
        self.create_subscription(PoseStamped, "/leader", self.on_leader, BEST)
        self.create_subscription(BatteryState, "/battery", self.on_batt, REL)
        self.create_subscription(String, "/robot_state", self.on_state, REL)
        self.create_subscription(Int32MultiArray, "/detected_markers", self.on_detected, REL)
        self.create_subscription(Clock, "/clock", self.on_clock, 10)

        # services
        self.create_service(AddWaypoint, "/add_waypoint", self.on_add_wp)
        self.create_service(Trigger, "/clear_waypoints", self.on_clear_wp)
        self.create_service(AddZone, "/add_zone", self.on_add_zone)
        self.create_service(Trigger, "/clear_zones", self.on_clear_zone)
        self.create_service(SetBool, "/follow", self.on_follow)
        self.create_service(Trigger, "/return_home", self.on_return_home)
        self.create_service(Trigger, "/mission_pause", lambda r, s: self._mcmd("pause", s))
        self.create_service(Trigger, "/mission_resume", lambda r, s: self._mcmd("resume", s))
        self.create_service(Trigger, "/mission_abort", lambda r, s: self._mcmd("abort", s))
        self.create_service(Trigger, "/get_report", self.on_get_report)

        # action
        self.ctrl_grp = MutuallyExclusiveCallbackGroup()
        self._action = ActionServer(
            self, RunMission, "/run_mission",
            execute_callback=self.exec_mission,
            goal_callback=lambda g: GoalResponse.ACCEPT,
            cancel_callback=lambda c: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())

        # control + map timers
        self.create_timer(1.0 / 30, self.control_tick, callback_group=self.ctrl_grp)
        self.create_timer(1.0 / 4, self.map_tick, callback_group=ReentrantCallbackGroup())
        self._have_scan = False
        self.get_logger().info("autonomy_node up: mapper + planner + mission (reused via SimBridge)")

    # ---------- act helpers ----------
    def _publish_event(self, ev):
        self.pub_events.publish(String(data=json.dumps(ev)))

    def _call_sb(self, cli, val):
        if cli.service_is_ready():
            cli.call_async(SetBool.Request(data=bool(val)))

    def _call_trigger(self, cli):
        if cli.service_is_ready():
            cli.call_async(Trigger.Request())

    def _call_snapshot(self, prefix):
        if not self.cli_snap.wait_for_service(timeout_sec=1.0):
            return dict(ok=False)
        fut = self.cli_snap.call_async(Snapshot.Request(prefix=prefix))
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 2.0:
            time.sleep(0.01)
        if not fut.done():
            return dict(ok=False)
        r = fut.result()
        name = os.path.basename(r.path) if r.path else None
        return dict(ok=r.ok, name=name, path=r.path, ids=([r.marker] if r.marker >= 0 else []))

    # ---------- read callbacks ----------
    def on_clock(self, msg):
        self.bridge.d.time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def on_odom(self, msg):
        p = msg.pose.pose
        self.bridge.set_pose_from_odom(p.position.x, p.position.y, quat_yaw(p.orientation))

    def on_scan(self, msg):
        n = len(msg.ranges)
        # /scan is body-frame (lidar_link rotates with base); add the robot heading
        # to recover WORLD angles so the reused Mapper still builds a world map.
        angles = msg.angle_min + np.arange(n) * msg.angle_increment + self.bridge.yaw
        ranges = np.array(msg.ranges, float)
        self.bridge.set_scan(angles, ranges)
        # feed the reused Mapper (world-referenced scan: origin at robot xy)
        scan = dict(angles=angles, ranges=ranges,
                    origin=np.array([self.bridge.x, self.bridge.y]))
        self.mapper.update(scan, (self.bridge.x, self.bridge.y), self.bridge.yaw)
        self._have_scan = True

    def on_movers(self, msg):
        if len(msg.poses) >= 2:
            m1 = [msg.poses[0].position.x, msg.poses[0].position.y]
            m2 = [msg.poses[1].position.x, msg.poses[1].position.y]
            self.bridge.set_movers(m1, m2)
            self.mapper.set_dynamic([m1, m2])

    def on_leader(self, msg):
        self.bridge.set_leader(msg.pose.position.x, msg.pose.position.y)

    def on_batt(self, msg):
        self.bridge.batt.pct = msg.percentage * 100.0

    def on_state(self, msg):
        try:
            s = json.loads(msg.data)
            self.bridge.height = s.get("height", self.bridge.height)
            self.bridge.tilt = s.get("tilt", self.bridge.tilt)
            self.bridge.fallen = bool(s.get("fallen", False))
        except Exception:
            pass

    def on_detected(self, msg):
        self.bridge.perception.last_ids = list(msg.data)

    # ---------- control loop (30 Hz) ----------
    def control_tick(self):
        b = self.bridge
        if b.mode in ("auto", "follow"):
            try:
                self.mission.autopilot(b)
            except Exception as e:
                b.auto_status = f"autopilot error: {e}"
            t = Twist()
            t.linear.x, t.linear.y, t.angular.z = float(b.auto_cmd[0]), float(b.auto_cmd[1]), float(b.auto_cmd[2])
            self.pub_cmd.publish(t)
        st = self.mission.status()
        self.pub_status.publish(String(data=json.dumps(dict(auto_status=b.auto_status, **st))))

    # ---------- map/path publishing (4 Hz) ----------
    def map_tick(self):
        if not self._have_scan:
            return
        # GUI JSON (reuses mapper.web_state -> exactly the frontend's /api/map shape)
        try:
            self.pub_amap.publish(String(data=json.dumps(self.mapper.web_state(self.bridge))))
        except Exception:
            pass
        # standard OccupancyGrid (RViz)
        og = OccupancyGrid()
        og.header.frame_id = "odom"
        og.info.resolution = self.mapper.res
        og.info.width = self.mapper.nx
        og.info.height = self.mapper.ny
        og.info.origin.position.x = self.mapper.xmin
        og.info.origin.position.y = self.mapper.ymin
        og.info.origin.orientation.w = 1.0
        occ = self.mapper.occupied()
        free = self.mapper.L < -0.3
        grid = np.full((self.mapper.ny, self.mapper.nx), -1, np.int8)
        grid[free] = 0
        grid[occ] = 100
        og.data = grid.flatten().tolist()
        self.pub_map.publish(og)
        # standard Path (RViz)
        if self.mission.path:
            pa = Path(); pa.header.frame_id = "odom"
            for (x, y) in self.mission.path:
                ps = PoseStamped(); ps.header.frame_id = "odom"
                ps.pose.position.x, ps.pose.position.y = float(x), float(y)
                ps.pose.orientation.w = 1.0
                pa.poses.append(ps)
            self.pub_path.publish(pa)

    # ---------- services ----------
    def on_add_wp(self, req, resp):
        self.mission.edit_waypoints(dict(op="add", x=req.x, y=req.y, inspect=req.inspect))
        resp.ok = True; return resp

    def on_clear_wp(self, req, resp):
        self.mission.edit_waypoints(dict(op="clear")); resp.success = True; resp.message = "cleared"; return resp

    def on_add_zone(self, req, resp):
        self.mapper.edit_zones(dict(op="add", x0=req.x0, x1=req.x1, y0=req.y0, y1=req.y1))
        resp.ok = True; return resp

    def on_clear_zone(self, req, resp):
        self.mapper.edit_zones(dict(op="clear")); resp.success = True; resp.message = "cleared"; return resp

    def on_follow(self, req, resp):
        if req.data:
            self.bridge.set_mode("follow")
        else:
            self.bridge.set_mode("idle"); self.pub_cmd.publish(Twist())
        resp.success = True; resp.message = "follow=%s" % req.data; return resp

    def on_return_home(self, req, resp):
        self.mission.command("return_home", {}); resp.success = True; resp.message = "rth"; return resp

    def _mcmd(self, cmd, resp):
        self.mission.command(cmd, {}); resp.success = True; resp.message = cmd; return resp

    def on_get_report(self, req, resp):
        p = self.mission.generate_report()
        resp.success = bool(p); resp.message = p or ""; return resp

    # ---------- action ----------
    def exec_mission(self, goal_handle):
        patrol = goal_handle.request.patrol
        self.mission.command("execute", dict(patrol=patrol))
        fb = RunMission.Feedback()
        started = False
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self.mission.command("abort", {})
                goal_handle.canceled()
                return RunMission.Result(success=False, outcome="ABORT", report_path="")
            st = self.mission.status()
            fb.state = st["mission_state"]
            try:
                fb.done, fb.total = [int(v) for v in st["mission_progress"].split("/")]
            except Exception:
                fb.done, fb.total = 0, 0
            fb.dist_remaining = float(st["dist_remaining"])
            goal_handle.publish_feedback(fb)
            state = self.mission.state
            if state not in ("STANDUP", "IDLE"):
                started = True
            if state in ("MISSION_COMPLETE", "ABORT") or (started and state == "IDLE"):
                break
            time.sleep(0.3)
        goal_handle.succeed()
        rp = self.mission.generate_report() or ""
        return RunMission.Result(success=(self.mission.state == "MISSION_COMPLETE"),
                                 outcome=self.mission.state, report_path=rp)


def main():
    from rclpy.executors import MultiThreadedExecutor
    rclpy.init()
    node = AutonomyNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
