"""quadruped_gui_bridge / gui_node — the web GUI backend as an rclpy node.

Serves the UNCHANGED frontend (app/gui/templates + static) but every Flask route
is backed by ROS 2 instead of the in-process SimInterface: state comes from
subscribed topics, commands go out as /cmd_vel + services + the /run_mission
action, and the camera is re-served as MJPEG from /camera/image_raw. Chosen over
rosbridge so the frontend stays byte-identical and rosbridge needn't be installed.
"""
import os
import sys
import json
import math
import time
import glob
import subprocess
import threading

ROOT = os.environ.get("QUADBOT_ROOT", "/home/piranut/quad_bot")
sys.path.insert(0, ROOT)

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
from flask import Flask, Response, jsonify, request, render_template, send_from_directory

from sensor_msgs.msg import CompressedImage, LaserScan
from geometry_msgs.msg import Twist
from std_msgs.msg import String, Float32MultiArray, Bool
from std_srvs.srv import SetBool, Trigger
from quadruped_interfaces.srv import AddWaypoint, AddZone, Snapshot
from quadruped_interfaces.action import RunMission

from app.config import CFG

BEST = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT, history=QoSHistoryPolicy.KEEP_LAST, depth=5)
REL = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, history=QoSHistoryPolicy.KEEP_LAST, depth=5)
LATCHED = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                     history=QoSHistoryPolicy.KEEP_LAST, depth=1)


class GuiBridge(Node):
    def __init__(self):
        super().__init__("gui_node")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.state = {}                 # latest /robot_state
        self.mstatus = {}               # latest /mission_status
        self.amap = {"ready": False}    # latest /autonomy_map (frontend map format)
        self.scan = None                # latest /scan
        self.cam_jpeg = _blank_jpeg()
        self.events = []
        self.gui_mode = "idle"
        self.gait = CFG["controller"]["default_gait"]
        self.speed = 0.7
        self.careful = False
        self.teleop_cmd = [0.0, 0.0, 0.0]     # m/s, refreshed by the repeat timer
        # mapping/navigation mode (set at launch); maps live in <root>/maps
        self.launch_mode = os.environ.get("QUADBOT_MODE", "mapping")
        self.loaded_map = os.environ.get("QUADBOT_MAP", "") or None
        self.MAPS = os.path.join(ROOT, "maps")
        os.makedirs(self.MAPS, exist_ok=True)

        # subs
        self.create_subscription(String, "/robot_state", self._on_state, REL)
        self.create_subscription(String, "/mission_status", lambda m: self._json(m, "mstatus"), REL)
        self.create_subscription(String, "/autonomy_map", lambda m: self._json(m, "amap"), REL)
        self.create_subscription(CompressedImage, "/camera/image_raw/compressed", self._on_img, BEST)
        self.create_subscription(LaserScan, "/scan", self._on_scan, BEST)
        self.create_subscription(String, "/events", self._on_event, REL)

        # pubs
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_gait = self.create_publisher(String, "/set_gait", 10)
        self.pub_mode = self.create_publisher(String, "/set_mode", 10)
        self.pub_beh = self.create_publisher(String, "/behavior", 10)
        self.pub_explore = self.create_publisher(Bool, "/explore", 10)
        self.pub_pose = self.create_publisher(Float32MultiArray, "/set_pose", 10)

        # service / action clients
        self.cli = {n: self.create_client(SetBool, "/" + n) for n in ("power", "estop", "careful", "record", "follow")}
        self.cli_t = {n: self.create_client(Trigger, "/" + n) for n in
                      ("reset", "clear_waypoints", "clear_zones", "return_home",
                       "mission_pause", "mission_resume", "mission_abort", "get_report")}
        self.cli_wp = self.create_client(AddWaypoint, "/add_waypoint")
        self.cli_zone = self.create_client(AddZone, "/add_zone")
        self.cli_snap = self.create_client(Snapshot, "/snapshot")
        self.ac_mission = ActionClient(self, RunMission, "/run_mission")

        self.create_timer(1.0 / 12, self._teleop_repeat)   # keep /cmd_vel fresh vs staleness
        self.get_logger().info("gui_node up: bridging Flask <-> ROS")

    # ---- sub callbacks ----
    def _on_state(self, m):
        try: self.state = json.loads(m.data)
        except Exception: pass
    def _json(self, m, attr):
        try: setattr(self, attr, json.loads(m.data))
        except Exception: pass
    def _on_img(self, msg):
        # camera arrives as compressed JPEG from the sim -> relay the bytes directly
        # (no deserialize of a 500 KB raw frame, no re-encode).
        self.cam_jpeg = bytes(msg.data)
    def _on_scan(self, msg): self.scan = msg
    def _on_event(self, m):
        try:
            self.events.append(json.loads(m.data)); self.events = self.events[-200:]
        except Exception: pass

    # ---- teleop repeat (held key stays fresh) ----
    def _teleop_repeat(self):
        if self.gui_mode == "teleop":
            t = Twist(); t.linear.x, t.linear.y, t.angular.z = self.teleop_cmd
            self.pub_cmd.publish(t)

    # ---- command dispatch (called from Flask thread) ----
    def _sb(self, name, val):
        c = self.cli.get(name)
        if c and c.service_is_ready(): c.call_async(SetBool.Request(data=bool(val)))
    def _trig(self, name):
        c = self.cli_t.get(name)
        if c and c.service_is_ready(): c.call_async(Trigger.Request())

    def dispatch(self, c):
        if "power" in c: self._sb("power", c["power"])
        if "estop" in c: self._sb("estop", c["estop"])
        if "careful" in c:
            self.careful = bool(c["careful"]); self._sb("careful", c["careful"])
        if "speed" in c: self.speed = float(c["speed"])
        if "gait" in c:
            self.gait = str(c["gait"]); self.pub_gait.publish(String(data=self.gait))
        if "mode" in c:
            prev = self.gui_mode
            self.gui_mode = str(c["mode"])
            if self.gui_mode == "follow":
                self._sb("follow", True)               # autonomy runs the follow autopilot
            else:
                if prev == "follow":
                    self._sb("follow", False)
                self.pub_mode.publish(String(data=self.gui_mode))
                if self.gui_mode != "teleop":
                    self.pub_cmd.publish(Twist())
        if "teleop" in c:
            self.gui_mode = "teleop"; self.pub_mode.publish(String(data="teleop"))
            self._set_teleop(c["teleop"])
        if "pose" in c:
            p = c["pose"]
            m = Float32MultiArray(); m.data = [float(p.get("height", CFG["controller"]["stand_height"])),
                                               float(p.get("roll", 0)), float(p.get("pitch", 0)), float(p.get("yaw", 0))]
            self.pub_pose.publish(m)
        if "behavior" in c:
            b = str(c["behavior"])
            if b == "stop":
                self.gui_mode = "idle"; self.teleop_cmd = [0, 0, 0]; self.pub_cmd.publish(Twist())
            else:
                self.pub_beh.publish(String(data=b))
                if b in ("stand", "sit"): self.gui_mode = "idle"
        if "mission" in c: self._mission(c)
        if "explore" in c:
            self.pub_explore.publish(Bool(data=bool(c["explore"])))

    def _set_teleop(self, tv):
        lo, hi = CFG["controller"].get("gait_speed", {}).get(self.gait, [0.06, CFG["controller"]["v_max"]])
        v = lo + self.speed * (hi - lo)
        scale = CFG["controller"]["careful_speed_scale"] if self.careful else 1.0
        self.teleop_cmd = [float(tv[0]) * v * scale, float(tv[1]) * v * scale,
                           float(tv[2]) * CFG["controller"]["yaw_rate_max"]]

    def _mission(self, c):
        m = c["mission"]
        if m == "execute":
            self.gui_mode = "auto"
            if self.ac_mission.wait_for_server(timeout_sec=2.0):
                self.ac_mission.send_goal_async(RunMission.Goal(patrol=bool(c.get("patrol", False))))
        elif m == "pause": self._trig("mission_pause")
        elif m == "resume": self._trig("mission_resume")
        elif m == "abort": self.gui_mode = "idle"; self._trig("mission_abort")
        elif m == "return_home": self.gui_mode = "auto"; self._trig("return_home")
        elif m == "patrol": pass

    def add_waypoint(self, x, y, inspect):
        if self.cli_wp.wait_for_service(timeout_sec=1.0):
            self.cli_wp.call_async(AddWaypoint.Request(x=float(x), y=float(y), inspect=bool(inspect)))
    def add_zone(self, z):
        if self.cli_zone.wait_for_service(timeout_sec=1.0):
            self.cli_zone.call_async(AddZone.Request(x0=float(z["x0"]), x1=float(z["x1"]),
                                                     y0=float(z["y0"]), y1=float(z["y1"])))
    def do_snapshot(self):
        if not self.cli_snap.wait_for_service(timeout_sec=1.0): return {"ok": False}
        f = self.cli_snap.call_async(Snapshot.Request(prefix="snap")); t0 = time.time()
        while not f.done() and time.time() - t0 < 2: time.sleep(0.01)
        if not f.done(): return {"ok": False}
        r = f.result()
        return {"ok": r.ok, "name": os.path.basename(r.path) if r.path else None,
                "ids": [r.marker] if r.marker >= 0 else []}
    def get_report(self):
        if not self.cli_t["get_report"].wait_for_service(timeout_sec=1.0): return {"ok": False}
        f = self.cli_t["get_report"].call_async(Trigger.Request()); t0 = time.time()
        while not f.done() and time.time() - t0 < 5: time.sleep(0.02)
        if not f.done(): return {"ok": False}
        r = f.result()
        return {"ok": r.success, "path": r.message}

    def merged_state(self):
        s = dict(self.state)
        s.update(self.mstatus)
        s["gait"] = self.gait
        s["launch_mode"] = self.launch_mode
        s["loaded_map"] = self.loaded_map
        return s

    # ---- map manager ----
    def list_maps(self):
        return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(self.MAPS, "*.yaml")))

    def _log(self, typ, msg):
        ev = {"wall": time.strftime("%H:%M:%S"), "t": round(self.state.get("t", 0), 2),
              "type": typ, "message": msg, "x": 0, "y": 0}
        self.events.append(ev)
        try:
            with open(os.path.join(ROOT, "reports", "events.csv"), "a") as f:
                f.write(f'{ev["wall"]},{ev["t"]},{typ},{msg},0,0\n')
        except Exception:
            pass

    def save_map(self, name):
        name = "".join(c for c in str(name) if c.isalnum() or c in "-_") or "map"
        path = os.path.join(self.MAPS, name)
        try:
            subprocess.run(["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", path,
                            "--ros-args", "-p", "save_map_timeout:=8.0",
                            "-p", "map_subscribe_transient_local:=true"],
                           capture_output=True, text=True, timeout=25)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        ok = os.path.exists(path + ".yaml")
        self._log("map", f"map saved: {name}" if ok else f"map save FAILED: {name}")
        return {"ok": ok, "name": name, "maps": self.list_maps()}

    def delete_map(self, name):
        name = os.path.basename(str(name))
        for ext in (".yaml", ".pgm", ".png"):
            p = os.path.join(self.MAPS, name + ext)
            if os.path.exists(p):
                os.remove(p)
        self._log("map", f"map deleted: {name}")
        return {"ok": True, "maps": self.list_maps()}

    def load_map(self, name):
        try:
            from nav2_msgs.srv import LoadMap
        except Exception:
            return {"ok": False, "error": "nav2_msgs unavailable"}
        cli = self.create_client(LoadMap, "/map_server/load_map")
        if not cli.wait_for_service(timeout_sec=2.0):
            return {"ok": False, "error": "map_server not running (navigation mode only)"}
        req = LoadMap.Request(); req.map_url = os.path.join(self.MAPS, os.path.basename(str(name)) + ".yaml")
        f = cli.call_async(req); t0 = time.time()
        while not f.done() and time.time() - t0 < 4:
            time.sleep(0.02)
        self.loaded_map = name
        self._log("map", f"map loaded: {name}")
        return {"ok": f.done()}

    def lidar_points(self):
        if self.scan is None: return {"points": [], "range_max": CFG["lidar"]["range_max"]}
        msg = self.scan
        pts = []
        rmax = msg.range_max
        for i, r in enumerate(msg.ranges):
            if 0 < r < rmax - 1e-3:
                a = msg.angle_min + i * msg.angle_increment      # BODY angle (0 = forward)
                pts.append([r * math.cos(a), r * math.sin(a)])   # already body frame
        return {"points": pts, "range_max": rmax, "min_range": min(msg.ranges) if msg.ranges else rmax}


def _blank_jpeg():
    return cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()


def create_app(bridge):
    app = Flask(__name__,
                template_folder=os.path.join(ROOT, "app", "gui", "templates"),
                static_folder=os.path.join(ROOT, "app", "gui", "static"))

    # CORS: let a page served from elsewhere (e.g. a GitHub Pages console) talk to
    # this locally-running backend. Harmless for the same-origin local page.
    @app.after_request
    def _cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        # Chrome "Private Network Access": a public (https) page reaching localhost
        if request.headers.get("Access-Control-Request-Private-Network"):
            resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp

    @app.route("/")
    def index():
        return render_template("index.html", cfg=CFG)

    @app.route("/api/config")
    def api_config():
        # lets a static (no-Jinja) console fetch CFG instead of having it injected
        return jsonify(CFG)

    @app.route("/api/state")
    def state():
        return jsonify(bridge.merged_state())

    @app.route("/api/camera")
    def camera():
        def gen():
            b = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            while True:
                yield b + bridge.cam_jpeg + b"\r\n"
                time.sleep(1.0 / CFG["camera"]["fps"])
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/lidar")
    def lidar():
        return jsonify(bridge.lidar_points())

    @app.route("/api/map")
    def mapdata():
        return jsonify(bridge.amap)

    @app.route("/api/cmd", methods=["POST"])
    def cmd():
        bridge.dispatch(request.get_json(force=True, silent=True) or {})
        return jsonify(ok=True)

    @app.route("/api/waypoints", methods=["POST"])
    def waypoints():
        c = request.get_json(force=True, silent=True) or {}
        if c.get("op") == "add": bridge.add_waypoint(c["x"], c["y"], c.get("inspect", False))
        elif c.get("op") == "clear": bridge._trig("clear_waypoints")
        return jsonify(ok=True)

    @app.route("/api/zones", methods=["POST"])
    def zones():
        c = request.get_json(force=True, silent=True) or {}
        if c.get("op") == "add": bridge.add_zone(c)
        elif c.get("op") == "clear": bridge._trig("clear_zones")
        return jsonify(ok=True)

    @app.route("/api/snapshot", methods=["POST"])
    def snapshot():
        return jsonify(bridge.do_snapshot())

    @app.route("/api/record", methods=["POST"])
    def record():
        on = bool((request.get_json(force=True, silent=True) or {}).get("on", False))
        bridge._sb("record", on)
        return jsonify(ok=True, recording=on)

    @app.route("/api/events")
    def events():
        return jsonify(bridge.events[-60:])

    @app.route("/api/report", methods=["POST"])
    def report():
        return jsonify(bridge.get_report())

    @app.route("/reports/<path:fn>")
    def serve_report(fn):
        return send_from_directory(os.path.join(ROOT, "reports"), fn)

    # ---- map manager ----
    @app.route("/api/maps")
    def maps():
        return jsonify(maps=bridge.list_maps(), mode=bridge.launch_mode, loaded=bridge.loaded_map)

    @app.route("/api/map_save", methods=["POST"])
    def map_save():
        return jsonify(bridge.save_map((request.get_json(force=True, silent=True) or {}).get("name", "map")))

    @app.route("/api/map_delete", methods=["POST"])
    def map_delete():
        return jsonify(bridge.delete_map((request.get_json(force=True, silent=True) or {}).get("name", "")))

    @app.route("/api/map_load", methods=["POST"])
    def map_load():
        return jsonify(bridge.load_map((request.get_json(force=True, silent=True) or {}).get("name", "")))

    return app


def main():
    from rclpy.executors import MultiThreadedExecutor
    rclpy.init()
    node = GuiBridge()
    app = create_app(node)
    host, port = CFG["gui"]["host"], int(CFG["gui"]["port"])
    threading.Thread(target=lambda: app.run(host=host, port=port, threaded=True,
                                            debug=False, use_reloader=False), daemon=True).start()
    node.get_logger().info(f"\n\n  >>> Quad-Bot operator GUI:  http://{host}:{port}  <<<\n")
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
