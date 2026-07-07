"""Flask operator dashboard - the browser GUI.

Chosen over a Qt desktop app because MuJoCo owns its own EGL/GL context for the
camera render (in the sim thread); a browser UI fully decouples that render/control
loop from the interface with zero GL-context sharing, and never blocks the loop.
The server only reads the SimInterface's latest snapshot / JPEG bytes and forwards
operator commands - all heavy work stays in the sim thread.

Routes here cover the whole system; individual features are filled in across the
build (camera/lidar/map/waypoints/zones/mission/report). Endpoints degrade
gracefully when a subsystem isn't attached yet.
"""
import time
import json
from flask import Flask, Response, jsonify, request, render_template, send_from_directory

from ..config import CFG, abspath


def _mjpeg(get_jpeg, fps):
    period = 1.0 / max(1.0, fps)
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        jpg = get_jpeg()
        if jpg:
            yield boundary + jpg + b"\r\n"
        time.sleep(period)


def create_app(si):
    app = Flask(__name__, template_folder="templates", static_folder="static")

    @app.route("/")
    def index():
        return render_template("index.html", cfg=CFG)

    # ---- telemetry ----
    @app.route("/api/state")
    def state():
        snap = si.snapshot()
        m = getattr(si, "mission", None)
        if m is not None:
            snap.update(m.status())
        return jsonify(snap)

    # ---- video streams ----
    @app.route("/api/camera")
    def camera():
        return Response(_mjpeg(si.camera_jpeg, CFG["camera"]["fps"]),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/overview")
    def overview():
        return Response(_mjpeg(si.overview_jpeg, CFG["camera"]["overview_fps"]),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    # ---- lidar scan (drawn client-side) ----
    @app.route("/api/lidar")
    def lidar():
        scan = si.scan()
        if scan is None:
            return jsonify(dict(points=[], range_max=si.lidar.range_max))
        return jsonify(dict(points=scan["points_body"].tolist(),
                            range_max=si.lidar.range_max,
                            min_range=scan["min_range"]))

    # ---- occupancy map + planner overlay (CP6/CP7) ----
    @app.route("/api/map")
    def mapdata():
        mapper = getattr(si, "mapper", None)
        if mapper is None:
            return jsonify(dict(ready=False))
        return jsonify(mapper.web_state(si))

    # ---- command dispatch ----
    @app.route("/api/cmd", methods=["POST"])
    def cmd():
        c = request.get_json(force=True, silent=True) or {}
        if "power" in c:    si.set_power(bool(c["power"]))
        if "estop" in c:    si.set_estop(bool(c["estop"]))
        if "mode" in c:     si.set_mode(str(c["mode"]))
        if "teleop" in c:   si.set_teleop(*[float(x) for x in c["teleop"]])
        if "gait" in c:     si.set_gait(str(c["gait"]))
        if "speed" in c:    si.set_speed_frac(float(c["speed"]))
        if "careful" in c:  si.set_careful(bool(c["careful"]))
        if "pose" in c:     si.set_pose(**{k: float(v) for k, v in c["pose"].items()})
        if "behavior" in c: si.behavior(str(c["behavior"]))
        mission = getattr(si, "mission", None)
        if mission is not None and "mission" in c:
            mission.command(c["mission"], c)
        return jsonify(ok=True)

    # ---- waypoints / no-go zones (CP6) ----
    @app.route("/api/waypoints", methods=["POST"])
    def waypoints():
        mission = getattr(si, "mission", None)
        if mission is None:
            return jsonify(ok=False)
        return jsonify(mission.edit_waypoints(request.get_json(force=True, silent=True) or {}))

    @app.route("/api/zones", methods=["POST"])
    def zones():
        mapper = getattr(si, "mapper", None)
        if mapper is None:
            return jsonify(ok=False)
        return jsonify(mapper.edit_zones(request.get_json(force=True, silent=True) or {}))

    # ---- perception actions (CP5) ----
    @app.route("/api/snapshot", methods=["POST"])
    def snapshot():
        rec = getattr(si, "perception", None)
        if rec is None:
            return jsonify(ok=False)
        return jsonify(rec.save_snapshot())

    @app.route("/api/record", methods=["POST"])
    def record():
        rec = getattr(si, "perception", None)
        if rec is None:
            return jsonify(ok=False)
        on = bool((request.get_json(force=True, silent=True) or {}).get("on", False))
        return jsonify(rec.set_recording(on))

    # ---- event log + report ----
    @app.route("/api/events")
    def events():
        return jsonify(si.events.recent(60))

    @app.route("/api/report", methods=["POST"])
    def report():
        mission = getattr(si, "mission", None)
        if mission is None:
            return jsonify(ok=False, error="no mission subsystem")
        path = mission.generate_report()
        return jsonify(ok=bool(path), path=path)

    @app.route("/reports/<path:fn>")
    def serve_report(fn):
        return send_from_directory(abspath(CFG["report"]["dir"]), fn)

    return app
