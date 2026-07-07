#!/usr/bin/env python3
"""Quad-Bot operator system - single entry point.

    python app.py

Launches the MuJoCo world + Go2 controller in a background sim thread and serves
the operator dashboard at http://127.0.0.1:8080 (configurable in app/config.yaml).
All robot control, sensing, autonomy, and safety run in the sim thread; the Flask
server only relays commands + latest frames, so the GUI never blocks the loop.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.config import CFG                                 # noqa: E402
os.environ.setdefault("MUJOCO_GL", CFG["sim"]["mujoco_gl"])   # before any GL render

from app.sim_interface import SimInterface                 # noqa: E402
from app.gui.server import create_app                      # noqa: E402


def build():
    si = SimInterface()
    # --- attach subsystems (each is optional so the app still runs during build) ---
    try:
        from app.perception import Perception
        si.perception = Perception(si)
    except Exception as e:
        print("perception not attached:", e)
    try:
        from app.autonomy.mapping import Mapper
        si.mapper = Mapper(si)
    except Exception as e:
        print("mapper not attached:", e)
    try:
        from app.autonomy.mission import Mission
        si.mission = Mission(si)
        si.autopilot = si.mission.autopilot
    except Exception as e:
        print("mission not attached:", e)
    return si


def main():
    si = build()
    si.start()
    app = create_app(si)
    host, port = CFG["gui"]["host"], int(CFG["gui"]["port"])
    print(f"\n  Quad-Bot operator console  ->  http://{host}:{port}\n")
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
