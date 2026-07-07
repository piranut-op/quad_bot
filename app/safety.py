"""Safety + event logging.

EventLog is the single sink for every notable event (mode change, waypoint
reached, replan, zone violation, fall, e-stop, low battery, ...). It keeps an
in-memory ring for the GUI status log AND appends a timestamped row to a CSV file
for the mission report. Thread-safe: the control loop and the GUI both call it.
"""
import os
import csv
import time
import threading


def is_fallen(tilt_deg, height, cfg):
    s = cfg["safety"]
    return tilt_deg > float(s["fall_tilt_deg"]) or height < float(s["fall_height"])


class EventLog:
    def __init__(self, csv_path, t0=0.0):
        self.csv_path = csv_path
        self.t0 = t0
        self._lock = threading.Lock()
        self.events = []                       # list of dicts (in-memory, for GUI + report)
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["wall_time", "sim_time", "type", "message", "x", "y"])

    def log(self, etype, message, sim_time=0.0, x=0.0, y=0.0):
        ev = dict(wall=time.strftime("%H:%M:%S"), t=round(float(sim_time), 2),
                  type=etype, message=message, x=round(float(x), 2), y=round(float(y), 2))
        with self._lock:
            self.events.append(ev)
            try:
                with open(self.csv_path, "a", newline="") as f:
                    csv.writer(f).writerow([ev["wall"], ev["t"], etype, message,
                                            ev["x"], ev["y"]])
            except OSError:
                pass
        return ev

    def recent(self, n=40):
        with self._lock:
            return list(self.events[-n:])

    def all(self):
        with self._lock:
            return list(self.events)


class Watchdog:
    """Trips if the control loop hasn't beat within `timeout` seconds."""
    def __init__(self, timeout_s):
        self.timeout = float(timeout_s)
        self.last = time.time()
        self.tripped = False

    def beat(self):
        self.last = time.time()

    def check(self):
        stalled = (time.time() - self.last) > self.timeout
        if stalled and not self.tripped:
            self.tripped = True
            return True          # newly tripped
        if not stalled:
            self.tripped = False
        return False
