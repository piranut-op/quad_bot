"""Perception - ArUco marker detection/overlay, snapshots, and video recording.

process() runs INSIDE the sim thread (called from SimInterface after the onboard
camera renders): it detects markers, draws the ID + box overlay onto the feed,
and writes frames to the active recording. The Flask thread only ever reads a
COPY of the last annotated frame (for snapshots) or flips the record flag, so no
MjData / GL state is shared across threads.
"""
import os
import time
import threading
import numpy as np
import cv2

from .config import CFG, abspath

ARUCO_DICT = cv2.aruco.DICT_4X4_50


class Perception:
    def __init__(self, si):
        self.si = si
        self._dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        self._detector = cv2.aruco.ArucoDetector(self._dict, cv2.aruco.DetectorParameters())
        self.snap_dir = abspath(CFG["report"]["snapshot_dir"])
        self.video_dir = abspath(os.path.join(os.path.dirname(CFG["report"]["snapshot_dir"]), "videos"))
        os.makedirs(self.snap_dir, exist_ok=True)
        os.makedirs(self.video_dir, exist_ok=True)

        self.last_ids = []                 # marker IDs visible this frame
        self.last_marker_px = {}           # id -> (cx, cy) pixel centre (for "face nearest marker")
        self._last_annotated = None
        self._out_lock = threading.Lock()
        self._snap_i = 0
        # ArUco detection is ~2.5 ms/frame and was the sim's biggest per-tick cost.
        # Markers are static, so detect at ~5 Hz and re-use the last result for the
        # overlay every frame — nearly doubles the sim's real-time factor.
        self._detect_every = int(CFG.get("camera", {}).get("aruco_detect_every", 4))
        self._pi = 0
        self._last_det = (None, None)       # cached (corners, ids)

        self._want_record = False
        self._writer = None
        self._video_path = None

    # ---- runs in the sim thread ----
    def process(self, frame, si):
        # throttle the expensive detectMarkers; re-use the last detection on
        # skipped frames so the green box + IDs still overlay every frame.
        self._pi += 1
        if self._pi % self._detect_every == 0:          # throttle purely by frame count
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            corners, ids, _ = self._detector.detectMarkers(gray)
            self._last_det = (corners, ids)
        else:
            corners, ids = self._last_det
        found, centres = [], {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                pts = c.reshape(-1, 2).astype(int)
                cv2.polylines(frame, [pts], True, (0, 255, 0), 2)          # green box (RGB)
                cx, cy = pts.mean(0).astype(int)
                cv2.putText(frame, f"ID {int(i)}", (pts[:, 0].min(), pts[:, 1].min() - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
                found.append(int(i)); centres[int(i)] = (int(cx), int(cy))
        self.last_ids = found
        self.last_marker_px = centres

        # HUD line
        cv2.putText(frame, time.strftime("CAM  %H:%M:%S"), (8, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        if self._want_record:
            cv2.circle(frame, (frame.shape[1] - 16, 16), 6, (255, 40, 40), -1)

        with self._out_lock:
            self._last_annotated = frame.copy()
        self._handle_recording(frame)
        return frame

    def _handle_recording(self, frame):
        if self._want_record and self._writer is None:
            h, w = frame.shape[:2]
            self._video_path = os.path.join(self.video_dir, time.strftime("rec_%Y%m%d_%H%M%S.mp4"))
            self._writer = cv2.VideoWriter(self._video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                           float(CFG["camera"]["fps"]), (w, h))
            self.si.events.log("record", f"recording -> {os.path.basename(self._video_path)}", self.si.d.time)
        if self._writer is not None:
            self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if not self._want_record:
                self._writer.release(); self._writer = None
                self.si.events.log("record", "recording stopped", self.si.d.time)

    # ---- called from the Flask thread (reads a copy only) ----
    def _grab(self):
        with self._out_lock:
            return None if self._last_annotated is None else self._last_annotated.copy()

    def save_snapshot(self, prefix="snap", meta=None):
        frame = self._grab()
        if frame is None:
            return dict(ok=False)
        self._snap_i += 1
        name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{self._snap_i}.png"
        path = os.path.join(self.snap_dir, name)
        cv2.imwrite(path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        x, y, yaw = self.si.robot_xyyaw()
        self.si.events.log("snapshot", f"snapshot {name}" + (f" (marker {meta})" if meta is not None else ""),
                           self.si.d.time, x, y)
        return dict(ok=True, path=path, name=name, ids=list(self.last_ids),
                    x=round(x, 2), y=round(y, 2))

    def set_recording(self, on):
        self._want_record = bool(on)
        return dict(ok=True, recording=self._want_record)
