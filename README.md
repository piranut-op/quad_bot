# Quad-Bot Operator System

A commercial-inspection-class operator console (Spot / ANYmal style) for the
Unitree **Go2** quadruped, in **MuJoCo** simulation. One command launches the
world, the robot, and a browser dashboard from which an operator can power the
robot on/off, e-stop, teleop-drive it, watch live camera + LiDAR, build maps,
click waypoint missions, draw no-go zones, run autonomous patrols/inspections
with static **and** dynamic obstacle avoidance, use follow mode, and receive an
auto-generated HTML mission report.

Built **on top of** the existing gait controller (`TeleopWalker` in `teleop.py`,
the project's M3 trot + gait library + turning). The locomotion code is **not
modified** — new capability is added only by subclassing (`AppWalker` overrides
the single sanctioned extension point, `stance_forces`, for adjustable body pose)
and by driving the controller through its `cmd = [vx, vy, yaw_rate]` interface.

---

## Quickstart — from a fresh clone to driving

Everything needed to run (**including the Go2 robot model**, ~30 MB, vendored in
`mujoco_menagerie/unitree_go2/`) is in the repo — no extra checkout. Each person
runs their own local copy: the GUI drives *their* sim on *their* `localhost`, so
there is nothing to host and no networking to set up.

**1. System prerequisites** (once): Ubuntu 22.04 + **ROS 2 Humble**
([install guide](https://docs.ros.org/en/humble/Installation.html)), then the
extra ROS packages this project uses + colcon:
```bash
sudo apt install python3-colcon-common-extensions \
  ros-humble-slam-toolbox ros-humble-nav2-map-server ros-humble-nav2-amcl \
  ros-humble-nav2-costmap-2d ros-humble-nav2-lifecycle-manager
```
(RViz2 + tf2 come with a `ros-humble-desktop` install.)

**2. Clone + Python deps**
```bash
git clone <your-repo-url> quad_bot && cd quad_bot
pip install -r requirements.txt          # mujoco, flask, opencv, scipy, osqp, PyYAML
```

**3. Build the ROS 2 workspace**
```bash
cd ros2_ws
colcon build --merge-install             # --merge-install is required (see ARCHITECTURE.md)
cd ..
```

**4. Run — one command**
```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
export QUADBOT_ROOT=$(pwd)                # the dir holding app/ and ros2_ws/
ros2 launch quadruped_bringup system.launch.py
```
The MuJoCo window opens **and** the operator console **auto-opens in your browser**
at `http://127.0.0.1:8080`. **Ctrl+C** stops everything.

> No GPU required — offscreen rendering uses EGL and runs on CPU. For a headless
> box add `viewer:=false browser:=false`. Full options + the mapping/navigation
> modes are in the sections below.

---

## Web console via GitHub Pages (optional)

`docs/` is a static site you can host on **GitHub Pages** — a public front door
that stays up even when nothing is running:

- **Landing page** (`docs/index.html`) → `https://<you>.github.io/quad_bot/` —
  overview + Quickstart + links. Always works.
- **Live console** (`docs/console.html`) → same page you get locally, but hosted.
  It shows an **OFFLINE** screen until you run the launch on your machine, then
  connects to your local `http://127.0.0.1:8080` and drives the robot. (The backend
  serves CORS + `/api/config` so a hosted page can talk to your local launch;
  verified end-to-end.) Point it at another machine via the address bar up top.

**Enable it once** (repo → **Settings → Pages** → *Deploy from a branch* →
`main` / `/docs`), or:
```bash
gh api -X POST repos/<you>/quad_bot/pages -f 'source[branch]=main' -f 'source[path]=/docs'
```

> **Caveat:** browsers only allow an HTTPS page → `http://127.0.0.1` on the **same
> machine** (localhost security exception). For a robot on a *different* machine
> you'd need an HTTPS tunnel (ngrok / Cloudflare Tunnel) and point the console at
> that URL. For same-machine use the auto-opened local page is simplest; the Pages
> console is the shareable public version.

Edited the GUI? Re-sync the hosted copy with `bash docs/sync.sh`.

---

## Run — hybrid ROS 2 architecture (primary)

The system now runs as a **hybrid ROS 2 (Humble) architecture**: the MuJoCo
physics + gait controller stay native inside one sim-bridge node; sensors
(camera/LiDAR/odom+TF/IMU), the occupancy map, the planned path, `/cmd_vel`, and
the mission (as an action) are standard ROS 2 topics/actions; the web GUI is an
`rclpy` node. See `docs/ARCHITECTURE.md` for the decision table + node/topic graph.

### Prerequisites
- ROS 2 **Humble** sourced (`source /opt/ros/humble/setup.bash`)
- Python deps: `pip install -r requirements.txt`
- A display for the MuJoCo viewer window (`echo $DISPLAY`); EGL for offscreen camera.

### Build (once)
```bash
cd ros2_ws
colcon build --merge-install          # --merge-install is required (see ARCHITECTURE.md)
```

### Launch (the ONE command)
```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
export QUADBOT_ROOT=$(pwd)             # project root (the dir holding app/ and ros2_ws/)

ros2 launch quadruped_bringup system.launch.py
```

This opens the **MuJoCo viewer window** with the quadruped, serves the operator
GUI, and **auto-opens the GUI in your default browser** once the server is ready
(so you never have to fish the URL out of the scrolling launch log). The launch
also prints it:

```
   >>> Operator GUI:  http://127.0.0.1:8080  <<<
```

The URL is always `http://127.0.0.1:8080` — bookmark it once. **Ctrl+C** stops
every node cleanly. Pass `browser:=false` to skip the auto-open (e.g. headless).

> **Why not a github.io link?** The console is a live Flask + ROS 2 backend
> (camera, telemetry, commands) running on *your* machine. GitHub Pages only
> serves static files and can't reach your local ROS system, so it can't host a
> working console — the local `http://127.0.0.1:8080` (auto-opened) is the link.

Options / modes:
- **`mode:=drive`** (default) — core system, current behavior, full speed. All
  operator features (teleop, missions, follow, inspect, no-go zones, reports).
- **`mode:=mapping`** — adds **slam_toolbox** (online_async): drive (joystick /
  keyboard) or run **Explore & Map** to build a map, then **save it by name**.
- **`mode:=navigation map:=<name>`** — loads `maps/<name>` (nav2 map_server) and
  localizes on it; every mission/patrol/inspect/follow works on the loaded map,
  avoiding map-known static obstacles from the first plan + live moving obstacles.
- `rviz:=true` — also open RViz2 (map, scan, path, TF, camera).
- `viewer:=false` — headless (no MuJoCo window).
- `browser:=false` — don't auto-open the GUI in a browser.

### Virtual joysticks (web GUI)
Two on-screen sticks in the DRIVE panel feed the **same** teleop channel as the
keyboard, sampled at 20 Hz while held:
- **LEFT stick — translate:** up/down = forward/back, left/right = strafe.
- **RIGHT stick — yaw (horizontal only):** left/right = turn left/right.
Drag with mouse or touch (both sticks work at once on multi-touch); release
springs the knob back and zeroes that axis instantly. A 12 % deadzone
(`gui.joystick.deadzone` in `app/config.yaml`) ignores tiny offsets. Response
scales with the **Speed** slider + **Careful** mode. Sticks grey out and go inert
when powered off, e-stopped, or in an autonomous state; e-stop zeroes mid-drag.

### Map-once, navigate-forever workflow
```bash
# 1) MAP — build + save a map (drive with the joysticks or click Explore & Map)
ros2 launch quadruped_bringup system.launch.py mode:=mapping
#    ... in the GUI Map Manager: type a name -> Save  (writes maps/<name>.pgm+.yaml)

# 2) NAVIGATE — reload that map and run missions on it (survives a full restart)
ros2 launch quadruped_bringup system.launch.py mode:=navigation map:=<name>
#    ... click 3+ waypoints (mark one Inspect) -> Execute; the robot localizes,
#        avoids the map-known static obstacle from the first plan, and dodges
#        live moving obstacles.
```
The **Map Manager** panel (below the map) shows the current mode, coverage %,
**Explore & Map** start/stop, a map name field + **Save**, and a **Load / Delete**
dropdown of `maps/`. Every save/load/mode/localization change is logged to the
status log + CSV.

> **Localization note (Path A honesty):** AMCL was integrated (nav2_amcl +
> map_server) and localizes on a loaded map, but on this feature-sparse arena it
> would not hold a stable pose through a full autonomous mission across two drift
> tunings, so `sim.localization_source` **defaults to `ground_truth`** (the spec's
> documented fallback). Set it to `amcl` to use AMCL. SLAM/AMCL require this ROS 2
> stack. See `docs/ARCHITECTURE.md` → "Localization: AMCL attempts & fallback".

### Inspect the ROS graph
```bash
ros2 topic list          # /clock /camera/image_raw /scan /odom /map /path /cmd_vel /tf ...
ros2 topic hz /scan      # live sensor rates
ros2 action list         # /run_mission
```

Nodes: **quadruped_sim** (sim + gait, `/clock` source), **quadruped_autonomy**
(mapper + planner + mission action, reused native classes via a `SimBridge`
facade), **quadruped_gui_bridge** (Flask GUI backend as an rclpy node — the
frontend is byte-identical to the native app).

### Native single-process mode (still available)
The pre-migration path also still works for a quick, ROS-free run:
```bash
python app.py     # -> http://127.0.0.1:8080
```

---

## Operator GUI guide

The dashboard has three columns:

**Top bar** — `POWER` (ON = stand + enable, OFF = lie down + disable), `E-STOP`
(instant damp, also **spacebar**), mode buttons (Idle / Stand / Teleop /
Autonomous / Follow), and `Open Report`.

**Left** — **Camera** (live onboard feed with ArUco ID+box overlay; `Snapshot`
saves a PNG, `Record` saves an MP4, `ArUco` toggles the overlay badge). **LiDAR**
(top-down 2-D scan around the robot; the ring flashes on a proximity warning).

**Centre** — **Map**: occupancy grid built live from LiDAR, robot pose + heading,
trajectory, planned A\* path, numbered waypoints, no-go zones, moving obstacles.
Tools:
- **＋ Waypoint** — click the map to drop a numbered waypoint. **Shift-click** flags
  it as an **Inspect** waypoint.
- **▭ No-go zone** — click-drag a rectangle the planner treats as blocked.
- Mission bar: `Execute` / `Pause` / `Resume` / `Abort`, `Patrol loop` checkbox,
  `Clear WPs`, `Clear zones`.

**Right** — **Telemetry** (state, gait, pose, cmd-vs-actual velocity, tilt,
height, proximity, mission progress i/N + distance remaining, battery %).
**Drive** (gait selector, speed slider, on-screen D-pad, careful-mode toggle).
**Body Pose** (height / roll / pitch / yaw sliders). **Behaviors** (Stand Up,
Sit / Lie, Self-Right, Return Home). **Status Log** (timestamped events; also
written to `reports/events.csv`).

### Teleop keys
`W`/`S` forward/back · `A`/`D` strafe left/right · `Q`/`E` turn left/right ·
`SPACE` E-STOP. On-screen D-pad mirrors these.

### Running an inspection patrol
1. `Execute` power (or Stand Up). 2. Click 3+ waypoints on the map;
Shift-click near an ArUco marker to make it an **Inspect** waypoint. 3. Optionally
tick `Patrol loop`. 4. `Execute`. The robot stands, plans an A\* route, drives
waypoint-to-waypoint avoiding static + moving obstacles and no-go zones; at each
Inspect waypoint it rotates to face the nearest marker, snapshots it, and logs the
ID. 5. On completion, `Open Report`.

### Follow mode
Click **Follow**. The robot maintains a set standoff (config `follow.distance`)
from the moving leader object, with obstacle avoidance still active.

### Safety
- **E-STOP** (button/spacebar) overrides every mode and instantly damps the joints.
- **Fall** (tilt/height threshold) → auto **self-right** → mission resumes.
- **Battery < 20 %** → automatic **Return Home**.
- **Watchdog**: if the control loop stalls > 0.5 s, a safe-stop is forced and logged.

---

## Architecture

```
app.py                      entry point: build subsystems, start sim thread, serve GUI
app/config.yaml             ALL tunables (speeds, radii, rates, battery, thresholds)
app/config.py               config loader
app/sim_interface.py        SimInterface: threaded sim+control loop, command API, snapshot
app/controller.py           AppWalker(TeleopWalker): body pose/height + stand mode (wrapper only)
app/sensors.py              Camera (onboard+overview), Lidar (ray-cast), IMU, Battery
app/perception.py           ArUco detect/overlay, snapshot PNG, MP4 record
app/safety.py               EventLog (+CSV), Watchdog, fall detection
app/autonomy/mapping.py     Mapper: occupancy grid, no-go zones, dynamic-obstacle disks
app/autonomy/planner.py     Planner: A* over the inflated grid + line-of-sight smoothing
app/autonomy/mission.py     Mission: waypoint list + full autopilot state machine
app/reporting.py            self-contained HTML mission report -> /reports
app/gui/                    Flask server + dashboard (index.html, app.js, style.css)
mujoco_menagerie/unitree_go2/world.xml   extended world (obstacles/markers/movers/terrain)
```

The **control loop never blocks on the GUI**: the sim thread owns MjData + the GL
context and publishes thread-safe snapshots / JPEG frames; Flask only reads those
and forwards commands. MjData is mutated only inside the loop thread (GUI actions
that touch it are queued).

**Localization** uses the simulator's **ground-truth base pose** (documented in
`sensors.py`) — standing in for a perfect external system (mocap / RTK). All other
sensing (camera, LiDAR, IMU, contact) is simulated realistically.

**GUI choice — Flask, not Qt:** MuJoCo owns its EGL/GL context for the camera
render in the sim thread; a browser dashboard fully decouples that render/control
loop from the UI with zero GL-context sharing (the spec's sanctioned fallback), is
robust headlessly, and never blocks the loop.

---

## Configuration

Everything tunable lives in `app/config.yaml`: control rates, speeds, gait speed
bands, camera/LiDAR params, battery model, occupancy-grid resolution/extent,
planner inflation + replan period, avoidance radii, follow distance, safety
thresholds, and GUI host/port. Edit and restart `python app.py`.

---

## Known limitations (honest)

- **Gaits:** `trot` (default, used by all autonomy) is rock-solid. `walk` (crawl)
  is a property of the base M3 controller — it is only stable in a narrow speed
  band (~0.3 m/s), so the GUI commands it only within that band. **`pace`,
  `bound`, `gallop` are unstable in the base controller and will fall** — they are
  offered in the selector (marked *unstable*) for completeness only. This is a
  limit of the existing stance controller, which was not rewritten.
- **Terrain (ramp / stairs / rough patch):** present as a marked **demo zone**.
  The trot controller is not a stair-climber; driving onto the staircase or steep
  ramp can destabilize it. Not attempted — kept for visualization per spec.
- **Self-right** is a recovery **reset to an upright stand in place**, not a full
  articulated get-up maneuver (out of scope; a real get-up is a dedicated
  controller-design problem).
- **Localization is ground-truth** (documented) — no SLAM. Mapping is real
  (occupancy from LiDAR); pose is from the simulator.
- **Simulation only.** No hardware. (The wider project has a separate, untested
  Go2 hardware bring-up path; this operator system is sim-only.)

---

## Outputs

- `reports/report_*.html` — mission report (summary, waypoint table, inspection
  snapshots with marker IDs, path plot, event log, battery usage).
- `reports/snapshots/*.png` — manual + inspection snapshots.
- `reports/videos/*.mp4` — recordings.
- `reports/events.csv` — every event, timestamped.
- `debug/*.png` — build-verification screenshots (checkpoints).
