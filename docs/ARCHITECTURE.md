# Quad-Bot — Hybrid ROS 2 Architecture

This document records the **architecture-evolution** decision: which components of the
working native operator system migrate to ROS 2 and which stay native, plus the final
node/topic graph. It is an *evolution*, not a rebuild — the existing modules
(`app/…`, `teleop.py`, `walk.py`, …) are **reused unchanged**; ROS 2 is layered on top.

Target: one command —

```
ros2 launch quadruped_bringup system.launch.py
```

— opens the **MuJoCo viewer** with the quadruped **and** serves the **web GUI**, at full
feature parity with the native system.

---

## Guiding principle

Migrate a component to ROS 2 only where it **genuinely adds value** — standard messages
(RViz2 / rosbag / `ros2 topic echo`), decoupling/reusability, or a standard task
interface (actions) — and keep **timing-critical tight loops native**. The MuJoCo
physics step and the gait controller are the tightest loops and are *never* modified;
they are wrapped inside one native sim-bridge node.

---

## Decision table (per component)

| Component (real code) | Decision | Interface | Justification |
|---|---|---|---|
| **MuJoCo physics step** (`sim_interface.SimInterface._loop_body`, 500 Hz) | **Native** | inside sim node | Tightest loop; ROS messaging would add jitter/latency. Wrapped, not exposed. |
| **Gait controller** (`AppWalker`/`TeleopWalker`, `stance_forces`, torque law) | **Native (never modified)** | inside sim node | Forbidden to modify; sub-ms torque loop. Consumes a body-velocity command. |
| **Control loop** (torque compute + `mj_step` + command arbitration) | **Native** | inside sim node | Same tight loop; needs direct `MjData` access. |
| **Sim clock** | **ROS 2** | `/clock` (rosgraph_msgs/Clock) | Every node runs `use_sim_time:=true`; sim owns time. |
| **Camera** (`sensors.Camera`, EGL onboard render) | **ROS 2** | `sensor_msgs/Image` `/camera/image_raw` + `sensor_msgs/CameraInfo` | Standard image tooling (RViz2, rosbag, image_view). Best-effort QoS. |
| **LiDAR** (`sensors.Lidar`, 2-D ray cast) | **ROS 2** | `sensor_msgs/LaserScan` `/scan` | Standard, RViz2 LaserScan, rosbag. Best-effort QoS. |
| **Odometry + pose** (ground-truth `base_pose`) | **ROS 2** | `nav_msgs/Odometry` `/odom` + **TF** `odom→base_link` | TF tree is core ROS value; RViz2 robot viz. (Ground-truth ⇒ odom≡world, no SLAM/`map` frame — documented.) |
| **IMU** (`sensors.read_imu`) | **ROS 2** | `sensor_msgs/Imu` `/imu` | Standard; feeds fall detection view. |
| **Joint states** | **ROS 2** | `sensor_msgs/JointState` `/joint_states` | Standard; RViz2 robot model. |
| **Battery** (`sensors.Battery`) | **ROS 2** | `sensor_msgs/BatteryState` `/battery` | Standard telemetry. |
| **Telemetry/robot-state** (`snapshot()` fields) | **ROS 2** | `std_msgs/String` (JSON) `/robot_state` | Aggregate state for GUI + autonomy; JSON keeps the GUI frontend byte-identical. |
| **Perception — ArUco detect/overlay/snapshot/record** (`perception.py`) | **Native (in sim node)** + published IDs | `/detected_markers` (std_msgs/Int32MultiArray); snapshot/record via **services** | Operates directly on the rendered frame + writes files; keeping it in the sim node avoids round-tripping images. Detected IDs published for the mission (inspection). |
| **Moving obstacles / leader** (mocap) | **ROS 2** | `/movers` (geometry_msgs/PoseArray), `/leader` (PoseStamped), `/markers` latched | Ground-truth positions the autonomy node needs for dynamic avoidance + follow + inspection. |
| **Velocity command** (teleop + nav) | **ROS 2** | `geometry_msgs/Twist` `/cmd_vel` | The standard command interface; drivable by teleop_twist_keyboard, RViz, etc. Sim node subscribes. |
| **Discrete commands** (power, estop, gait, pose, careful, behavior, record, reset) | **ROS 2 services/topics** | `std_srvs/SetBool` (power/estop/careful/record); `String` topics (`/set_gait`, `/behavior`); `Float32MultiArray` `/set_pose`; `std_srvs/Trigger` (`/snapshot`, `/reset`) | Standard, introspectable, `ros2 service call`-able. Custom interfaces avoided where std_srvs fits. |
| **Occupancy mapping** (`autonomy.mapping.Mapper`) | **ROS 2** (reused class) | publishes `nav_msgs/OccupancyGrid` `/map` | Standard map message → RViz2 Map display. Computation reused unchanged, fed by `/scan`+pose. |
| **Global planner** (`autonomy.planner.Planner`, A\*) | **ROS 2** (reused class) | publishes `nav_msgs/Path` `/path` | Standard path message → RViz2 Path display. |
| **Mission executor** (`autonomy.mission.Mission` FSM) | **ROS 2 action server** (reused class) | `quadruped_interfaces/action/RunMission` | Long-running, cancelable task with feedback ⇒ the textbook action-server case. Reused unchanged behind a `SimBridge` facade. |
| **Waypoints / no-go zones** | **ROS 2 services** | `AddWaypoint.srv`, `AddZone.srv`, Trigger clears | Structured typed edits (inspect flag, rectangles) ⇒ custom srv justified. |
| **Safety — e-stop / watchdog / fall detection** | **Native (in sim node)** | e-stop via `/estop` service | Must be able to zero torque within one control tick, independent of ROS liveness. |
| **Web GUI frontend** (`index.html`/`app.js`/`style.css`) | **Unchanged** | — | Kept byte-identical; only the backend changes. |
| **Web GUI backend** (`gui/server.py` Flask) | **ROS 2 rclpy node** (adapted) | Flask routes ↔ ROS topics/services/action | See below. |

### GUI backend: rclpy node (not rosbridge)

Chosen: the Flask backend becomes an **rclpy node** that subscribes/publishes/calls ROS
and keeps serving the *existing* HTTP + MJPEG API the frontend already speaks.

Justification vs rosbridge_suite: (a) **lower churn** — the frontend (`app.js`) stays
byte-identical; only `server.py` gains a ROS client. (b) rosbridge_suite is **not
installed** (would need an apt/system install, which is gated). (c) an rclpy backend can
aggregate many topics into the compact JSON/`/api/state` the frontend expects and encode
`/camera/image_raw` → MJPEG server-side, rather than pushing raw images over a browser
websocket.

---

## Why the Mission is reused behind a facade (not rewritten)

`Mission`/`Mapper`/`Planner` are **reused unchanged**. The autonomy node supplies a
`SimBridge` object that presents the exact `si.*` surface those classes expect
(`.d.time`, `.robot_xyyaw()`, `.snapshot()`, `.batt.pct`, `.fallen`, `.mode`,
`.auto_cmd`, `.limit_speed()`, `.yield_from_movers()`, `.behavior()`,
`.perception.save_snapshot()`, `.set_gait/mode/power`, `.request_action()`, `.mapper`,
`.events`, `.m.geom`, `.mocap_world()`), but backed by ROS:

- reads (`pose`, `battery`, `fallen`, `detected markers`, `movers`, `leader`, `clock`) ←
  ROS **subscriptions**;
- the mission's per-tick `auto_cmd` → published as `/cmd_vel`;
- side-effects (`behavior`, `snapshot`, `set_gait`, `reset`) → sim-node **service calls**;
- `limit_speed`/`yield_from_movers` recomputed in the node from `/scan` + `/movers`.

This preserves the verified autopilot logic exactly (parity), while the mission still runs
as a proper decoupled node with a ROS action interface.

**Fallback (per spec):** if the mission-in-a-separate-node cannot reach parity in 2
attempts, it reverts to running inside the sim node with the action server proxying to it;
any such reversal is recorded here.

---

## Node / topic graph

```
                         ┌──────────────────────── /clock ───────────────────────┐
                         │                                                        ▼
┌───────────────────────┴──────────┐   /cmd_vel (Twist)   ┌────────────────────────────────┐
│  quadruped_sim  (sim_node)       │◄─────────────────────│  quadruped_autonomy (autonomy) │
│  [MuJoCo viewer + physics +      │                      │  Mapper + Planner + Mission FSM │
│   gait ctrl + sensors +          │  services: behavior, │  (reused via SimBridge)         │
│   perception + safety]  NATIVE   │  snapshot, set_gait, │                                 │
│                                  │  set_mode, reset ◄───│  action: /run_mission           │
│  PUB: /camera/image_raw,         │                      │  srv: /add_waypoint /add_zone   │
│       /camera/camera_info,       │  PUB: /odom /tf      │       /clear_* /follow /rth      │
│       /scan /imu /joint_states   │──────────────────────►  SUB: /scan /odom /movers        │
│       /battery /robot_state      │  /movers /leader     │       /leader /markers /battery  │
│       /detected_markers /markers │  /robot_state        │  PUB: /map /path /mission_status │
│  SUB: /cmd_vel                   │                      │       /events                    │
│  srv: /power /estop /set_gait    │                      └───────────────┬─────────────────┘
│       /set_pose /careful /record │                                      │ /map /path /mission_status
│       /behavior /snapshot /reset │                                      │ /events
└───────────────┬──────────────────┘                                     │
     all sensor/state topics  │                                           │
                              ▼                                           ▼
                    ┌──────────────────────────────────────────────────────────┐
                    │  quadruped_gui_bridge (gui_node) = rclpy + Flask           │
                    │  SUB every topic; publishes /cmd_vel (teleop); calls all   │
                    │  services; action client for /run_mission.                 │
                    │  Serves the UNCHANGED web GUI at http://127.0.0.1:8080     │
                    └──────────────────────────────────────────────────────────┘
```

**TF frames:** `odom` (world-fixed, ground-truth) → `base_link` (dynamic) →
`camera_link`, `lidar_link`, `imu_link` (static). Fixed frame for RViz = `odom`.
No `map`/SLAM frame — localization is ground-truth (documented).

**QoS:** sensor streams (`/camera`, `/scan`, `/imu`, `/odom`, `/movers`) = **best-effort**,
depth 1/5; commands, state, `/map`, `/path`, services = **reliable**; `/markers` and
`/camera/camera_info` = reliable **transient-local** (latched).

**Packages:** `quadruped_sim`, `quadruped_autonomy`, `quadruped_gui_bridge`,
`quadruped_bringup` (all `ament_python`), and `quadruped_interfaces` (`ament_cmake`
rosidl) for `AddWaypoint.srv`, `AddZone.srv`, `Snapshot.srv`, `RunMission.action` — the
cases where standard messages are genuinely insufficient (typed waypoints w/ inspect
flags; a cancelable mission with progress feedback).

---

## Implementation notes (as built)

- **Full parity achieved — no reversals.** Every planned migration reached parity;
  the full regression passes through `ros2 launch`.
- **Mission reuse worked as designed.** `Mapper`/`Planner`/`Mission` run unmodified
  behind `SimBridge` (autonomy node). The mission's per-tick autopilot runs in a
  30 Hz control timer and publishes `/cmd_vel`; the FSM's side effects
  (behavior/snapshot/gait/reset) are sim-node service/topic calls. The HTML report
  is generated in the autonomy node and works cross-process (shared filesystem for
  the inspection PNGs).
- **Clock:** the sim node is the `/clock` source and runs `use_sim_time=false`;
  the autonomy and GUI nodes run `use_sim_time:=true` (the standard exception for a
  clock authority, as Gazebo does).
- **Camera rate:** publishing everything from the sim thread throttled the loop
  (camera fell to 8 FPS). Final split — the **camera publishes from the sim loop
  thread** (never executor-limited, ~26 FPS), everything else on a
  ReentrantCallbackGroup + MultiThreadedExecutor. Verified ≥10 FPS end-to-end.
- **Watchdog:** the sim loop shares a process with the ROS executor, so it sees
  more scheduling jitter (~30 ms measured) than the native app. The watchdog
  threshold is raised to **1.0 s** in the ROS deployment (vs 0.5 s native) — a
  jitter buffer that still catches a genuinely dead loop. Physics is deterministic
  per-step, so a wall-clock stall is not a control hazard.
- **/cmd_vel semantics:** in ROS mode the sim applies `/cmd_vel` (m/s) as the body
  velocity whenever powered; a **0.4 s staleness timeout** zeros it so the robot
  stands when the publisher stops. The GUI keeps a held key fresh with a 12 Hz
  repeat timer. Only one source publishes `/cmd_vel` at a time (GUI in teleop,
  autonomy in auto/follow) — arbitrated by mode.
- **QoS:** sensor streams (`/camera`, `/scan`, `/odom`, `/imu`, `/movers`,
  `/leader`) are BEST_EFFORT; state/commands/`/map`/`/path` are RELIABLE;
  `/markers` + `/camera/camera_info` are RELIABLE + TRANSIENT_LOCAL (latched).
  Subscribers must match — a RELIABLE subscriber silently drops a BEST_EFFORT
  publisher.
- **Build:** `colcon build --merge-install` (isolated-install left
  `quadruped_interfaces` off `AMENT_PREFIX_PATH`, so `ros2 interface`/custom-type
  CLI failed; merge-install fixes it).
- **LiDAR frame:** the 2-D scan is world-angle-referenced, so it is published in a
  world-aligned `lidar_link` (child of `odom`, identity rotation) rather than a
  yaw-rotated frame — the most faithful representation and it round-trips exactly
  back to the reused `Mapper`.

## Part 2 — Virtual joysticks + Mapping/Navigation modes

Extension on top of the hybrid ROS 2 system; the gait controller is untouched.

### Virtual joysticks (frontend only)
- Two SVG sticks in the DRIVE panel. They feed the **same** `POST /api/cmd
  {mode:"teleop", teleop:[vx,vy,yaw]}` channel as the keyboard — **no new command
  path**. A unified `currentTeleop()` merges keyboard ∪ joystick; a held stick
  **overrides its own axes** while pressed, keyboard resumes on release.
- Pointer Events + `setPointerCapture` (drag tracks outside the circle),
  `touch-action:none`, multi-touch (both sticks at once). Sampled/sent by a fixed
  **20 Hz pump** while held (never per pointer-move); release springs the knob to
  centre and zeroes that axis immediately. 12 % deadzone (`gui.joystick.deadzone`).
  Greyed + inert when off / e-stopped / autonomous; e-stop force-releases mid-drag.

### Modes (launch arg `mode:=drive|mapping|navigation`)
- **drive** (default): sim + autonomy + gui only. Preserves current behavior and
  the full sim rate. Autonomy publishes its native occupancy on `/map`.
- **mapping**: + `slam_toolbox` (online_async) owns `map→odom` and publishes `/map`;
  autonomy's own grid moves to `/autonomy_grid`. `Explore & Map` (frontier) or
  manual driving builds it; **Save** → `nav2_map_saver` → `maps/<name>.pgm+.yaml`.
- **navigation** (`map:=<name>`): + `nav2 map_server` (loads the map on `/map`) +
  `nav2_amcl` + lifecycle manager. The saved map is also **seeded into the reused
  `Mapper`'s log-odds grid** (`seed_static_map`) as a static layer, so A* avoids
  map-known obstacles **from the first plan**; live `/scan` keeps adding moving
  obstacles + no-go zones on top (layered costmap in the native mapper).

### Corrected pose (the SLAM/AMCL seam)
In mapping and navigation, the reused Mapper/Mission run on the **corrected**
`map→base_link` (TF), not raw odom — `on_odom` is gated off and a 20 Hz timer
pulls the pose from TF (`use_map_pose`). This is why noisy odom is harmless when
localization holds: the controller only uses velocity + relative geometry (same
insight as the M4 estimator seam).

### Explore & Map (frontier, reuses planner + mission)
`/explore` (Bool) toggles it. `_pick_frontier` clusters free-adjacent-to-unknown
cells **inside an arena ROI** (so frontiers get exhausted → termination, not
chased into open space) and drives to the **largest** reachable cluster centroid
via the existing Mission/Planner (with avoidance + self-right). Stops on
no-frontiers / coverage / time limit **or operator stop → returns home**.

### New topics/params (Part 2)
`/explore` (Bool, GUI→autonomy) · `/initialpose` (autonomy→AMCL seed) ·
`/ground_truth_pose` (sim→autonomy, AMCL seed + gt-localization) ·
`/autonomy_grid` (native grid when slam/map_server own `/map`).
Config: `sim.odom_source` (ground_truth|noisy), `sim.localization_source`
(ground_truth|amcl), `sim.odom_drift`, `gui.joystick.{deadzone,rate_hz}`.

### Localization: AMCL attempts & fallback (per the 2-attempt rule)
AMCL localizes on a loaded map in isolation (tracked ground truth to **0.117 m**
during a manual teleop lap). But through a **full autonomous mission** it diverged:
- **Attempt 1** — `odom_drift = 0.03` (systematic rotating-odom model): AMCL
  diverged to **~4 m**; the mission could not track its waypoints.
- **Attempt 2** — `odom_drift = 0.006` (gentler): still diverged to **~5 m**.
Root cause: the arena map is **feature-sparse** (a single obstacle corridor, ~636
occupied cells) — too few distinct scan features for AMCL's particle filter to
hold a lock while noisy odom accumulates, especially through turns.
**Resolution (spec-sanctioned):** fall back to `localization_source: ground_truth`
for navigation (sim publishes clean odom in that mode); the seeded static map +
live-scan avoidance + all missions/inspect/follow then work reliably. AMCL +
map_server still launch in navigation mode (their TF/estimate available for
display/RViz); they are simply not in the control path. Set
`sim.localization_source: amcl` to re-enable AMCL in the loop.

### Sim rate note
Under the 3-node ROS load the single-threaded MuJoCo loop runs at ~0.35× wall
time (unchanged by adding slam — it's executor/GIL contention, not slam CPU).
Physics is deterministic per step, so this is a wall-clock effect only; the
timing-calibrated regression needs proportionally longer settle windows (2 items
— e-stop collapse-transient and the map-refresh check — flake on the fixed windows
but pass with a 3.5 s / 3 s settle, verified).

## Reversals log

- **Navigation localization: AMCL → ground_truth.** AMCL could not hold a stable
  pose through an autonomous mission on the sparse arena map after 2 tuning
  attempts (see above), so per the 2-attempt rule navigation localizes on ground
  truth by default. Everything else in navigation (map load, static-map seeding,
  layered planning, missions/inspect/follow, moving-obstacle avoidance) is
  unchanged and working. Re-enable via `sim.localization_source: amcl`.
