# CLAUDE.md — Dynamic Quadruped Project

> The bulk of this file is a **design journal** (milestones M1–M5, locked decisions, learnings). Read it for *why* things are the way they are. This top section is the **working quick-reference**: how to run, verify, and where the code lives. The milestone sections below remain the source of truth for rationale.

## Quick reference

**Setup.** Pure-Python, no build step, **not a git repo**. Single flat directory of scripts; the Go2 model lives in `mujoco_menagerie/unitree_go2/` (sparse checkout — its `.git` is the menagerie's, not this project's).
```bash
pip install mujoco numpy scipy osqp            # core (M1–M5); tested on mujoco 3.9.0
pip install gymnasium stable_baselines3 torch  # + RL scaffold (rl_*.py)
pip install jax brax mujoco-mjx                # + GPU/MJX port (rl_mjx.py)
```

**No test runner.** "Tests" are headless `--check` / `--selftest` runs that print metrics and assert *the robot doesn't fall* — this is how every controller is verified. Run the relevant script's check after any change to a controller.

| Script | `python <script>` (default) | Key flags |
|---|---|---|
| `leg_demo.py` | viewer: 1 leg traces a foot circle (M1) | — |
| `stand_balance.py` | viewer: stand + periodic shoves (M2) | `--still` quiet stand · `--check` metrics |
| `walk.py` | viewer: trot forward (M3) | `--check` metrics |
| `estimator.py` | headless open- + closed-loop estimator scoring (M4) | `--view` trot on estimate · `--view-noisy` |
| `srbd_mpc.py` | (needs a flag) | `--selftest` QP sanity · `--check` MPC trot · `--view` · `--fullstack[-view]` MPC-on-estimate |
| `teleop.py` | keyboard drive, M3 ctrl (WASD/QE/space/1–5) | `--mpc` drive w/ MPC · `--check` / `--check-mpc` gait tests |
| `robustness.py` | all Track-B sweeps | `--latency` · `--actuator` · `--random` |
| `hardware_spec.py` | torque/power envelope → motor+battery spec (Track C) | — |
| `deploy_go2.py` | **real Go2**: full stack on hardware (UNTESTED) | `--dry-run` offline · `--check-map` · `--stand` · `--mpc` · `--iface`/`--vx`/`--duration` |
| `rl_env.py` | prints a random-rollout sanity check | — |
| `rl_train.py` | PPO train (CPU) | `--smoke` 30k-step check · `--envs N` · `--steps N` |
| `rl_play.py <ckpt> <vecnorm>` | viewer: play a trained policy | — |
| `rl_mjx.py` | (needs a flag) | `--bench` throughput · `--train` |

**Cross-file architecture — one extension point.** The controllers form a single inheritance chain; each milestone adds capability by overriding **exactly one method, `stance_forces`** (how to turn a desired body wrench into per-foot ground-reaction forces). Everything else — gait clock, swing trajectory, `Jᵀf` torque mapping — is inherited unchanged.
```
Balancer (stand_balance.py)         static wrench→GRF least-norm solve  [M2 force engine]
   └─ used by ─► Walker (walk.py)   + gait clock + swing + Raibert foothold  [M3]
                   ├─ MPCWalker (srbd_mpc.py)          stance_forces = convex-MPC QP  [M5]
                   └─ TeleopWalker (teleop.py)         + gait library + turning
                        └─ MPCTeleopWalker             stance_forces = MPC on the gait lib
```
**Perception seam (the sim-to-real bridge).** `Walker.torques(d, t, percept=None)` reads the world **only** through a perception dict. `Walker.perceive()` builds it from sim ground truth; `estimator.closed_loop_ctrl` / `setup_closed_loop(Controller)` (estimator.py) inject one built by `StateEstimator` (IMU+encoders+contact) instead — *no ground truth in the control path*. This is why the same controller code runs in M3 (truth) and M4b/full-stack (estimate). The controller never uses absolute horizontal position — only velocity, height, orientation, and *relative* geometry — so the unobservable drifting yaw/position is harmless. **The seam now has a hardware side:** `go2_hw.Go2Hardware` (`go2_hw.py`) provides the identical `read()`/`send_torque()` against a real Unitree Go2 over unitree_sdk2 DDS, so everything between sense and act runs unchanged on the robot (`deploy_go2.py`). See the Hardware bring-up section.

The **RL scaffold** (`rl_env.py`, `rl_mjx.py`) is a *parallel alternative* to this whole chain: one PPO policy replaces estimator+MPC+gait. It shares the M1 impedance law (`tau=kp(q*−q)−kd·qd`) and Track-B domain randomization, nothing else.

## What we're building
A Mini-Cheetah-class **dynamic quadruped**, from scratch. Sim-first in **MuJoCo**, then port to hardware. End goal is dynamic locomotion via **convex MPC + whole-body control** — not just open-loop walking.

The owner has a strong ROS 2 / kinematics background (built a 7-DOF arm and a SCARA, both with custom IK solvers and CAN-FD motor control) and reuses those patterns here: the leg IK is "the SCARA 2R with a rotation in front of it," and the control law is the same MIT impedance mode the arm's DAMIAO motors run.

## Working style (match this)
- **Brick by brick, one concept at a time.** Go deep on the current concept; don't jump ahead or open several threads at once.
- **Concise and results-oriented.** Prefer finished, verified deliverables over drafts. Cut length; no filler.
- **Verify before delivering.** Any math or controller (IK especially) gets checked numerically against ground truth before it's handed over.
- **Diagrams help.** Use them for architecture / pipeline / geometry when they clarify faster than prose.
- **Map the forks, then act.** Lock decisions before building.

## Locked design decisions
- **Target:** full dynamic locomotion, MPC / Mini-Cheetah class.
- **Actuators:** quasi-direct-drive BLDC with FOC torque control → **DAMIAO DM-series over CAN-FD**. Reuses the arm's comms + MIT-mode knowledge. Hobby servos are *rejected* (position-only, no torque sensing, can't do dynamic gaits). Exact DM model is TBD until robot mass + leg length are fixed (rule of thumb: ~12–18 Nm peak per joint for an ~8–10 kg robot).
- **Sim-first in MuJoCo.** Chosen for contact-physics fidelity; it is the locomotion-research standard. An MPC walker cannot be safely tuned on hardware first. Hardware bring-up comes later and reuses the arm's CAN-FD stack.
- **Control law (sim and hardware are the same object):**
  ```
  tau = kp*(q_des - q) + kd*(qd_des - qd) + tau_ff
  ```
  In sim we compute `tau` and feed it to MuJoCo. On hardware the DAMIAO firmware computes the same equation and we send `q_des, qd_des, kp, kd, tau_ff` over CAN-FD. Sim-to-real for the low level ≈ "stop computing tau yourself, hand the identical numbers to the motor."

## Leg model (Milestone 1 — DONE)
3-DOF, Mini-Cheetah style. **Frame: x = forward, y = left, z = up.** All joints at 0 → leg hangs straight down (−z).
- `abad` : hinge about **x** — swings the whole leg sideways
- `hip`  : hinge about **y** — thigh forward / back
- `knee` : hinge about **y** — bends the calf
- Lengths: thigh `l1` = calf `l2` = **0.20 m**.
- **ab/ad offset = 0** — deliberate simplification for a clean closed-form IK. Generalize later if a real lateral offset is added.
- Foot: point contact. **Knee-back** convention (flip `knee_back` for the mirror branch).

### IK (closed-form, two steps)
1. **ab/ad** = `atan2(py, -pz)` — rotates the leg plane sideways.
2. Collapse into the sagittal plane and solve the **planar 2R** (same as the SCARA): law of cosines → knee, `atan2` → hip.

Verified against MuJoCo FK to **< 1e-6 m** over 2000 random reachable targets.

### Controller
Joint-space impedance + gravity/Coriolis feedforward.
- Gains: `KP = [80, 120, 120]`, `KD = [2, 3, 3]` (abad, hip, knee).
- `tau_ff = data.qfrc_bias` (MuJoCo's gravity + Coriolis bias is exactly the `tau_ff` slot).
- **Velocity feedforward matters**: finite-differencing `q_des` for `qd_des` cut tracking from 3.6 mm → 0.059 mm. Peak torque ~3.2 Nm of a ±30 Nm limit.

## Stand & balance (Milestone 2 — DONE)
Floating-base 4-leg balance, built on the **Unitree Go2** model from `mujoco_menagerie` (decision: reuse a proven URDF+inertias+meshes instead of hand-authoring; the menagerie Go2 already uses `motor` torque actuators — `data.ctrl` is Nm, matching our control philosophy exactly). Robot is **15.2 kg**, stand height target **0.28 m** (0.30+ nears the leg-reach singularity → steady-state droop). Actuator order FL,FR,RL,RR × (hip,thigh,calf); leg DOF adrs 6–17.

**Controller = the static special case of the M5 MPC.** Three steps (`Balancer.balance_torques`):
1. **Body wrench (world frame).** PID on force, PD on torque:
   `F_des = m*g_up + Kp_lin*(p*−p_com) − Kd_lin*v + ∫`,  `M_des = −Kp_ang*e_R − Kd_ang*ω`.
   Orientation error `e_R = 2*sign(qw)*quat_xyz` (small-angle). COM from `data.subtree_com[base]`, body vel from `mj_objectVelocity`.
2. **Force distribution.** Split the wrench among 4 stance feet as GRFs: `Σf_i = F_des`, `Σ r_i×f_i = M_des` (6 eq, 12 unknowns) → least-norm solve `f = Aᵀ(AAᵀ)⁻¹b`, clamp `f_z ≥ 0` (feet can't pull). MPC later replaces this static solve with a predictive QP + friction cones over a horizon.
3. **GRF → joint torque.** Foot is pinned by contact, so `tau_leg = −J_legᵀ f_i` produces GRF `f_i` on the body. `J` from `mj_jac` on the foot point. Plus per-leg gravity comp (`qfrc_bias`) and a small posture PD toward home.

**Gains:** `KP_LIN=[600,600,2000]`, `KD_LIN=[70,70,140]`, `KI_LIN=[0,0,700]` (height only), `KP_ANG=[220,220,120]`, `KD_ANG=[18,18,12]`, posture `KP_POS=4, KD_POS=0.4`.

**Verified (`--check`):** quiet stand height err **3.2 mm**, tilt **0.3°**, peak torque **5.8 Nm** of 23.7 available. Shove 90 N×0.2 s (18 N·s, ~1.2 m/s on 15 kg): peak tilt 3.5° → settles 2.4°, **does not fall**. Horizontal peak dev 117 mm, parks ~62 mm off-center.

**Key learnings (locked):**
- **Integral belongs on height only.** Gravity is the only constant disturbance; a horizontal integral winds up during a shove and tips the robot.
- **A fixed stance cannot re-center a hard shove** — pushing back harder than friction allows just slips a foot. Recovering horizontal *position* requires **taking a step → that's M3.** M2 owns orientation + height (both fully recover); position recovery is M3's job.
- **Posture PD is load-bearing**, not cosmetic: dropping `KP_POS` below ~1 makes the legs buckle and the robot falls.

## First walk (Milestone 3 — DONE)
**Trot gait** on the Go2, built directly on the M2 force engine (`walk.py`, `Walker` reuses `Balancer`). Two changes turn standing into walking:
1. **Gait clock.** Per-leg phase splits the cycle into **stance** (foot down → M2 force control) and **swing** (foot in air → tracks a trajectory to its next foothold). Trot = diagonal pairs **FL+RR / FR+RL**, duty 0.5, period `T_GAIT=0.40 s`. Wrench is distributed among **stance feet only** (2 at a time in a trot → A is 6×6, exactly determined).
2. **Body regulates horizontal VELOCITY, not position** (`Fxy = KV_XY*(v_cmd − v)`), while still holding height (PID) + orientation (PD). This is what lets it translate and re-center — the thing M2 couldn't do.

**Swing control:** Cartesian impedance `tau = Jᵀ(Kp(p*−p) + Kd(v*−v))` toward a foot trajectory (smootherstep in xy, `SWING_H=0.09 m` sine bump in z) with velocity feedforward. **Foothold = Raibert heuristic:** `p_td = p_hip + (T_st/2)·v + K_RB·(v − v_cmd)`.

**Key learnings (locked):**
- **Smooth startup ramp is essential.** Jumping from a static stand into a trot lurches (11° tilt, torque saturation). Ramping `v_cmd` 0→V_DES over `V_RAMP=1 s` drops peak tilt to ~3.6° and kills the transient. Startup vs steady are different regimes — always measure both.
- **Speed is stride-limited, not gain-limited.** Commanding 0.3 m/s yields ~0.24 m/s; `K_RB`/`KV_XY` barely move it (raising them tilts/topples instead). Tight velocity tracking is exactly what the **M5 MPC** adds — heuristic foot placement tracks loosely by design.
- A trot is **statically unstable** mid-step (only 2 feet down); it stays up via momentum + foot placement, not a wide base. Good — that's the dynamic regime the project targets.

**Verified (`walk.py --check`, 8 s):** trots **1.8 m, does not fall**. Steady (t>2 s): **0.24 m/s**, tilt **0.9°**, height **296 mm**, peak τ **18.9 Nm**. Startup peak: tilt 3.6°, τ 27 Nm.

**Gait torques (for DAMIAO sizing):** peak per joint type — **abduction 12.2, hip 9.2, knee 27.0 Nm** (Go2 limits 23.7/23.7/45.4). The **knee dominates** (~27 Nm); standing was only ~6 Nm, confirming gaits — not statics — size the actuators. Scale by mass/leg-length when robot dims are fixed.

## State estimation (Milestone 4 — DONE, control loop CLOSED)
Until M4 every controller read **perfect** body pose/velocity from the sim (`Balancer.body_state`). Hardware has no oracle — only **IMU** (accelerometer = specific force + gyro = body angular rate), **joint encoders** (q, qd), and **contact**. `estimator.py` reconstructs the floating-base state from only those signals and `--check` scores it against sim ground truth. Controllers are unchanged; their *inputs* become estimated — that is the entire sim-to-real bridge.

**IMU sensors:** added via `scene_sensors.xml` (wraps the menagerie scene, puts `accelerometer`+`gyro` on the Go2 `imu` site). Verified conventions: accel reads `[0,0,+9.81]` static-level (specific force), `a_world = R·acc + [0,0,−9.81]`; gyro = body-frame `ω`.

**Two estimators:**
1. **Attitude — complementary (Mahony) filter.** Integrate gyro (good short-term) + pull roll/pitch toward the accelerometer's gravity direction (kills drift). Correction = `cross(acc_meas, up_pred)` (sign matters — the flipped sign *diverges*; verified 30°→0.08° convergence). **Yaw is unobservable** without a magnetometer and drifts with gyro bias — by design.
2. **Velocity + height — linear Kalman filter.** PREDICT by strapdown-integrating the accelerometer; CORRECT with **leg odometry**: a foot in contact is stationary in the world, so `v_body = −R(ω×p_foot + J_foot·qd)` is an independent velocity measurement (and `z_body = FOOT_R − (R·p_foot)_z` a height measurement). `LegKin` computes `p_foot`/`J_foot` in the body frame from **q alone** (aux MjData, base pinned at origin) — hardware-faithful FK, no body-pose leak.

**Key learnings (locked):**
- **Contact must be gated to firm/mid-stance.** Feet at touchdown (impact) / push-off aren't stationary and poison the velocity measurement (0.38→0.08 m/s by gating to stance-phase `[0.2,0.9]`). On hardware this gate = a foot-force threshold. Estimator stays generic (consumes a contact list).
- **Low process noise smooths IMU impact spikes.** Foot-strike shocks integrate into velocity; `Q_vel≈1e-6`, `rv≈1e-2` rejects them (vel RMS 0.37→0.12). Too low → laggy.
- **Yaw drift = ∫(gyro bias)**, unfixable without an absolute heading reference. Expected, not a bug.

**Verified (`estimator.py --check`, 8 s trot):**
| IMU | roll/pitch RMS | velocity RMS | height RMS | yaw drift |
|---|---|---|---|---|
| clean | 2.8° | 0.12 m/s (max 0.22) | 19 mm | ~0° |
| noisy (acc σ=0.5, gyro bias 0.01) | 1.0° | 0.12 m/s | 18 mm | 4.6° (=∫bias) |

(Velocity RMS includes the gait-frequency vertical bob; the control-relevant *horizontal* velocity tracks tighter.)

### Closing the control loop (M4b — DONE)
The walk now runs **on the estimate**, not ground truth. `Walker.torques` was refactored to consume a **perception dict** (`Walker.perceive` builds it from sim ground truth by default; the closed loop injects an estimated one). Every world quantity is reconstructed from estimate + kinematics:
`com = p_est + R_est·com_body`, `foot = p_est + R_est·foot_body`, `J_world = R_est·J_body`, `ω = R_est·gyro`, leg gravity-comp from `(q, qhat)` via `LegKin.gravity_comp`. **Key insight that makes it work:** the controller never uses absolute horizontal position — only velocity, height, orientation, and *relative* geometry (`foot − com = R_est·(foot_body − com_body)`, where `p_est` cancels). So the unobservable, drifting horizontal position is harmless.

**Verified (`python estimator.py`):**
| Loop / IMU | walks | tilt | speed | est vel err |
|---|---|---|---|---|
| open-loop, heavy noise | (control on truth) | — | — | tracks: 1.2° / 0.12 m/s |
| **closed, clean** | **2.06 m, no fall** | 7.1° | 0.28 m/s | 0.093 m/s |
| **closed, realistic noise** (acc 0.1, bias 0.005) | **1.99 m, no fall** | 7.9° | 0.27 m/s | 0.093 m/s |
| closed, 10× noise (acc 0.5, bias 0.01) | falls @3.7s | — | — | diverges (0.57) |

**Key learnings (locked):**
- **Closing the loop costs ~7° of tilt** vs 0.9° on ground truth — estimation error (mainly the 3° attitude error from the accelerometer being corrupted by body acceleration during the trot) feeds the orientation control. The robot still walks; tightening this is what M5/better estimation buy.
- **Gyro bias must be estimated** (Mahony integral term, `k_bias`) or it biases the control moment and tips the robot. But the integral also learns a *spurious* bias from dynamic-motion accel disturbance, so keep `k_bias` small (0.1).
- **Finite robustness margin:** closed-loop tolerates realistic IMU noise (acc ≤0.2 m/s² ≈ 4× a BMI088, bias ≤0.005) but diverges at ~10× — a tilt→attitude-error→velocity-drift→tilt spiral. Open-loop estimation stays accurate at the same noise (the loop amplifies error).

## Dynamic locomotion — convex MPC (Milestone 5 — DONE, END GOAL reached)
The SRBD convex MPC replaces M2's one-shot static `distribute()` with a **predictive QP over a 0.3 s horizon** (`srbd_mpc.py`, the MIT Cheetah convex MPC). The robot is one rigid body, legs are massless force vectors.

**Model.** State `x = [θ, p, ω, v, g] ∈ R¹³` (gravity augmented → linear dynamics). Composite inertia `diag≈(0.17, 0.48, 0.54)` summed from all 13 bodies (parallel-axis) at the nominal config. Continuous `A,B` (orientation kinematics `θ̇=Rz(ψ)ᵀω`, `ṗ=v`, `ω̇=I_w⁻¹Σrᵢ×fᵢ`, `v̇=Σfᵢ/m+g`), Euler-discretized at `DT_MPC=0.03`.

**QP (sparse, OSQP), horizon N=10.** Variables = `[x₁..x_N, u₀..u_{N-1}]` (forces). Minimize `Σ‖xₖ−x_ref‖²_Q + Σ‖uₖ‖²_R` s.t. dynamics equality, friction cone `|f_xy|≤μf_z` (μ=0.5), `0≤f_z≤250 N`, and **swing-foot forces=0 from the gait contact schedule** over the horizon. First-step stance forces → `tau=−Jᵀf` (the M2 mapping); **swing + gait inherited unchanged from M3** via the `stance_forces` override. Re-solved every 10 control steps (~100 Hz), faster than real-time.

**Verified:**
- **QP sanity (`--selftest`):** standing → **37.6 N/foot = mg/4** (37.3), zero horizontal, ΣF_z=mg. The optimizer is correct.
- **Trot (`--check`):** **2.45 m in 8 s**, speed **0.33 m/s** (cmd 0.30), tilt 2.6°, height 282 mm, peak τ 30 Nm.
- **Velocity tracking — the M5 win (MPC vs M3 heuristic):**

  | cmd vx | M3 | **M5 MPC** |
  |---|---|---|
  | 0.2 | 0.16 | **0.24** |
  | 0.3 | 0.24 | **0.33** |
  | 0.4 | 0.33 | **0.42** |
  | 0.5 | 0.41 | **0.51** |

  M3's heuristic foot placement is stride-limited and **undershoots ~0.07 everywhere**; the MPC **tracks the command** because it optimizes forces over the future contact schedule.

**Key learnings (locked):**
- **MPC needs no integral, but needs a high height-track / force ratio** (`Q_z=2000, R=1e-4`). With low `Q_z` the body steadily **sags and collapses** — the SRBD ignores leg mass + contact compliance, so commanded ΣF_z>mg isn't fully realized, and without strong tracking there's nothing to correct the droop (M3 used a height integral instead).
- **Composite inertia must be computed from a forward-kinematics'd config** — a fresh `MjData` has all bodies at the origin → singular inertia (caught this bug).
- The MPC is the static `distribute()` generalized: standing is its 1-step special case (hence the clean mg/4 self-test), walking is the N-step receding-horizon version. "Stand is the static special case of the MPC" — now literally true in code.

### Full stack — MPC on the estimate (DONE)
The complete hardware-faithful controller: **M5 MPC + M3 swing/gait running on the M4 estimate, no ground truth anywhere in the control path** (`srbd_mpc.py --fullstack`, `--fullstack-view`). Wires `MPCWalker` into `estimator.closed_loop_ctrl` (`setup_closed_loop(MPCWalker)`).

| Configuration | speed (cmd 0.30) | tilt | |
|---|---|---|---|
| M5 MPC on **ground truth** | 0.33 | 2.6° | `srbd_mpc --check` |
| M3 heuristic on **estimate** (M4b) | 0.28 | 7.1° | `estimator` |
| **M5 MPC on estimate (full stack)** | **0.29** | **4.4°** | `srbd_mpc --fullstack` |

**Finding:** MPC-on-estimate keeps velocity tracking *and* **halves the tilt** vs the heuristic-on-estimate — the predictive force QP absorbs estimation error better than the instantaneous PD. Under realistic IMU noise it stays up but gets wobbly (~13° tilt) — that wobble is the sim-to-real margin to harden (Track B work: latency, actuator bandwidth, domain randomization).

**Still open:** time-varying `A,B` over the horizon (predicted footholds), faster gaits/gallop, terrain, turning.

## Sim-to-real robustness (Track B — DONE)
Stress the controller until it breaks; each breaking point → a hardware requirement (`robustness.py`). Latency + actuator tested on MPC/ground-truth (isolate the low-level effect); domain randomization on the full stack (ship config).

| Study | Breaks at | **Hardware requirement** | Margin |
|---|---|---|---|
| **Control latency** (sense→act delay) | falls at 26 ms (ok ≤22) | total loop latency **<~20 ms** | CAN-FD round trip <1 ms → **~20×** |
| **Actuator bandwidth** (1st-order torque lag) | falls at 70 ms / 2 Hz (ok ≤40 ms / 4 Hz) | motor torque bandwidth **≥~4 Hz** | DAMIAO current loop ~kHz → **huge** |
| **Domain randomization** (12 trials: payload≤3 kg, μ 0.4–1.0, IMU noise+bias, ≤60 N pushes) | — | survives most model error | **83 % survival** |

**Findings (locked):**
- **The low-level hardware requirements are trivially met.** The controller tolerates ~20 ms latency and ~40 ms actuator lag — orders of magnitude more than DAMIAO-over-CAN-FD will ever exhibit. Real-time timing is *not* the risk for this robot.
- **Model error is the real robustness limit**, not the hardware. The two domain-randomization failures were **high payload + low friction** (feet slip when heavy + slick). Operational implication: keep payload modest and ensure good foot grip; consider an MPC friction-cone margin.
- 83 % survival is under *aggressive* randomization (3 kg = 20 % overload, μ down to 0.4, 60 N shoves) — realistic conditions would be higher. Good enough to trust on hardware with care.

## Hardware spec & BOM (Track C — DONE)
Read off the sim (`hardware_spec.py`, MPC trot across 0.2–0.5 m/s + 50 N pushes), **for the 15.2 kg Go2-class model** (torque scales ~linearly with mass — a 10 kg build needs ~0.65×).

**Per-joint envelope (observed peak → spec with ×1.5 margin):**
| Joint | peak torque | peak speed | peak power | → motor spec |
|---|---|---|---|---|
| abduction | 5.8 Nm | 12 rpm | 5 W | ≥9 Nm |
| hip | 11.2 Nm | 53 rpm | 61 W | ≥17 Nm, ≥79 rpm |
| **knee** | **32.3 Nm** | 121 rpm | 365 W | **≥48 Nm, ≥181 rpm, ≥550 W** |

The **knee dominates** (matches the real Go2's 45 Nm knee limit). **Power:** mean ~155 W mech / ~260 W elec → battery **~130 Wh (6S ~5.8 Ah) for 30 min**, ~65 Wh for 15 min.

**Knee design fork:** 32 Nm at 15 kg is past most affordable single QDD motors' comfort zone. Two paths (Go2/Mini-Cheetah use the linkage one):
- **(a) parallel knee linkage ~2:1** → knee motor only needs ~24 Nm → **uniform ~24–27 Nm motors for all 12 joints** (simplest/cheapest BOM, more mechanical design).
- **(b) direct-drive knee** → a ~50 Nm motor at the knee, smaller motors for hip/abad (mixed BOM, no linkage).

**Motor candidates (researched, confirm vs current datasheet):**
| Motor | peak torque | gear | price (approx) | role |
|---|---|---|---|---|
| **DAMIAO DM-J4340** | 9 Nm rated / **27 Nm peak** | 40:1 | ~$180 (CN) / $267 (West) | uniform (w/ knee linkage) or hip/abad |
| DAMIAO DM-J8009 | ~40 Nm | | ~$385 | direct-drive knee |
| **CubeMars AK70-10** | **24.8 Nm peak** | 10:1 | ~$311 | uniform (w/ linkage) or hip/abad |
| **CubeMars AK10-9 V3** | **53 Nm peak** | 9:1 | ~$450 | direct-drive knee |

All are MIT-mode over CAN/CAN-FD — i.e. `tau=kp·e+kd·ė+τff` is firmware, matching the control stack and the arm's comms.

**Recommendation:** **(1)** decide robot mass first — it's the gating variable; a ~10 kg build shrinks every requirement and lets uniform 27 Nm motors direct-drive all joints. **(2)** For best value, **DAMIAO** (reuses the arm's CAN-FD MIT stack verbatim — saves weeks). **(3)** For 15 kg, prefer a **knee linkage + uniform DM-J4340 / AK70-10** over expensive 50 Nm knee motors. **(4)** CubeMars if Western support/docs/QA are worth ~1.5–2×.

## Keyboard teleop + gait library (DONE)
`teleop.py` — drive the robot live with the keyboard, switch gaits, steer. `TeleopWalker(Walker)` subclasses the M3 controller (base `Walker.torques` untouched → M3/M4/M5 unaffected) and adds:
- **Gait library** (`GAITS`): walk/trot/pace/bound/gallop as (phase offsets, duty, period), switchable live.
- **Body-frame velocity + yaw-rate command** (the earlier controllers only did world `vx`). Body→world rotation by current yaw; command low-passed for smooth driving.
- **Turning**: baked into the Raibert foothold (hip velocity includes `ω×r`) and the body wrench (heading-independent roll/pitch via `ẑ_world×ẑ_body`, yaw-RATE tracking with an integrated heading reference).

**Controls:** `W/S` forward · `A/D` turn · `Q/E` strafe · `SPACE` stop · `1–5` gait.

**Verified (`teleop.py --check`):**
| gait | result |
|---|---|
| **walk** (crawl) | ✅ walks, 2.9° tilt |
| **trot** | ✅ walks, 2.3° tilt |
| pace | ❌ rolls over (laterally unstable) |
| bound | ❌ pitches over |
| gallop | ❌ falls (flight phase) |
| **turning** (trot, ωz=0.6) | ✅ heading +138°/4 s = commanded rate, no fall |

**Honest finding (M3 PD):** **walk + trot + full steering work**; **pace/bound/gallop fall** — dynamically harder (rolling/pitching/flight). The gait *machinery* is correct; the limit is the stance controller.

### MPC on the gait library (`MPCTeleopWalker`, `teleop.py --check-mpc` / `--mpc`)
Wired the gait library + turning + a flight-aware contact schedule into the M5 MPC (`MPCTeleopWalker(TeleopWalker)` overrides `stance_forces` with the QP; empty-stance → zero forces = flight).
- **walk 1.57 m, trot 1.87 m** — MPC handles them, *better* forward distance than the PD.
- **Turning in the MPC overshoots** (~0.86 vs 0.6 rad/s cmd via the advancing yaw reference). **M3 teleop turns cleanly** (138° = exact) — use `python teleop.py` for driving.
- **pace/bound/gallop still fall.** **Root cause found (key learning):** the MPC tracks a *level* body reference, which directly **fights bounding** (a pitching gait). Lowering the pitch weight `Q_pitch` 120→5 stops the falling (survives 6 s) but it drifts backward — i.e. *uncontrolled* bouncing, not locomotion. **Real bound/gallop need a gait-synchronized pitch (and roll) REFERENCE TRAJECTORY + tuning, not just a contact schedule** — a dedicated controller-design effort (this is why MIT Cheetah hand-designs bound references, and why RL is popular for these). The infrastructure (gait lib + flight + MPC) is in place for that work.

**Bottom line:** walk + trot + steering are solid (drive with `python teleop.py`); dynamic gaits (bound/gallop) remain an open controller-design problem, with the root cause now isolated.

## Learning-based locomotion — RL scaffold (DONE)
A learning alternative to the whole model-based stack: **one neural-net policy replaces estimator + MPC + WBC + gait scheduler**; the gait *emerges* from the reward, and domain randomization (the Track B idea, baked into training) gives sim-to-real. Gymnasium + Stable-Baselines3 PPO (torch on GPU, MuJoCo sim on CPU workers). legged_gym-style design.

**Files:** `rl_env.py` (the env — the real deliverable), `rl_train.py` (PPO), `rl_play.py` (viewer).

**CPU training — ran to 65.4M steps, now stopped** (no live process; relaunch to continue). Command: `nohup python3 rl_train.py --envs 16 --steps 50000000 > rl_train.log 2>&1 &` (20-core machine, ~1570 fps measured; the completed run was ~65.4M steps over ~11.6 h). Checkpoints every 200k → `rl_ckpt/` (**327 checkpoints, latest `go2_65400000_steps.zip`** — final `train/` block showed explained_variance 0.999 but action `std` still ~7.2, i.e. exploration hadn't tightened; `ep_rew_mean` isn't logged, so judge the gait by eye via `rl_play.py`, don't assume it walks). Monitor: `tail -f rl_train.log` / `tensorboard --logdir rl_logs`. Play the latest: `python rl_play.py rl_ckpt/go2_65400000_steps.zip rl_ckpt/go2_vecnormalize_65400000_steps.pkl`. Stop: `pkill -f rl_train.py`. Note: closing the laptop lid suspends training (default `HandleLidSwitch=suspend`) — keep lid open + plugged in.

**Env design (`QuadEnv`, 48-dim obs, 12-dim action, 50 Hz policy):**
- **action** = target joint-angle offsets from the nominal stance, realised by a fixed PD `tau=kp(q*−q)−kd·qd` — **the same impedance law as M1**, targets chosen by the net instead of IK.
- **observation** = only hardware-available signals: projected gravity (IMU), body ang-vel (gyro), body lin-vel (**= the M4 estimator on HW**), velocity command, joint pos/vel, last action. → sim-to-real-able.
- **reward** = track commanded `(vx,vy,yaw_rate)` + stay upright + smooth/efficient (penalize `vz`, roll/pitch rate, tilt, torque, action rate) + alive bonus; −5 on fall.
- **domain randomization** = friction, trunk payload (≤3 kg), random pushes — same robustness levers as Track B.

**Verified:** Gymnasium API check PASS; random rollout stable + finite obs; **smoke train 30k steps @ ~880 fps (4 CPU envs), no NaN**; policy saves/loads, acts deterministically, **survives a full 20 s episode and beats random** (return 1111 vs ~0.44/step). Pipeline is correct; the policy is undertrained (real training = millions of steps).

**Scale-up (the honest caveat):** CPU MuJoCo caps throughput (~900 fps). Research-speed training (thousands of envs, minutes-to-walk) needs **GPU sim**: MuJoCo **MJX** (menagerie ships `go2_mjx.xml`) + Brax/PPO, or **NVIDIA Isaac Lab / legged_gym**. The env design (obs/action/reward/DR) ports over unchanged — that's the part that matters. Run: `python rl_train.py --smoke` (verify) / `--steps N` (train); `python rl_play.py` (watch). Artifacts: `go2_policy.zip`, `go2_vecnorm.pkl` (from the smoke test — undertrained).

## MJX (GPU) port — done, but slow on this hardware (honest)
`rl_mjx.py` — the RL env re-expressed as pure JAX functions (Brax `PipelineEnv`, `backend="mjx"`) so MJX can simulate many robots at once on the GPU. Same design as `rl_env.py`; the `go2_mjx.xml` actuators are position-target PD already, so action→target maps straight through. `python rl_mjx.py --bench` / `--train`. Installed: jax 0.6.2 (cuda12), mujoco-mjx, brax 0.14.1.

**Benchmark (RTX 4070 Laptop, 8 GB):** MJX **0.14 M sim-steps/s** (flat from 1024→4096 envs), vs CPU single-core raw `mj_step` **44 k/s** → **only ~3×**. GPU itself is fine (4096³ matmul = 14.8 ms = 27 TFLOPS). **MJX doesn't parallelize here** — flat scaling = saturates immediately; per-env it's ~1000× slower than a CPU core.

**Why (locked):** MJX's contact solver is **memory-bandwidth-bound**, and the 8 GB mobile GPU starves it. This is the known weak spot of the JAX-MJX path for contact-rich models (the reason DeepMind is moving MJX to a **Warp** backend — note the `Failed to import warp` messages), amplified by laptop-GPU limits. **The port is correct and GPU-verified; the hardware doesn't deliver MJX's promised speedup.**

**Consequence:** on this machine GPU-MJX is not clearly better than parallel CPU (`rl_train.py` with 8–16 SB3 workers lands in the same ballpark). The big win needs a desktop/datacenter GPU or `mujoco_warp` — the *same env code* scales up there. Files kept for that.

## Hardware bring-up — real Go2 (STARTED, code written, UNTESTED ON HARDWARE)
The sim-to-real seam now exists in code. `go2_hw.py` + `deploy_go2.py` run the **full stack (M5 MPC + M4 estimator + gait) on a real Unitree Go2** with **zero change to the control math** — only sense/act swap from MuJoCo to the robot's `unitree_sdk2py` DDS interface. This realizes the "perception seam" the whole architecture was built around: `Go2Hardware.read()/send_torque()` are the exact I/O the sim does via `d.sensordata`/`d.ctrl`, so `StateEstimator → LegKin → Walker/MPCWalker → OSQP` in between is byte-for-byte the sim's.

**Note on the bring-up target.** This path targets a **real Unitree Go2 over its SDK**, *not* the from-scratch DAMIAO/CAN-FD robot in the locked decisions — a faster route to real-robot validation that reuses the menagerie Go2 the sim is already tuned on. The DAMIAO build remains the eventual custom-robot goal; the Go2 is the proving ground. (The control law is identical either way — `send_impedance()` sends `q_des,qd_des,kp,kd,tau_ff`, exactly the DAMIAO MIT-mode contract.)

**Three hard gates before any of this commands a motor (all in `go2_hw.py`'s safety header):**
1. **Low-level access.** `LowCmd` is native on the Go2 **EDU**, gated on the **Air** (needs a firmware unlock — see `GO2_AIR_LOWLEVEL_UNLOCK.md`). Without it, nothing works.
2. **Sport mode off.** `disable_sport_mode()` must release the built-in controller first, or it fights the commands → violent shaking.
3. **Verify the joint map.** `deploy_go2.py --check-map` wiggles one joint at a time on a hoist; confirm `SIM2SDK`/`SIGN`/`OFFSET` and IMU axes on *your* robot before commanding torque. A wrong sign at full torque can break the robot or hurt someone. Always start on a hoist/stand with the remote e-stop ready.

**Status:** written against the documented SDK API, exercised only via `--dry-run` (offline stub). Not yet run on a robot.

## Current files
- `single_leg.xml` — MJCF 3-DOF leg. `motor` actuators with `gear=1`, so `data.ctrl` is joint torque in Nm. **No joint damping** in the model on purpose — all damping lives in the controller's `kd`. Hip is on a **fixed mount** (single-leg test rig). Superseded by the Go2 model for M2+; kept as the IK reference.
- `leg_demo.py` — loads the single-leg model, runs IK + impedance control, traces a foot circle, opens `mujoco.viewer` in a real-time loop.
- `stand_balance.py` — M2. Loads Go2, runs the wrench→GRF→Jᵀ balance controller. `python stand_balance.py` (viewer + periodic shoves), `--still` (quiet stand, no perturbation), `--check` (headless metrics).
- `walk.py` — M3. Trot gait + Raibert foothold + swing/stance controller (`Walker` reuses M2's `Balancer`). `python walk.py` (viewer, trots forward), `--check` (headless metrics). **M4b refactor:** `torques(d,t,percept=None)` consumes a perception dict; `perceive()` builds it from ground truth by default, the closed loop injects an estimated one — so the controller never reads the sim directly.
- `estimator.py` — M4/M4b. `StateEstimator` (attitude Mahony filter + gyro-bias estimation + velocity/height KF) + `LegKin` (body-frame FK + gravity-comp from q). `python estimator.py` runs open-loop scoring (`run_check`) then **closed-loop control on the estimate** (`run_closed_loop`) at clean/realistic/heavy noise. **`python estimator.py --view`** opens the viewer and trots on the estimate live (`--view-noisy` for noisy IMU). `closed_loop_ctrl`/`setup_closed_loop` are shared by the headless and viewer paths. Reuses `Walker` for control + gait.
- `srbd_mpc.py` — M5 + full stack. SRBD convex MPC. `SRBDMPC` (builds+solves the OSQP QP), `composite_inertia`, `MPCWalker(Walker)` (overrides `stance_forces` with the MPC). `--selftest` (QP sanity), `--check` (MPC on truth), `--view`, **`--fullstack`** (MPC on the M4 estimate), `--fullstack-view`. Needs `pip install osqp scipy`.
- `robustness.py` — Track B. Injects control latency + actuator bandwidth lag + domain randomization, sweeps to find breaking points. `python robustness.py` (all), `--latency` / `--actuator` / `--random`.
- `hardware_spec.py` — Track C. Runs MPC trot across speeds + pushes, logs per-joint torque/speed/power envelope → motor spec + battery sizing. `python hardware_spec.py`.
- `go2_hw.py` — **Hardware Abstraction Layer (the sim-to-real seam in code).** `Go2Hardware`: `read()` → (acc, gyro, q, qd, contact, t) and `send_torque()`/`send_impedance()` against a real Unitree Go2 over `unitree_sdk2py` DDS — the exact I/O the sim does via `d.sensordata`/`d.qpos`/`d.ctrl`, so the estimator + controller in between run unchanged. Holds the **sim↔SDK joint map** (`SIM2SDK` permutation: sim order FL,FR,RL,RR vs SDK order FR,FL,RR,RL; per-joint `SIGN`/`OFFSET`), `disable_sport_mode()` (must release the high-level service before low-level cmds), `verify_joint_map()` (pre-flight wiggle test), and `damping()` safe-stop. **UNTESTED ON HARDWARE.** `--dry-run` stubs `read()`/`send_*` so the logic runs offline without the SDK or a robot.
- `deploy_go2.py` — **runs the full stack (M5 MPC + M4 estimator) on a real Go2.** The hardware twin of `estimator.run_closed_loop`: same `StateEstimator`/`LegKin`/`Walker`/`MPCWalker` and an identical `percept` dict, but all I/O goes through `Go2Hardware` instead of MuJoCo. `--check-map` (verify joint map FIRST) · `--stand` (M2 hold) · default Walker trot · `--mpc` (M5 trot) · `--dry-run` (exercise the loop offline). Aborts to motor damping on excess tilt/height error. **UNTESTED ON HARDWARE — read `go2_hw.py`'s safety header.**
- `GO2_AIR_LOWLEVEL_UNLOCK.md` — research note: how to get low-level (`LowCmd`) access on a Go2 **Air**. Low-level is native on the Go2 **EDU** but gated on the Air; without it `go2_hw.py`/`deploy_go2.py` cannot command torque. Covers the firmware fork and caveats.
- `teleop.py` — keyboard teleop + gait library + turning. `python teleop.py` (drive: WASD/QE/space/1-5, M3 controller), `--mpc` (drive with M5 MPC), `--check`/`--check-mpc` (headless gait tests). `TeleopWalker(Walker)` + `MPCTeleopWalker(TeleopWalker)`; base `Walker` untouched.
- `rl_env.py` / `rl_train.py` / `rl_play.py` — RL scaffold (Gymnasium env + SB3 PPO + viewer) for learning-based locomotion; a learning alternative to M1–M5. `pip install gymnasium stable-baselines3` (already present). **Gallop-ready:** `QuadEnv` carries a per-env adaptive **speed curriculum** (`max_speed` ramps 1.2→3.5 m/s on well-tracked episodes) + a **gait-emergence reward** (at high commanded speed the flat-body vz/wxy/orient penalties relax and an all-feet-airborne flight bonus turns on, so a gallop emerges; below V_TROT=1.5 the env is unchanged). A real gallop still needs GPU-scale training (~0.5–2B steps) — see `rl_mjx.py`.
- `rl_mjx.py` — GPU-parallel MJX port of the env + Brax PPO + throughput bench. Works but only ~3× CPU on this 8 GB laptop GPU (see MJX section); scales on a stronger GPU / Warp backend. **Mirrors the gallop curriculum + reward** from `rl_env.py`, re-expressed functionally: the curriculum state lives in `state.info` (survives Brax's auto-reset, verified against the wrappers) and is graded in-step via `jnp.where`; flight = foot-geom z-height > `FOOT_AIR_H` (MJX has no contact list). `run_train` logs `max_speed`/`gallop_frac` so a cloud run shows the curriculum climbing, and **checkpoints a playable+resumable pickle every eval** to `go2_mjx_ckpt/latest.pkl` (CLI: `python rl_mjx.py --train --steps N [--evals N] [--envs N] [--resume]`; `--resume` warm-starts from `latest.pkl` after a spot eviction). **This is the env to launch on a rented GPU for a real gallop** (budget ~300M–1B steps). GPU-verified: curriculum ramps up/down, reward finite, vmap+scan path clean; checkpoint pickle (3-tuple) verified playable by `rl_mjx_play.py`.
- `LEARNING_RESOURCES.md` — curated deep-dive resources (courses, reference code, papers) for quadruped locomotion control, mapped to this project's milestones.
- `CLOUD_GPU_RUNBOOK.md` — turnkey guide to train the gallop on a rented GPU (rent 4090/A100 → bundle code → `rl_mjx.py --train` with a 300M–1B step budget → pull `go2_mjx_policy.pkl` back). The CPU box is ~100× too slow; this is the path to an actual gallop.
- `rl_mjx_play.py` — watch a Brax/MJX-trained policy (`go2_mjx_policy.pkl`) in the MuJoCo viewer. Rebuilds the Brax PPO inference fn exactly as `rl_mjx.run_train` (default `make_ppo_networks` + obs normalization) and rolls it out on a CPU MuJoCo model — **runs on the laptop, no GPU**, since `rl_play.py` can't load a Brax policy. `python rl_mjx_play.py [policy.pkl] [--vx 3.0] [--vy] [--wz] [--headless]`; default command is gallop-speed 3 m/s, resets on fall.
- `mujoco_menagerie/unitree_go2/` — sparse checkout of the Go2 model. `scene.xml` = robot + floor; `scene_sensors.xml` = + IMU sensors (used by M4).

Run: `python leg_demo.py` / `python stand_balance.py` / `python walk.py` / `python estimator.py` / `python srbd_mpc.py --check` (needs `pip install mujoco numpy scipy osqp`; tested on mujoco 3.9.0).

## Roadmap
- [x] **M1 — Single leg in sim:** torque control + closed-form IK.
- [x] **M2 — Stand & balance:** Go2 on a floating base; wrench→GRF→Jᵀ controller holds height + orientation, survives an 18 N·s shove. Floating base + force distribution introduced here.
- [x] **M3 — First walk:** trot gait + Raibert foothold; trots 1.8 m at 0.24 m/s, 0.9° tilt, no fall. Gait clock + swing trajectory + velocity-regulated body introduced here.
- [x] **M4 — State estimation + closed loop:** Mahony attitude filter + gyro-bias estimation + contact-aided velocity/height KF reconstruct body state from IMU+encoders+contact (tracks truth to 3° / 0.12 m/s / 19 mm). **M4b:** walk runs on the estimate (no ground truth) — trots 2 m under realistic IMU noise, ~7° tilt.
- [x] **M5 — Dynamic locomotion (END GOAL):** SRBD convex MPC (OSQP, 0.3 s horizon, friction cones) replaces the static force distribution. Trots at 0.33 m/s and **tracks commanded velocity** across 0.2–0.5 m/s where the M3 heuristic undershot. Model-based dynamic locomotion achieved in sim. ✅
- [~] **Hardware bring-up** (STARTED): sim-to-real seam written (`go2_hw.py`/`deploy_go2.py`) — full stack runs on a real **Go2 over unitree_sdk2 DDS**, control math unchanged. **Untested on hardware**; blocked on low-level access (Go2 Air unlock) + on-robot joint-map verification. DAMIAO/CAN-FD remains the eventual custom-robot path; ROS 2 enters as the high-level command layer. Sim sizing done: knee ~27 Nm peak.
- [ ] **Optional sim polish:** combine M5 MPC + M4 estimator (full hardware-faithful stack); time-varying horizon footholds; faster gaits (bound/gallop); rough terrain.

## TODOs / next up
**All five sim milestones (M1–M5) are DONE.** The model-based dynamic-locomotion stack is complete in sim: leg IK+impedance → floating-base force control → trot → state estimation/closed loop → convex MPC. Next directions:
- **`python srbd_mpc.py --view`** to watch the MPC trot; `--check` for metrics, `--selftest` for the QP sanity check.
- **Full-stack integration (sim): DONE** — `srbd_mpc.py --fullstack` runs the M5 MPC on the M4 estimate (0.29 m/s, 4.4° tilt clean; wobbly but upright under noise). The complete hardware-faithful controller.
- **Track B robustness: DONE** — `robustness.py`. Latency tolerance ~20 ms and actuator bandwidth ≥4 Hz are trivially met by DAMIAO/CAN-FD; the real limit is model error (83% survival under aggressive randomization; payload+low-friction is the weak axis).
- **Track C: DONE** — `hardware_spec.py`. Knee dominates (32 Nm peak / 121 rpm / 365 W); ~130 Wh battery for 30 min. Motor options researched (DAMIAO J4340 27 Nm ~$180, CubeMars AK10-9 53 Nm ~$450). Gating decision: **robot mass** (lighter → cheaper uniform motors). Knee fork: linkage+uniform vs direct-drive 50 Nm.
- **Hardware bring-up: STARTED** — `go2_hw.py`/`deploy_go2.py` put the full stack on a real Go2 over the Unitree SDK (control math unchanged via the perception seam). **Next concrete steps:** (1) get low-level access (`GO2_AIR_LOWLEVEL_UNLOCK.md` if it's an Air); (2) `deploy_go2.py --dry-run` to sanity-check the loop offline; (3) on a hoist, `--check-map` to verify `SIM2SDK`/`SIGN`/`OFFSET`/IMU axes; (4) `--stand`, then `--mpc`. The eventual custom-robot path is still DAMIAO/CAN-FD: fix dimensions/mass → scale gait torques (knee ~27 Nm peak on 15 kg Go2) → pick DAMIAO model → reuse the arm's CAN stack → ROS 2 high-level layer. Robustness requirements already known (latency <20 ms, bandwidth ≥4 Hz — both easy).
- **Optional sim polish:** MPC time-varying horizon footholds; faster gaits (bound/gallop) by changing `PHASE`/`DUTY`; rough terrain; turning (yaw-rate command).

## MuJoCo conventions used
- `motor` actuators, `gear=1` → `data.ctrl` is joint torque (Nm).
- `data.qfrc_bias` = gravity + Coriolis bias → use as feedforward / `tau_ff`.
- Read foot position via a named `site` + `mujoco.mj_forward` → `data.site_xpos`.
- Real-time loop: `mujoco.viewer.launch_passive`, pace each step to `model.opt.timestep`.

## Reference platforms
MIT Mini Cheetah (actuator class + control approach), Unitree Go-class (sim models to borrow from), convex-MPC locomotion literature.
