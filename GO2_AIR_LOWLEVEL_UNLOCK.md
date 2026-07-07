# Unitree Go2 **Air** — Low-Level Access Unlock

> Research notes (current as of **June 2026**) on enabling low-level / SDK control on a Go2 **Air**, for the hardware bring-up phase of this project. Unofficial; voids warranty; brick risk on the worst path. Verify steps against the RoboVerse wiki before flashing anything.

## TL;DR
- **Yes, the Air is unlockable.** The gate is **which firmware your unit is on** — that decides whether it's an easy WiFi jailbreak or a risky USB rootFS flash.
- **First action:** check the firmware version in the Unitree app and **do NOT let it auto-update.** Each update closes exploits and bumps the MCU to block downgrades.

## What "low-level access" actually is on the Go2
- The Air ships with only the high-level **"sport mode"** API.
- **Low-level access = enabling "secondary development"**, which unlocks the **DDS middleware** → full `unitree_sdk2` low-level interface: per-joint `(q_des, qd_des, kp, kd, tau_ff)` torque control.
- This is the EDU model's headline feature; the Air/Pro have it **locked in software**.
- It maps **directly onto this project's control law** (the MIT-mode impedance law in `CLAUDE.md`: `tau = kp*(q_des−q) + kd*(qd_des−qd) + tau_ff`).
- **Bonus:** the unlock also removes the Air's artificial **speed/torque throttle** — the Air uses the **same motors** as the Pro/EDU, just software-limited in the `legged_sport` service.
- Net: unlocking an Air ≈ making it behave like an **EDU** for SDK purposes.

## Two-step process (only step 1 is firmware-sensitive)
1. **Get root** (the jailbreak) — the hard, firmware-gated step.
2. **Enable secondary dev** — run [`legion1581/go2_firmware_tools`](https://github.com/legion1581/go2_firmware_tools); installs a "custom package" that patches Unitree's binaries to flip on the DDS unlock.
   - Branch **`1.1.x` supports firmware 1.1.1 – 1.1.15 (latest)**; a separate branch covers **1.0.24 – 1.0.25**.
   - So once rooted, the enable step is well-supported all the way up to current firmware. **The whole game is step 1.**
   - Procedure (after you have a root SSH shell):
     ```bash
     mkdir -p /unitree/dev
     git clone https://github.com/legion1581/go2_firmware_tools && cd go2_firmware_tools
     git checkout 1.1.x
     chmod +x install.sh && ./install.sh     # robot must be in STA mode for internet access
     ```

## The fork — by firmware version

| Your firmware | Root method | Difficulty |
|---|---|---|
| **1.0.19 – 1.1.7** | **FreeBOT** jailbreak (RoboVerse) — WiFi only, no opening the robot. Find the robot IP, then SSH in. | ✅ Easiest |
| **1.1.8 – 1.1.11** | DDS RCE (**CVE-2026-27509**) or Android-app DB injection (**CVE-2026-27510**) → root | ⚠️ Works, but it's literally exploit-dev |
| **1.1.13 – 1.1.15 (latest)** | Software jailbreaks **patched** (1.1.13 closed both CVEs). Fallback: **custom rootFS over USB-C Loader Mode with `rkdeveloptool`** (creds `root:theroboverse`) | ❌ Hardest — **SecureBoot** on newer units blocks image replacement; brick risk |

**Corrected firmware bands (earlier notes were off):**
- **FreeBOT is confirmed only ≤ 1.1.7**, and Unitree **patched it in 1.1.8** (Oct 2025, plus updated iOS/Android apps). The easy WiFi path *ends at 1.1.7*, not 1.1.11.
- The analyzed predecessor **"PawRoot"** used a WebRTC `push_static_file` bug (overwrite `test_success.sh` → `bash_runner` resets the root password + enables SSH); that interface was **removed in 1.1.2**, so PawRoot's vector dies earlier than FreeBOT's.
- **The RCE band is 1.1.8 – 1.1.11**, both CVEs **patched in 1.1.13**.
- **1.1.1** was the first firmware to block the easy enable path and **bump the MCU to prevent downgrades.** Each update since closes more.

### The two RCEs (the 1.1.8 – 1.1.11 fallback)
- **CVE-2026-27509 — unauthenticated DDS RCE.** Topic `rt/api/programming_actuator/request`; an `api_id=1002` message writes attacker Python to disk, bound to a physical controller button, run as **root** with no permission check. Affected **V1.1.7/1.1.8/1.1.9/1.1.11** (writeup flags this one **EDU-only**). Patched **V1.1.13**.
- **CVE-2026-27510 — Android-app DB tamper.** Edit the `pyCode` field of the `dog_programme` table in `…/com.unitree.doggo2/databases/unitree_go2.db` on a **rooted Android** running the Unitree app; the same `actuator_manager` runs it as **root**. Affected **V1.1.7 – V1.1.11**. Patched **V1.1.13**.
- **Both require pressing a physical controller button to trigger.** For an **Air** (27509 is flagged EDU-only), **27510** is the more applicable route in this band — but it needs a rooted Android phone.

## How step-1 root actually works (mechanism)

**The foundation — why root is reachable at all.** The Go2's main computer is a **Rockchip RK3588S** running Linux, and **Unitree's services run as `root` with no privilege separation and no auth on the internal control planes.** Two networks: **`eth0` internal `192.168.123.x`** (robot = `.161`, where the DDS services live) and **`wlan0` external `192.168.1.x`** (app-facing, plus a **WebRTC** signaling channel on **port 9991**). Inter-process comms use **Eclipse CycloneDDS 0.10.2 on DDS domain 0 with DDS-Security disabled** — so any device that joins domain 0 is a fully trusted participant. Every path below is "talk to a root service over an unauthenticated local channel → make it write a file you control or run code you supply."

### Path A — FreeBOT / PawRoot (WebRTC `push_static_file`, ≤ 1.1.7)
Abuses the **`bashrunner`** service (runs as root) via the unauthenticated WebRTC channel:
1. Open a **WebRTC DataChannel** to the robot on **:9991** (no auth).
2. Send `type="req"`, `topic="rt/api/bashrunner/request"` → `bashrunner` runs `get_whole_packet_version.sh` (firmware compatibility probe).
3. **The bug:** send `type="rtc_inner_req"`, `req_type="push_static_file"` — an arbitrary file-write primitive — to **overwrite `/unitree/module/bashrunner/data/test_success.sh`** with your script.
4. Re-trigger `bashrunner` → it runs the replaced `test_success.sh` **as root**, which **resets the root password** and edits **`/etc/ssh/sshd_config`** (`PermitRootLogin`) to allow root SSH.
5. **Reboot → SSH in as root.** The exploit then restores the original files to cover tracks.

Root falls out because `bashrunner` is root, so anything it runs is root. Killed by removing `push_static_file` (1.1.2); FreeBOT's variant works to 1.1.7, patched at **1.1.8**.

### Path B — CVE-2026-27509 DDS RCE (1.1.8 – 1.1.11)
Abuses **`actuator_manager.py`** (root, started at boot), which subscribes to **`rt/api/programming_actuator/request`** — the "upload a program and bind it to a controller button" feature:
1. **Join the DDS bus:** from `wlan0`, route to `192.168.123.0/24` (or set CycloneDDS peer = `192.168.123.161`) and join **domain 0** (no auth → trusted).
2. **Publish** a `Request_` with `RequestHeader.api_id = 1002` (routing is by `api_id` only, no permission check). Payload:
   ```json
   { "program_content": {"chunk_index":1,"total_chunk_num":1,"chunk_content":"<your python>"},
     "program_uuid": "revshell", "bind_hotkey": "R1+Y" }
   ```
3. `actuator_manager` → `hotkey_manager.add_program_cache()` → `update_hotkey_list()` **writes your Python to `/unitree/etc/programming/revshell.py`** and records the binding in `hotkey_list.txt` (**survives reboot**).
4. **Press the bound button (R1+Y):** controller publishes on `rt/wirelesscontroller` → `process_btn_type()` → looks up `"revshell"` → **`subprocess.Popen(['python3','revshell.py'])`**, inheriting **root**.
5. Your payload (reverse shell) **calls back as root.**

Root falls out from unauthenticated DDS + authorization-free `api_id` routing + unvalidated root execution of your Python. **Catch:** needs a **physical button press**, and 27509 is flagged **EDU-only**.

**CVE-2026-27510** is the *same execution sink* with a different injection: on a **rooted Android phone**, edit the **`pyCode`** field of the `dog_programme` table in `…/com.unitree.doggo2/databases/unitree_go2.db`; the app syncs the "program" to the robot and the same root service runs it on button press. This is the **Air-applicable** route in this band.

### Path C — USB Loader Mode / U-Boot reflash (≤ 1.1.1)
Goes *under* Linux, at the RK3588S bootloader:
1. **Enter USB Loader Mode:** USB-C connected while holding the **rightmost of the three left-side buttons** at power-on (also disables motor init).
2. With **`rkdeveloptool`**: back up stock U-Boot, then flash a **patched U-Boot that lifts the 32 MB firmware-read cap** (stock pads reads past 32 MB with `0xCC`).
3. Reboot into Loader Mode → all partitions readable/writable → full compromise, persistent backdoor.

**Why it's the hardest / often impossible now:** newer units enable **SecureBoot**, which cryptographically verifies bootloader + kernel signatures, so a patched U-Boot fails verification and the vector is blocked. Combined with the **MCU downgrade lock** (since 1.1.1), a unit shipped on 1.1.13+ has no easy way back.

### Unifying picture
| Path | Channel | Root service abused | Primitive | Firmware |
|---|---|---|---|---|
| **A** FreeBOT/PawRoot | WebRTC :9991 | `bashrunner` | arbitrary file write → overwrite a root-run script | ≤ 1.1.7 |
| **B** CVE-27509/27510 | DDS domain 0 / app DB | `actuator_manager` | upload Python → root runs it on a button press | 1.1.8 – 1.1.11 |
| **C** USB U-Boot | USB-C Loader Mode | bootloader | reflash U-Boot, lift read cap | ≤ 1.1.1 (SecureBoot blocks newer) |

A and B are the same idea — a **root service taking unauthenticated local input** and turning it into file-write or code-exec — which is why both end in a root SSH shell with no disassembly. Once you have that shell (any path), **step 2** (`go2_firmware_tools`) flips the DDS unlock and `deploy_go2.py` can publish to `rt/lowcmd`.

## #1 action before anything else
- **Check the firmware version** in the Unitree app.
- **Do NOT auto-update.** If you're on ≤ 1.1.7, **jailbreak first** with FreeBOT — once it updates to **1.1.8+** you lose the easy WiFi path, and past 1.1.1 the **MCU lock prevents downgrading** back to an exploitable build.

## Problems map — what actually makes each path hard
The honest obstacles, not a recipe. The one problem above all others is **the firmware window:** every path is really "which bug is still open on my exact build," and once you update you usually can't go back (MCU lock). Your first problem is timing, not technique.

- **Path A — FreeBOT (≤ 1.1.7), low stakes.** Problems are about *correctness*, not catastrophe. (1) Is the vector still open on your build? A single auto-update closes it. (2) Get onto the robot's net correctly (`192.168.123.x`) — the #1 practical snag, and you can lock yourself out by fumbling the WiFi config you're exploiting. (3) Execution vs. persistence — turning code-exec into a durable root shell (enable SSH, drop a key) is a deliberate second step, or access evaporates on reboot. No flashing → low brick risk, reversible.
- **Path B — RCEs (1.1.8 – 1.1.11), medium stakes; it's real exploit-dev.** (1) You must speak DDS correctly (right middleware, domain ID, interface, QoS, exact topic/message) — a mismatch fails *silently* and is hard to debug. (2) The payload only fires when the mapped controller button is pressed — you must understand that trigger. (3) CVE-27510 is a *different* skillset (physical access to a rooted Android phone + editing app internals). (4) These are genuine RCEs — anyone on a reachable Go2 on that firmware can do it, which is the argument for isolating the robot's network while you work.
- **Both paths, after root (the part people forget):** (1) **Root ≠ unlocked** — you still must run `go2_firmware_tools`; wrong branch / partial install is its own failure mode. (2) **No safety net once unlocked** — low-level strips the high-level supervisor *and* the torque/speed throttle, so a bad command is full torque instantly (hence hoist-mounted, `--check-map`, tiny-gain bring-up in `deploy_go2.py`). (3) **Supply-chain trust** — you're running a third party's root binaries on a device with camera/mic/LIDAR. (4) **Irreversibility** — the MCU lock means some mistakes aren't undoable. (5) **Sim-to-real mapping** — joint order/sign conventions between the M1–M5 sim and the real Go2 are silent correctness bugs that look like control instability (`go2_hw.SIM2SDK`/`SIGN`/`OFFSET`, verified by `--check-map`).

Net: Path A is about getting details right (low stakes); Path B is about understanding the robot's DDS + programming internals (medium stakes, literally exploit-dev). On both, the hard part isn't getting in — it's everything after: persistence, trust, irreversibility, and not letting a now-unsupervised 15 kg machine hurt itself.

## Why this matters for the project
With low-level enabled you can connect your own PC over the robot's DDS network and send the per-joint `(q_des, qd_des, kp, kd, tau_ff)` commands the M1–M5 stack already produces — the sim-to-real low-level bridge described in `CLAUDE.md` ("stop computing `tau` yourself, hand the identical numbers to the motor"), realized by `go2_hw.send_impedance()`. The Go2 uses Unitree's own motors (not DAMIAO), but the low-level command structure is the same MIT-mode interface.

## Sources
- [go2_firmware_tools (legion1581) — supported FW 1.1.1–1.1.15, AIR/PRO/EDU](https://github.com/legion1581/go2_firmware_tools) · [1.1.x README](https://github.com/legion1581/go2_firmware_tools/blob/1.1.x/README.md)
- [Boschko — Go2 RCEs CVE-2026-27509 / CVE-2026-27510 (root; patched in 1.1.13)](https://boschko.ca/unitree-go2-rce/)
- [FreeBOT Jailbreak (Go2 & G1)](https://theroboverse.com/freebot-jailbreak-go2-g1/) · [RoboVerse Secondary Development wiki](https://wiki.theroboverse.com/en/firmware/secondary_development) · [RoboVerse FAQ](https://wiki.theroboverse.com/en/faq)
- [Technologie Hub Wien — Go2 jailbreak writeup](https://technologiehub.at/project-updates/unitree-go2-robot-jailbreak/) · [DARKNAVY — The Jailbroken Unitree Robot Dog](https://www.darknavy.org/darknavy_insight/the_jailbroken_unitree_robot_dog/)
