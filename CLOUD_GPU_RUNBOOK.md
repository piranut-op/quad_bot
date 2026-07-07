# Cloud-GPU Runbook — train the gallop on a rented GPU

Turnkey path from "rent a box" to "trained gallop policy on my laptop." The MJX env
(`rl_mjx.py`) already carries the gallop curriculum + reward; this just runs it where the
GPU can actually parallelize it. **The CPU box at home is ~100× too slow for the ~0.5–2B
steps a gallop needs (~1–2 weeks); a desktop/datacenter GPU does it in well under an hour
of compute for a few dollars.**

## TL;DR / budget

| | pick | rate (≈ June 2026) | gallop run | total |
|---|---|---|---|---|
| **Value** | spot/community **RTX 4090** (24 GB) | ~$0.20–0.50/hr | ~300M–1B steps | **~$2–10** |
| Faster | **A100 80 GB** (spot) | ~$0.7–1.5/hr | same | ~$5–20 |
| Overkill | H100 | ~$2.5/hr | same | — |

4096 MJX envs already fit in 8 GB (proven on the laptop), so a 24 GB 4090 has plenty of
headroom — it's the value choice. Providers: **RunPod**, **Vast.ai** (cheapest), Lambda.
Use **spot** — RL checkpoints/evals tolerate interruptions.

> Throughput note: the laptop 4070 was memory-bandwidth-starved at 0.14 M steps/s. A
> desktop 4090 / A100 should hit **~0.5–2 M+ steps/s**, so 1B steps ≈ 10–55 min of GPU time.

---

## 0. Bundle the code (on the laptop — does not touch training)

Only these files are needed (the MJX env is self-contained; `rl_env.py` etc. are not required):

```bash
cd /home/piranut/quad_bot
tar czf gallop_bundle.tgz \
  rl_mjx.py \
  mujoco_menagerie/unitree_go2/scene_mjx.xml \
  mujoco_menagerie/unitree_go2/go2_mjx.xml \
  mujoco_menagerie/unitree_go2/assets
ls -lh gallop_bundle.tgz          # ~4.5 MB compressed (28 MB of meshes)
```

## 1. Rent the GPU

On **RunPod**: New Pod → GPU **RTX 4090** (or A100 80 GB) → Community/Spot → a **CUDA 12.x**
base image (e.g. "RunPod PyTorch 2.4, CUDA 12.4"). Enable SSH. Note the pod's **IP + SSH port**.
(**Vast.ai**: rent a 4090 instance with a `cuda:12.4` image; grab its ssh host/port.)

You only need the NVIDIA driver from the image — the JAX CUDA libs come via pip in step 3.

## 2. Upload the bundle

```bash
# from the laptop  (RunPod/Vast give you the exact host+port)
scp -P <PORT> gallop_bundle.tgz root@<IP>:/workspace/
ssh -p <PORT> root@<IP>
# now on the box:
cd /workspace && tar xzf gallop_bundle.tgz && ls
```
(Alternative: use the provider's web file-upload, or `runpodctl send`/`receive`.)

## 3. Install the JAX stack (on the box) — pin to match local, avoid API drift

```bash
pip install "jax[cuda12]==0.6.2" mujoco==3.10.0 mujoco-mjx brax==0.14.1
python -c "import jax; print(jax.devices())"     # must show a CudaDevice, not CPU
```
If `jax.devices()` shows CPU, the CUDA wheel didn't match the driver — `pip install -U "jax[cuda12]"`.

## 4. Sanity-check the GPU before paying for a long run (~1 min)

```bash
cd /workspace
python rl_mjx.py --bench
```
Expect **»0.14 M sim-steps/s** (likely 0.5–2 M+). If it's not far above the laptop number,
something's wrong (CPU fallback / tiny GPU) — fix before launching the real run.

## 5. Train the gallop

Run inside **tmux** so it survives SSH disconnects, and bump the step budget (the default
60M only yields a trot; a gallop needs the curriculum to climb to ~3 m/s):

```bash
tmux new -s gallop
cd /workspace
python rl_mjx.py --train --steps 500000000 2>&1 | tee gallop.log
#   detach: Ctrl-b then d   |   reattach: tmux attach -t gallop
#   flags: --steps N (budget) · --evals N (checkpoint count, default 25) · --envs N · --resume
```

**Checkpointing is built in (spot-eviction safe).** Every eval it writes a playable +
resumable pickle to `go2_mjx_ckpt/` (`go2_<step>.pkl` and an overwritten `latest.pkl`). If the
box is evicted, **relaunch the same command with `--resume`** to warm-start from `latest.pkl`:
```bash
python rl_mjx.py --train --steps 500000000 --resume 2>&1 | tee -a gallop.log
```

**What to watch** (the progress line prints the curriculum):
```
step  120,000,000  reward  18.42  max_speed 2.75  gallop_frac 0.71  (412s)
    ckpt @ 120,000,000 steps -> go2_mjx_ckpt/latest.pkl
```
- `max_speed` climbing toward **3.0–3.5** = the curriculum is ramping the command into the gallop band.
- `gallop_frac` rising = episodes are spending time in the gallop regime.
- If `max_speed` stalls near ~1.5 and `reward` plateaus, it's stuck in trot — raise the budget,
  or tune (lower `CURR_UP_THRESH`, raise `W_FLIGHT`) and relaunch.

Saves `go2_mjx_policy.pkl` on completion (same format as the checkpoints).

## 6. Pull the policy back to the laptop

```bash
# from the laptop — grab the final policy, or the latest checkpoint anytime mid-run
scp -P <PORT> root@<IP>:/workspace/go2_mjx_policy.pkl .
scp -P <PORT> root@<IP>:/workspace/go2_mjx_ckpt/latest.pkl go2_mjx_policy.pkl   # in-progress peek
```

## 7. **Shut the pod down** (you're billed while it exists)

Stop/terminate the pod in the dashboard once the policy is retrieved. A forgotten spot box
is the only way this gets expensive.

---

## Appendix A — see your gallop (`rl_mjx_play.py`)

`rl_play.py` plays the **SB3/CPU** policy, not the **Brax** policy — different format — so it
can't load `go2_mjx_policy.pkl`. Use **`rl_mjx_play.py`** instead (in this repo, verified): it
rebuilds the Brax PPO inference fn exactly as `run_train` did, then rolls the policy out on a
CPU MuJoCo model rendered with `mujoco.viewer`. **Runs on the laptop, no GPU needed** — so
after step 6:

```bash
python rl_mjx_play.py go2_mjx_policy.pkl              # watch it gallop (default cmd vx=3.0 m/s)
python rl_mjx_play.py go2_mjx_policy.pkl --vx 2.0     # slower; --vy / --wz to strafe / turn
python rl_mjx_play.py go2_mjx_policy.pkl --headless   # no window: roll out + print travel/speed
```
It resets the robot to home if it falls, so you can keep watching. Default command is a
gallop-speed 3 m/s forward — drop `--vx` to compare gaits across speeds.

## Appendix B — multi-day / unattended

- **Checkpointing:** built in — `--evals N` controls how often `go2_mjx_ckpt/latest.pkl` is written
  (default 25 ⇒ every ~4% of the run). On eviction, relaunch with `--resume`. Raise `--evals` for
  finer recovery granularity on a long run (eval overhead is tiny).
- **Bigger sweeps:** `--envs 8192` on a 24 GB+ card for more throughput; the env code is unchanged.
- **Cost guardrail:** prefer spot + a step budget you can afford; one A100-hour ≈ the whole gallop.

## Appendix C — gotchas

- **CPU fallback** (`jax.devices()` → CPU): wrong CUDA wheel vs driver; reinstall `jax[cuda12]`.
- **OOM at high `num_envs`:** lower `num_envs`, or `export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`.
- **`Failed to import warp`:** harmless (optional MJX-Warp backend), same message as locally.
- **Version drift:** if Brax errors on `ppo.train` kwargs, you're not on `brax==0.14.1` — pin it.
