# Quadruped Locomotion & Control — Learning Resources

Curated for this project's two paths: the **model-based** stack (IK + impedance → force
control → trot → state estimation → convex MPC, i.e. the **MIT Cheetah lineage**) and the
**learning-based** (RL) scaffold it also explores. Each section lists the best resource first.

---

## If you only pick three
1. **[MIT Underactuated Robotics](https://underactuated.csail.mit.edu/)** — go deep on the theory you're applying.
2. **[A1-QP-MPC-Controller](https://github.com/ShuoYangRobotics/A1-QP-MPC-Controller)** — study the C++ of the convex MPC you built (`srbd_mpc.py`).
3. **[legged_control](https://github.com/qiayuanl/legged_control)** — the deployable ROS stack; your blueprint for hardware bring-up.

They map 1:1 onto where the project is and where it's going:
theory you're applying → reference code for your MPC → deployable stack for hardware.

---

## 1. Course — theory (work through this)
- **[MIT Underactuated Robotics (Russ Tedrake)](https://underactuated.csail.mit.edu/)** — free notes + YouTube + runnable Drake code. The graduate course for dynamic legged control: trajectory optimization, LQR, MPC, contact dynamics.
- **[MIT Robotic Manipulation (Tedrake)](https://manipulation.csail.mit.edu/)** — companion course.

## 2. Read real implementations — code (fastest way to level up)
- **[ShuoYangRobotics/A1-QP-MPC-Controller](https://github.com/ShuoYangRobotics/A1-QP-MPC-Controller)** — clean, readable reimplementation of MIT Cheetah-3 convex MPC on the Unitree A1. The C++ version of `srbd_mpc.py`. **Start here.**
- **[qiayuanl/legged_control](https://github.com/qiayuanl/legged_control)** — NMPC + WBC + state estimation + **sim2real** on ROS, built on OCS2. Most relevant repo to the hardware phase; reference architecture for "ROS at hardware." Deploys on A1 in hours.
- **[mit-biomimetics/Cheetah-Software](https://github.com/mit-biomimetics/Cheetah-Software)** — the actual MIT Mini-Cheetah control code. Source of the convex MPC + WBC approach. Dense but canonical.
- **[OCS2 (ETH)](https://github.com/leggedrobotics/ocs2)** — optimal-control library many legged stacks build on (SLQ/DDP, MPC, auto-diff dynamics via Pinocchio). For when you outgrow hand-rolled QPs.

## 3. Canonical papers (this exact stack, in build order)
- **Di Carlo et al. 2018** — *Dynamic Locomotion in the MIT Cheetah 3 Through Convex MPC* — the M5 paper.
- **Bledt et al. 2018** — *MIT Cheetah 3: Design and Control of a Robust, Dynamic Quadruped* — ties MPC + WBC + gait together.
- **Kim et al. 2019** — *Highly Dynamic Quadruped Locomotion via Whole-Body Impulse Control and MPC (WBIC)* — the WBC layer to add next.
- **Bloesch et al.** — *State Estimation for Legged Robots* — the contact-aided KF behind M4.
- **Raibert** — *Legged Robots That Balance* (book) — the foothold heuristic behind M3.
- Find on **[arXiv cs.RO](https://arxiv.org/list/cs.RO/recent)** + Google Scholar.

## 4. The other branch — learning-based (RL) locomotion
Parallel track; robust over terrain, sim-to-real via domain randomization (cf. Track B).
- **[ETH RSL (Marco Hutter)](https://rsl.ethz.ch/)** — leaders in learned locomotion (ANYmal).
- **[leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym)** + `rsl_rl` — standard "train a walking policy in minutes" framework (Isaac Gym/Sim).
- **[Improbable-AI/walk-these-ways](https://github.com/Improbable-AI/walk-these-ways)** — exceptionally documented RL sim-to-real on a Unitree Go1.
- Survey — *Learning-based legged locomotion: state of the art* (arXiv 2406.01152).

## 5. Foundations & reference
- **[Modern Robotics (Lynch & Park)](https://modernrobotics.org/)** — free book + videos; kinematics/dynamics bedrock.
- **Labs to follow:** MIT Biomimetics (Sangbae Kim), ETH RSL, CMU RoboMechanics (Aaron Johnson) + Robotic Exploration Lab (Zac Manchester), IIT (Claudio Semini).
- **Communities:** [ROS Discourse](https://discourse.ros.org/), arXiv cs.RO, GitHub `topics/quadruped`.

## 6. Reinforcement learning — from scratch (for the RL scaffold)
Start here if RL is new; this is the theory behind `rl_env.py` / `rl_train.py`.
- **[OpenAI Spinning Up](https://spinningup.openai.com/)** — *the* practical intro to deep RL (concepts + clean code + key papers). **Start here.**
- **[Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course)** — free, hands-on, modern (PPO, SB3, environments); finishes what Spinning Up starts.
- **[Sutton & Barto — *Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book.html)** — the canonical (free) textbook; the fundamentals.
- **David Silver's RL Course** (DeepMind × UCL, on YouTube) — the classic lecture series.

### PPO specifically (the algorithm this project uses)
- **[Schulman et al. 2017 — Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)** — the paper.
- **[The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)** — why PPO works in practice; invaluable when debugging training.
- **[CleanRL](https://github.com/vwxyzjn/cleanrl)** — single-file, readable RL implementations (PPO included) — read this to *understand* what SB3 does for you.

## 7. The exact tools this project's RL uses (docs)
- **[Gymnasium](https://gymnasium.farama.org/)** — the env API (`rl_env.py` implements it).
- **[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)** — the PPO trainer (`rl_train.py`).
- **[MuJoCo docs](https://mujoco.readthedocs.io/)** + **[MJX](https://mujoco.readthedocs.io/en/stable/mjx.html)** — the simulator + its GPU/JAX version (`rl_mjx.py`).
- **[Brax](https://github.com/google/brax)** + **[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)** — JAX RL envs/trainers + DeepMind's polished MJX locomotion suite (the scale-up path).
- **[legged_gym](https://github.com/leggedrobotics/legged_gym) + [rsl_rl](https://github.com/leggedrobotics/rsl_rl)** — the field-standard massively-parallel locomotion RL (Isaac).

## 8. Staying current — papers & news ("what's new")
- **[Papers with Code](https://paperswithcode.com/)** — papers + their code + leaderboards; search "legged locomotion".
- **[arXiv cs.RO](https://arxiv.org/list/cs.RO/recent)** (robotics) & **[cs.LG](https://arxiv.org/list/cs.LG/recent)** (learning) — the source; skim weekly.
- **Conferences (the real frontier):** **CoRL** (learning + robots), **RSS**, **ICRA**, **IROS** — their proceedings are where legged-robot advances land first.
- **Video/newsletter:** *Two Minute Papers* (YouTube) for digestible new results; *Import AI* (Jack Clark) and *The Batch* (deeplearning.ai) for weekly AI news.
- **Follow on social:** the lab accounts (ETH RSL, MIT Biomimetics, Unitree) + researchers (Marco Hutter, Sangbae Kim, Pieter Abbeel) post new demos/papers first.

---

## How these map to this project's milestones
| You built | Learn deeper from |
|---|---|
| M3 trot + Raibert foothold | Raibert book; Bledt 2018 |
| M4 contact-aided estimator | Bloesch, *State Estimation for Legged Robots* |
| M5 convex MPC | Di Carlo 2018; A1-QP-MPC-Controller |
| Whole-body control (next) | Kim 2019 (WBIC); OCS2 |
| Hardware / ROS phase | legged_control (MPC+WBC+sim2real on ROS) |
| Robustness / sim-to-real (Track B) | RL branch: legged_gym, walk-these-ways |
| RL scaffold (`rl_env.py`, PPO) | §6 Spinning Up + HF course; PPO 37-details; CleanRL |
| RL tooling (Gym/SB3/MJX/Brax) | §7 the library docs |
| MJX scale-up (`rl_mjx.py`) | Brax MJX, MuJoCo Playground, legged_gym/rsl_rl |
| Keeping up with the field | §8 Papers with Code, CoRL/RSS, Two Minute Papers |
