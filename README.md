# MorphIK

An independent PyTorch reimplementation of morphology-conditioned inverse kinematics for serial robotic arms with 6–9 revolute joints. One model takes a robot description and a target end-effector pose and samples candidate joint configurations. [MorphIK paper by Clasmeier et al.](https://arxiv.org/abs/2609.29908)

> [!NOTE]
> I couldn't find an official open-source implementation from the paper's authors, so I used AI tools to create this unofficial version for testing.

## How it works

1. **Generate a robot bank.** Sample link lengths, joint axes, joint limits, and tool transforms. Express the axes in a common canonical frame and scale the chain to unit length.
2. **Generate training pairs online.** Draw joint angles within the limits, reject capsule self-collisions, and compute the corresponding target pose with forward kinematics (FK). The bank stores robot descriptions, and each training batch draws fresh configurations.
3. **Train the flow model.** A four-block Transformer encodes the robot's joint tokens, tool center point, and target pose. A six-block AdaLN head predicts a velocity in joint space. Training combines flow matching with a time-gated differentiable FK loss.
4. **Solve IK.** Integrate from noise with 10 Euler steps, score 16 candidate configurations by pose error, and optionally refine the best candidate with damped least squares (DLS).

## Setup

Use Python 3.10+ and PyTorch 2.5+. GPU training uses a CUDA-enabled PyTorch build. Run these commands from the repository root.

```sh
python -m pip install -e .
python -m morphik --help
```

## Quick start on CPU

Generate 80 training robots and 16 holdout robots, train a small model for 20 updates, and evaluate it on 32 held-out poses.

```sh
python -m morphik generate --robots-per-dof 24 --holdout-per-dof 4 \
  --output artifacts/smoke/robots.pt

python -m morphik train --bank artifacts/smoke/robots.pt \
  --output artifacts/smoke/model.pt --tiny --steps 20 --batch-size 16 --device cpu

python -m morphik evaluate --bank artifacts/smoke/robots.pt \
  --checkpoint artifacts/smoke/model.pt --poses-per-robot 2 --device cpu
```

The evaluator reports position error as a percentage of chain length and orientation error in degrees. It measures the best candidate before refinement and after 1, 3, and 5 DLS steps. This small run verifies the pipeline.

## Train the paper-sized model

```sh
python -m morphik generate
python -m morphik train --device cuda --amp
python -m morphik evaluate --device cuda
```

The defaults generate 400,000 robot descriptions, with 200 holdouts for each of the four DoF classes. Training uses batches of 2,048 for 1,000,000 steps. The learning rate is `5.4e-4` for the first 350,000 steps and then decreases linearly to `8e-6`. The bank and checkpoint are saved to `artifacts/robots.pt` and `artifacts/morphik.pt`, respectively. Evaluation and inference load the exponential moving average (EMA) weights.

To resume an interrupted run, pass `--resume artifacts/morphik.pt` with the same bank and training settings. See `python -m morphik train --help` for checkpoint intervals and schedule options.

## Benchmark synthetic and real robot arms

```sh
python -m morphik benchmark --bank artifacts/robots.pt \
  --checkpoint artifacts/morphik.pt --device cuda --output artifacts/benchmark
```

The benchmark uses the synthetic holdout bank and five URDF arms from the generative-graphik TRAC-IK experiment. It finds the URDFs in the installed `graphik` package or in the directory passed to `--graphik-urdfs`. The default is eight targets per synthetic arm and 500 per real arm, with 32 candidates and 10 flow steps per target. [TRAC-IK experiment](https://github.com/utiasSTARS/generative-graphik/blob/9263453cc7e1df506e57370d6558eca5aeb4b998/experiments/experiment_tracIK/tracik_comparison.py)

`report.md` gives position error in millimeters and rotation error in degrees. Synthetic chains use a 1 m reference length, configurable with `--synthetic-reach-m`. Real arms use their URDF scale and joint limits. The report includes per-target mean, min, max, Q1, and Q3 averaged by robot after the generative-graphik percentile filter. `accuracy.tex` exports those statistics as a booktabs table. The report also includes untrimmed best-of-N results before and after DLS. [Accuracy table](https://github.com/utiasSTARS/generative-graphik/blob/9263453cc7e1df506e57370d6558eca5aeb4b998/experiments/experiment_accuracy/table.py)

Generation timing covers one target at a time and includes model conditioning and candidate generation. Target preparation, candidate ranking, and DLS are outside the timed interval. `timing.csv` contains individual measurements in milliseconds. `results.json` contains the full accuracy and timing summary.

### Benchmark results

The 1,000,000-step EMA checkpoint scored 6,400 targets from 800 synthetic holdouts and 500 FK-generated targets per URDF arm. The table reports mean errors over all targets after selecting the best of 32 candidates. Synthetic errors use the 1 m reference chain length, and real-arm errors use the URDF scale and full joint limits.

| Test group | Targets | Raw mean error (mm / °) | Mean error after 3 DLS steps (mm / °) | Mean generation time (ms) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic, 6–9 DoF | 6,400 | 16.74 / 2.86 | 2.74 / 0.57 | 8.54–8.65 |
| UR10 | 500 | 192.84 / 18.25 | 21.71 / 1.69 | 8.51 |
| KUKA IIWA | 500 | 21.02 / 3.76 | 1.12 / 0.23 | 8.58 |
| Schunk LWA4D | 500 | 16.35 / 3.92 | 0.31 / 0.09 | 8.64 |
| Franka Panda | 500 | 16.56 / 2.67 | 1.68 / 0.27 | 8.58 |
| Schunk LWA4P | 500 | 23.63 / 4.54 | 0.91 / 0.36 | 8.60 |

Generation times measure 32 candidates and 10 flow steps per target on an NVIDIA L40S. Each group mean uses 16 CUDA event measurements after two warm-ups. The synthetic timing range spans the four DoF-class means.

After three DLS steps, synthetic median position and rotation errors were 0.036 mm and 0.006°, with 99th percentiles of 58.81 mm and 11.81°.

In a separate UR10 check using the same 500 targets under both joint-limit settings, intersecting the URDF limits with [−π, π] reduced raw mean position error from 192.30 mm to 48.89 mm. Mean position error after three DLS steps fell from 21.43 mm to 5.26 mm.

The best-of-16 comparison with MorphIK Table II uses the same 1 m reference length. This run had a raw mean position error of 20.66 mm versus 36.71 mm in the paper, and 3.37 mm versus 1.36 mm after three DLS steps. [Full Table II comparison](CHECKLIST.md#synthetic-holdout-comparison-in-millimeters)

## Solve IK for a URDF

Use an expanded URDF, the name of its end-effector link, and a reachable target. Pass position in meters and orientation as a quaternion in `W X Y Z` order. The target is relative to the root of the selected chain by default. Use `--base` to select another base link.

```sh
python -m morphik solve --urdf path/to/robot.urdf --tip tool0 \
  --checkpoint artifacts/morphik.pt \
  --position 0.45 0.10 0.35 --quaternion 1 0 0 0 --dls-steps 3
```

The command returns JSON with joint angles in radians under the original URDF joint names, plus pose errors before and after refinement. The capsule filter applies to synthetic data sampling. The solver ranks candidates by pose error and enforces joint limits.

## Code and verification

| File | Role |
| --- | --- |
| [morphik/data.py](morphik/data.py) | Robot bank and online training samples |
| [morphik/geometry.py](morphik/geometry.py), [morphik/kinematics.py](morphik/kinematics.py) | Canonical representation, differentiable FK, and Jacobians |
| [morphik/model.py](morphik/model.py), [morphik/training.py](morphik/training.py) | Transformer, flow head, loss, and checkpointing |
| [morphik/solver.py](morphik/solver.py), [morphik/urdf.py](morphik/urdf.py) | Sampling, DLS refinement, and URDF conversion |

The review verified full bank generation, a paper-sized CUDA update, checkpoint resume, and FK against an independent Franka Panda calculation. The generator's rank filter and capsule dimensions are reconstruction choices. The checklist records the trained checkpoint's synthetic holdout comparison with the paper's Table II. [Implementation checklist and review findings](CHECKLIST.md)

```sh
python -m unittest discover -s tests -v
```
