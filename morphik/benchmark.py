"""GraphIK-style accuracy and single-target generation timing for MorphIK."""

import csv
import json
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import torch
from torch import Tensor

from .data import DOF_CLASSES, IKBatch, sample_reachable
from .geometry import RobotBatch
from .model import MorphIK
from .solver import best_candidate_indices, candidate_pose_errors, dls_step, pose_errors, sample_configurations
from .urdf import load_urdf

GRAPHIK_ARMS = {
    "UR10": ("ur10_mod.urdf", "base_link", "ee_link"),
    "KUKA IIWA": ("kuka_iiwr.urdf", "lbr_iiwa_link_0", "ee_link"),
    "Schunk LWA4D": ("lwa4d.urdf", "lwa4d_base_link", "lwa4d_ee_link"),
    "Franka Panda": ("panda_arm.urdf", "panda_link0", "panda_link7"),
    "Schunk LWA4P": ("lwa4p.urdf", "lwa4p_base_link", "lwa4p_ee_link"),
}
TIMING_SAMPLES = (1, 16, 32, 64, 128, 256, 512, 1024)
DLS_STEPS = (0, 1, 3, 5)
METRICS = ("position_mm", "rotation_deg")
GRAPHIK_STATISTICS = ("mean", "min", "max", "q1", "q3")


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    robots: RobotBatch
    dof: int
    chain_length_m: float
    poses_per_robot: int
    urdf: str | None = None
    base: str | None = None
    tip: str | None = None


def _graphik_directory(path: Path | None) -> Path:
    if path is not None:
        return path
    spec = find_spec("graphik")
    if spec is None or spec.origin is None:
        raise ValueError("Pass --graphik-urdfs with the directory containing the GraphIK example URDFs")
    return Path(spec.origin).parent / "robots" / "urdfs"


def _cases(
    holdout: RobotBatch, graphik_urdfs: Path | None, reach_m: float, poses_per_robot: int, real_poses: int
) -> list[BenchmarkCase]:
    dofs = holdout.joint_mask.sum(dim=1)
    cases = [
        BenchmarkCase(f"Synthetic {dof}-DoF", holdout[dofs == dof], dof, reach_m, poses_per_robot)
        for dof in DOF_CLASSES
    ]
    cases = [case for case in cases if len(case.robots)]
    if not cases:
        raise ValueError("The holdout bank contains no 6–9 DoF robots")
    directory = _graphik_directory(graphik_urdfs)
    for name, (filename, base, tip) in GRAPHIK_ARMS.items():
        path = directory / filename
        if not path.is_file():
            raise ValueError(f"Missing GraphIK example URDF {path}. Check --graphik-urdfs.")
        chain = load_urdf(path, tip, base=base)
        dof = len(chain.joint_names)
        if dof not in DOF_CLASSES:
            raise ValueError(f"Expected 6–9 active joints on the {name} path, got {dof}")
        cases.append(BenchmarkCase(name, chain.robots.to(holdout.points.device), dof,
                                   chain.frame.scale.item(), real_poses, filename, base, tip))
    return cases


def _errors_in_units(position: Tensor, rotation: Tensor, chain_length_m: float) -> Tensor:
    return torch.stack((position * (1000 * chain_length_m), rotation.rad2deg()), dim=-1)


def _accuracy(
    model: MorphIK, targets: IKBatch, chain_length_m: float, generator: torch.Generator,
    *, batch_size: int, samples: int, flow_steps: int,
) -> tuple[Tensor, Tensor]:
    all_candidates, all_selected = [], []
    for start in range(0, len(targets.robots), batch_size):
        batch = targets[start:start + batch_size]
        robots, position, orientation = batch.robots, batch.position, batch.orientation
        candidates = sample_configurations(
            model, robots, position, orientation, generator=generator, samples=samples, steps=flow_steps,
        )
        pos, rot = candidate_pose_errors(robots, candidates, position, orientation)
        candidate_errors = _errors_in_units(pos, rot, chain_length_m)
        all_candidates.append(candidate_errors.cpu())

        rows = torch.arange(len(robots), device=position.device)
        best = best_candidate_indices(pos, rot)
        joints = candidates[rows, best]
        selected_errors = [candidate_errors[rows, best]]
        for step in range(1, DLS_STEPS[-1] + 1):
            joints = dls_step(robots, joints, position, orientation)
            if step in DLS_STEPS:
                pos, rot = pose_errors(robots, joints, position, orientation)
                selected_errors.append(_errors_in_units(pos, rot, chain_length_m))
        all_selected.append(torch.stack(selected_errors, dim=1).cpu())

    return torch.cat(all_candidates), torch.cat(all_selected)


def _graphik_statistics(errors: Tensor, cutoff: Tensor) -> dict:
    """Trim either-error outliers, describe each target, and average by robot."""
    keep = (errors <= cutoff).all(dim=-1)
    keep_target = keep.any(dim=1)
    summary = {"targets_retained": int(keep_target.sum()), "candidates_retained": int(keep.sum())}
    if not keep_target.any():
        return {**summary, **{metric: {} for metric in METRICS}}

    trimmed = errors[keep_target].masked_fill(~keep[keep_target, :, None], torch.nan)
    quantiles = torch.nanquantile(trimmed, errors.new_tensor([0, 1, 0.25, 0.75]), dim=1)
    per_target = torch.cat((trimmed.nanmean(dim=1)[None], quantiles), dim=0)
    by_metric = per_target.mean(dim=1).T.tolist()
    return {**summary, **{
        metric: dict(zip(GRAPHIK_STATISTICS, values, strict=True))
        for metric, values in zip(METRICS, by_metric, strict=True)
    }}


def _selected_statistics(errors: Tensor) -> dict:
    quantiles = torch.quantile(errors, errors.new_tensor([0.50, 0.99]), dim=0)
    summaries = torch.cat((errors.mean(dim=0)[None], quantiles), dim=0).transpose(0, 1).tolist()
    return {
        f"dls_{step}" if step else "raw": {
            key: dict(zip(METRICS, values, strict=True))
            for key, values in zip(("mean", "median", "p99"), stage, strict=True)
        }
        for step, stage in zip(DLS_STEPS, summaries, strict=True)
    }


def _generation_times(
    model: MorphIK, targets: IKBatch, generator: torch.Generator,
    *, sample_counts: tuple[int, ...], repeats: int, flow_steps: int,
) -> dict[str, list[float]]:
    device = targets.position.device
    rows = torch.linspace(0, len(targets.robots) - 1, repeats + 2).round().long().tolist()
    problems = [targets[row:row + 1] for row in rows]
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    if stream is not None:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

    def generate(problem: IKBatch, samples: int) -> None:
        sample_configurations(model, problem.robots, problem.position, problem.orientation,
                              generator=generator, samples=samples, steps=flow_steps)

    timings = {}
    for samples in sample_counts:
        for problem in problems[:2]:
            generate(problem, samples)
        milliseconds = []
        for problem in problems[2:]:
            if stream is None:
                begin = perf_counter()
                generate(problem, samples)
                elapsed_ms = (perf_counter() - begin) * 1000
            else:
                start.record(stream)
                generate(problem, samples)
                end.record(stream)
                end.synchronize()
                elapsed_ms = start.elapsed_time(end)
            milliseconds.append(elapsed_ms)
        timings[str(samples)] = milliseconds
    return timings


@torch.inference_mode()
def benchmark(
    model: MorphIK, holdout: RobotBatch, *, graphik_urdfs: Path | None, synthetic_reach_m: float,
    poses_per_robot: int, real_poses: int, batch_size: int, samples: int, flow_steps: int,
    timing_samples: tuple[int, ...], timing_repeats: int, seed: int,
) -> dict:
    device = holdout.points.device
    pose_rng = torch.Generator(device=device).manual_seed(seed)
    model_rng = torch.Generator(device=device).manual_seed((seed + 1) % (2**64))
    timing_rng = torch.Generator(device=device).manual_seed((seed + 2) % (2**64))
    cases = _cases(holdout, graphik_urdfs, synthetic_reach_m, poses_per_robot, real_poses)
    groups, candidate_errors, synthetic_selected = {}, {}, []

    for case in cases:
        ids = torch.arange(len(case.robots), device=device).repeat_interleave(case.poses_per_robot)
        synthetic = case.urdf is None
        targets, valid = sample_reachable(case.robots[ids], pose_rng, check_collisions=synthetic)
        targets = targets[valid]
        if not len(targets.robots):
            raise ValueError(f"No reachable targets for {case.name}")
        candidates, selected = _accuracy(
            model, targets, case.chain_length_m, model_rng,
            batch_size=batch_size, samples=samples, flow_steps=flow_steps,
        )
        if synthetic:
            synthetic_selected.append(selected)
        candidate_errors[case.name] = candidates
        groups[case.name] = {
            "dof": case.dof, "robots": len(case.robots), "targets": len(targets.robots),
            "skipped_targets": len(ids) - len(targets.robots), "chain_length_m": case.chain_length_m,
            "urdf": case.urdf, "base": case.base, "tip": case.tip,
            "best_of_n": _selected_statistics(selected),
            "generation_ms": _generation_times(model, targets, timing_rng, sample_counts=timing_samples,
                                               repeats=timing_repeats, flow_steps=flow_steps),
        }

    cutoff = torch.quantile(torch.cat(list(candidate_errors.values())).flatten(0, 1), 0.99, dim=0)
    for name, errors in candidate_errors.items():
        groups[name]["graphik_accuracy"] = _graphik_statistics(errors, cutoff)

    return {
        "settings": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "torch": torch.__version__, "seed": seed, "samples": samples, "flow_steps": flow_steps,
            "batch_size": batch_size, "synthetic_reach_m": synthetic_reach_m,
            "timing_samples": timing_samples, "timing_repeats": timing_repeats,
            "timing_clock": "CUDA events" if device.type == "cuda" else "CPU monotonic clock",
        },
        "graphik_p99_cutoff": dict(zip(METRICS, cutoff.tolist(), strict=True)),
        "groups": groups,
        "synthetic_overall_best_of_n": _selected_statistics(torch.cat(synthetic_selected)),
    }


def _report(result: dict) -> str:
    settings, groups = result["settings"], result["groups"]
    lines = [
        "# MorphIK accuracy and generation time", "",
        f"The benchmark uses EMA weights, {settings['samples']} candidates per accuracy target, "
        f"{settings['flow_steps']} flow steps, and seed {settings['seed']}.", "",
        f"Synthetic chains use a reference length of {settings['synthetic_reach_m']:g} m and "
        "capsule-filtered targets. Real robot poses come from forward kinematics on joint angles "
        "sampled within the URDF limits. Their position errors use each URDF's original chain scale.", "",
        "| Robot | DoF | Robots | Targets | Skipped | Chain length (m) | URDF and links |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, group in groups.items():
        source = f"`{group['urdf']}` from `{group['base']}` to `{group['tip']}`" if group["urdf"] else "Synthetic bank"
        lines.append(f"| {name} | {group['dof']} | {group['robots']} | {group['targets']} | "
                     f"{group['skipped_targets']} | {group['chain_length_m']:.4f} | {source} |")

    cutoff = result["graphik_p99_cutoff"]
    lines.extend([
        "", "## Candidate accuracy in the generative-graphik format", "",
        "The table follows `experiment_accuracy/table.py`. It drops candidates above the pooled "
        f"99th percentile for either position ({cutoff['position_mm']:.2f} mm) or rotation "
        f"({cutoff['rotation_deg']:.2f}°). It calculates mean, min, max, Q1, and Q3 per target "
        "and averages those statistics over the remaining targets within each row.",
    ])
    for metric, title in zip(METRICS, ("Err. Pos. [mm]", "Err. Rot. [deg]"), strict=True):
        lines.extend(["", f"### {title}", "", "| Robot | Targets retained | Mean | Min | Max | Q1 | Q3 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name, group in groups.items():
            accuracy = group["graphik_accuracy"]
            values = accuracy[metric]
            cells = " | ".join(f"{values[stat]:.3f}" if values else "—" for stat in GRAPHIK_STATISTICS)
            lines.append(f"| {name} | {accuracy['targets_retained']} | {cells} |")

    lines.extend([
        "", f"## Best-of-{settings['samples']} pose error", "",
        "All scored targets contribute. Each pair gives position in mm and rotation in degrees.", "",
        "| Robot | DLS steps | Mean (mm / °) | Median (mm / °) | P99 (mm / °) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    selected = {"Synthetic overall": result["synthetic_overall_best_of_n"],
                **{name: group["best_of_n"] for name, group in groups.items()}}
    for name, stages in selected.items():
        for stage, stats in stages.items():
            steps = 0 if stage == "raw" else int(stage.removeprefix("dls_"))
            cells = " | ".join(f"{entry['position_mm']:.4f} / {entry['rotation_deg']:.4f}" for entry in stats.values())
            lines.append(f"| {name} | {steps} | {cells} |")

    sample_counts = settings["timing_samples"]
    columns = " | ".join(str(n) for n in sample_counts)
    lines.extend([
        "", "## Single-target generation time", "",
        f"Mean ± sample standard deviation in ms on {settings['device']} with PyTorch {settings['torch']}. "
        f"Each cell uses {settings['timing_repeats']} measurements after two warm-ups, using {settings['timing_clock']}. "
        "Timing covers model conditioning and candidate sampling. Target preparation, candidate ranking, "
        "and DLS refinement are outside the timed interval.", "",
        f"| Robot | {columns} |", "| --- |" + " ---: |" * len(sample_counts),
    ])
    for name, group in groups.items():
        cells = []
        for samples in sample_counts:
            measurements = group["generation_ms"][str(samples)]
            mean = f"{fmean(measurements):.3f}"
            cells.append(f"{mean} ± {stdev(measurements):.3f}" if len(measurements) > 1 else mean)
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def _accuracy_latex(result: dict) -> str:
    lines = [
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{5}{c}{Err. Pos. [mm]} & \multicolumn{5}{c}{Err. Rot. [deg]} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"Robot & Mean & Min & Max & $Q_1$ & $Q_3$ & Mean & Min & Max & $Q_1$ & $Q_3$ \\",
        r"\midrule",
    ]
    for name, group in result["groups"].items():
        accuracy = group["graphik_accuracy"]
        row = [name]
        for metric in METRICS:
            values = accuracy[metric]
            row.extend(f"{values[stat]:.1f}" if values else "--" for stat in GRAPHIK_STATISTICS)
        lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def write_benchmark(output: Path, result: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "report.md").write_text(_report(result), encoding="utf-8")
    (output / "accuracy.tex").write_text(_accuracy_latex(result))
    with (output / "timing.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("Number of Sampled Configurations", "Time [ms]", "DOF", "Robot"))
        for name, group in result["groups"].items():
            for samples, measurements in group["generation_ms"].items():
                writer.writerows((samples, elapsed, group["dof"], name) for elapsed in measurements)
