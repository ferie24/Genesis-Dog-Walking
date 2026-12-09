"""Evaluate a continuous sequence of Go2 commands with synchronized LiDAR video.

Example:
    python lidar_prototype/speed_eval.py --model-path lidar_prototype/logs/RUN/model_9999.pt

The default sequence covers the checkpoint's forward speed range, turns while
moving at the middle speed, and finishes with a stop. Phase metrics include
the response to each command change. The rollout ends on a terminal step.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch

import runner
from rsl_rl.utils import resolve_callable


@dataclass(frozen=True)
class Phase:
    name: str
    seconds: float
    vx: float = 0.0
    yaw: float = 0.0


def curriculum_ceiling(run_dir, iteration, initial_max, absolute_max, delta):
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

    ceiling_tag = "Curriculum/current_ceilling"  # Historical TensorBoard tag.
    step_tag = "Curriculum/step_event"
    ceilings = {}
    updates = set()
    for path in sorted(run_dir.glob("events.out.tfevents.*")):
        for event in LegacyEventFileLoader(str(path)).Load():
            for value in event.summary.value:
                if event.step > iteration or not value.HasField("simple_value"):
                    continue
                if value.tag == ceiling_tag:
                    ceilings[event.step] = value.simple_value
                elif value.tag == step_tag and value.simple_value:
                    updates.add(event.step)
    if not ceilings:
        return initial_max, "initiale Obergrenze aus der Konfiguration"

    step = max(ceilings)
    # The runner logs the old ceiling, applies the update and then saves.
    ceiling = ceilings[step] + (delta if step in updates else 0.0)
    return min(round(ceiling, 6), absolute_max), f"TensorBoard, Iteration {step}"


def make_sequence(low, high, yaw_range, seconds, levels):
    speeds = [low] if low == high else np.linspace(low, high, levels).tolist()
    phases = [Phase("Anlauf", 1.0)]
    phases.extend(Phase(f"Geradeaus {speed:.2f}", seconds, speed) for speed in speeds)
    for yaw in sorted(set(yaw_range) - {0.0}):
        direction = "links" if yaw > 0 else "rechts"
        phases.append(Phase(f"Kurve {direction}", seconds, (low + high) / 2, yaw))
    phases.append(Phase("Stopp", seconds))
    return phases


def load_actor(state, env, train_cfg, device):
    actor_cfg = dict(train_cfg["actor"])
    actor_class = resolve_callable(actor_cfg.pop("class_name"))
    actor = actor_class(
        env.get_observations(), train_cfg["obs_groups"], "actor", env.num_actions, **actor_cfg
    ).to(device)
    actor.load_state_dict(state)
    return actor.eval()


def tracking_metrics(samples, actual, target, tolerance):
    if not samples:
        return dict.fromkeys(("bias", "mae", "rmse", "within_tolerance_fraction"))
    errors = np.array([row[actual] - row[target] for row in samples])
    return {
        "bias": float(errors.mean()),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "within_tolerance_fraction": float(np.mean(np.abs(errors) <= tolerance)),
    }


class TrackingVideo:
    def __init__(self, path, env):
        from PIL import ImageFont

        self.path = path
        self.fps = round(1 / env.dt)
        self.max_range = env.lidar_config["max_range"]
        rays = env.lidar.ray_dirs.detach().cpu().numpy().reshape(-1, 3)
        self.rays_xy = rays[:, :2] / np.linalg.norm(rays, axis=1, keepdims=True)
        self.font = ImageFont.load_default(size=18)
        self.title = ImageFont.load_default(size=22)
        self.history = deque(maxlen=4 * self.fps)
        self.writer = None

    def write(self, snapshot, row):
        from PIL import Image, ImageDraw

        rgb = snapshot["camera_rgb"]
        height, width = rgb.shape[:2]
        panel_width = 384
        panel = Image.new("RGB", (panel_width, height), "#151b24")
        draw = ImageDraw.Draw(panel)
        ink, dim, accent, grid = "#f3f4f6", "#aab8c7", "#67d9ed", "#354355"

        def label(value, x, y, *, color=ink, font=None):
            draw.text((x, y), value, fill=color, font=font or self.font)

        label(f"{row['time_s']:05.2f} s   {row['phase']}", 20, 22, font=self.title)
        for heading, x in (("Soll", 133), ("Ist", 213), ("Fehler", 291)):
            label(heading, x, 68, color=dim)
        for i, (key, unit) in enumerate((("vx", "m/s"), ("vy", "m/s"), ("yaw", "rad/s"))):
            target, actual = row[f"{key}_target"], row[f"{key}_actual"]
            y = 98 + i * 26
            label(f"{key} {unit}", 20, y)
            label(f"{target:+.2f}", 133, y)
            label(f"{actual:+.2f}", 213, y, color=accent)
            label(f"{actual - target:+.2f}", 291, y)

        if row["end_reason"]:
            label(f"Abbruch / {row['end_reason']}", 20, 181, color="#ff8976")

        self.history.append((row["vx_target"], row["vx_actual"]))
        label("vx · letzte 4 s", 20, 231, font=self.title)
        bottom = 377
        top = 272
        draw.rectangle((20, top, panel_width - 20, bottom), outline=grid)
        if len(self.history) > 1:
            values = np.asarray(self.history)
            lo, hi = min(0.0, values.min()), max(0.25, values.max())
            trace = (bottom - 5) - (values - lo) * (bottom - top - 10) / (hi - lo)
            x = np.linspace(22, panel_width - 22, self.history.maxlen)[-len(values):]
            for i, color in enumerate((dim, accent)):
                draw.line(list(zip(x.tolist(), trace[:, i].tolist())), fill=color, width=2)

        label("LiDAR-Draufsicht", 20, 423, font=self.title)
        label("Treffer relativ zum Sensor", 20, 452, color=dim)
        center = (panel_width // 2, height - 65)
        radius = panel_width // 2 - 28
        for fraction in (1 / 3, 2 / 3, 1):
            ring = round(radius * fraction)
            draw.arc((center[0] - ring, center[1] - ring, center[0] + ring, center[1] + ring),
                     180, 360, fill=grid)
            label(f"{self.max_range * fraction:g} m", center[0] + 7, center[1] - ring + 4, color=dim)
        draw.line((25, center[1], panel_width - 25, center[1]), fill=grid)
        distances = snapshot["lidar_scan"][0].detach().cpu().numpy()
        hits = distances < 1.0
        # ray_dirs already includes the mount pitch. x points forward, y left.
        endpoints = self.rays_xy[hits] * distances[hits, None] * radius
        for forward, left in endpoints:
            x, y = round(center[0] - left), round(center[1] - forward)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=accent)
        x, y = center
        draw.polygon(((x, y - 12), (x - 5, y), (x + 5, y)), fill=ink)
        label("Sensor", x - 27, y + 13, color=dim)

        if self.writer is None:
            import imageio.v2 as imageio

            self.writer = imageio.get_writer(
                str(self.path), fps=self.fps, codec="libx264", macro_block_size=2,
                output_params=["-movflags", "+faststart"],
            )
        frame = Image.new("RGB", (width + panel_width, height))
        frame.paste(Image.fromarray(rgb), (0, 0))
        frame.paste(panel, (width, 0))
        self.writer.append_data(np.asarray(frame))

    def close(self):
        if self.writer is not None:
            self.writer.close()


@torch.inference_mode()
def evaluate(actor, env, phases, video, tolerance, yaw_tolerance):
    phase_steps = [max(1, round(phase.seconds / env.dt)) for phase in phases]
    env.max_episode_length = sum(phase_steps) + 1
    env.collect_diagnostics = True
    env.record_eval_video = video is not None
    env.set_commands(0.0, 0.0, 0.0)
    env.reset()
    actor.reset()

    rows, results = [], []
    failure = ""
    for index, (phase, steps) in enumerate(zip(phases, phase_steps)):
        start = len(rows)
        if not failure:
            env.set_commands(phase.vx, 0.0, phase.yaw)
            env._compute_observations()
            obs = env.get_observations()
            for _ in range(steps):
                obs, _, done, extras = env.step(actor(obs, stochastic_output=False))
                snapshot = extras["diagnostics"]
                vx, vy = snapshot["base_lin_vel_local"][0, :2].tolist()
                yaw = snapshot["base_ang_vel_local"][0, 2].item()
                if not all(map(math.isfinite, (vx, vy, yaw))):
                    raise RuntimeError(f"Ungültige Geschwindigkeitsmessung in Phase {phase.name}.")
                if done[0].item():
                    reasons = [name for name in ("torso", "roll", "pitch", "fall")
                               if extras["foot_diag"][f"{name}_termination_fraction"].item()]
                    failure = "timeout" if extras["time_outs"][0].item() else "+".join(reasons) or "termination"
                row = {
                    "time_s": round((len(rows) + 1) * env.dt, 8),
                    "phase_index": index, "phase": phase.name,
                    "vx_target": phase.vx, "vx_actual": vx,
                    "vy_target": 0.0, "vy_actual": vy,
                    "yaw_target": phase.yaw, "yaw_actual": yaw,
                    "end_reason": failure,
                }
                rows.append(row)
                if video is not None:
                    video.write(snapshot, row)
                if failure:
                    break

        samples = rows[start:]
        results.append({
            **asdict(phase),
            "measured_s": len(samples) * env.dt,
            "completed": len(samples) == steps and not failure,
            "end_reason": samples[-1]["end_reason"] if samples else "not_reached",
            "vx_m_s": tracking_metrics(samples, "vx_actual", "vx_target", tolerance),
            "vy_m_s": tracking_metrics(samples, "vy_actual", "vy_target", tolerance),
            "yaw_rad_s": tracking_metrics(samples, "yaw_actual", "yaw_target", yaw_tolerance),
        })
    return rows, results, failure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    config = parser.add_mutually_exclusive_group()
    config.add_argument("--config-name", help="Aktuelle Konfiguration aus config.py, z. B. config_E.")
    config.add_argument("--saved-config", type=Path, help="Explizite Run-YAML.")
    parser.add_argument("--x-range", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--levels", type=int, default=3, help="Anzahl geradeaus getesteter Sollwerte.")
    parser.add_argument("--phase-seconds", type=float, default=3.0)
    parser.add_argument("--tolerance", type=float, default=0.15, help="Lineare Toleranz in m/s.")
    parser.add_argument("--yaw-tolerance", type=float, default=0.1, help="Drehraten-Toleranz in rad/s.")
    parser.add_argument("--terrain", choices=("saved", "flat"), default="saved")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--action-alpha", type=float, default=0.3,
        help="Faktor für Gelenkaktionen (Standard: %(default)s).",
    )
    parser.add_argument(
        "--action-clip", type=float, default=2.0,
        help="Betrag des Action-Clippings (Standard: %(default)s).",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Geplante Sequenz ausgeben.")
    args = parser.parse_args(argv)
    model = args.model_path.expanduser().resolve()
    if not model.is_file():
        parser.error(f"Checkpoint fehlt: {model}")
    settings = (args.phase_seconds, args.tolerance, args.yaw_tolerance)
    if args.levels < 2 or not all(math.isfinite(value) and value > 0 for value in settings):
        parser.error("Erforderlich: mindestens zwei Geschwindigkeitsstufen, positive Dauer und Toleranzen.")

    if args.config_name:
        configs = runner.get_config(args.config_name)
        source = f"config.py / {args.config_name}"
    elif args.saved_config:
        configs, source = runner.load_saved_config(args.saved_config.expanduser().resolve())
    else:
        configs, source = runner.load_config(model)
    train, reward, curriculum, env_cfg, lidar, terrain, robot = configs
    action_params = {**robot, "alpha": args.action_alpha, "action_clip": args.action_clip}
    for key in ("alpha", "action_clip"):
        if not math.isfinite(action_params[key]):
            parser.error(f"{key} muss endlich sein.")
    if action_params["action_clip"] < 0:
        parser.error("action_clip muss mindestens 0 sein.")
    command_range = env_cfg["command_range"]
    low, high, *limit = command_range["lin_vel_x"]
    checkpoint = torch.load(model, map_location="cpu", weights_only=True)
    iteration = checkpoint["iter"]
    range_source = "Konfiguration"
    if args.x_range is not None:
        low, high = args.x_range
        range_source = "--x-range"
    elif limit and curriculum.get("enabled") and not (args.config_name or args.saved_config):
        high, range_source = curriculum_ceiling(
            model.parent, iteration, high, limit[0], curriculum.get("increase_ceil_delta", 0.3)
        )
    yaw_range = command_range["ang_vel_yaw"]
    if not all(map(math.isfinite, (low, high, *yaw_range))) or low > high:
        parser.error("Geschwindigkeitsgrenzen müssen endlich sein und MIN <= MAX erfüllen.")
    phases = make_sequence(low, high, yaw_range, args.phase_seconds, args.levels)
    print(f"Konfiguration: {source}\nVorwärtsbereich: {low:g}–{high:g} m/s ({range_source})")
    print(f"Gelenkansteuerung: alpha={action_params['alpha']:g}, action_clip={action_params['action_clip']:g}")
    for phase in phases:
        print(f"  {phase.name:<20} {phase.seconds:g} s   vx={phase.vx:+.2f} m/s   yaw={phase.yaw:+.2f} rad/s")
    if args.dry_run:
        return

    seed = env_cfg.get("seed", 1) if args.seed is None else args.seed
    runner.initialize_simulation(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = runner.build_env(
        device=device, num_envs=1, show_viewer=False,
        use_terrain=args.terrain == "saved" and env_cfg.get("use_terrain", True),
        episode_length_s=sum(phase.seconds for phase in phases) + 1,
        reward_cfg=reward, terminate_on_torso_contact=env_cfg.get("terminate_on_torso_contact", False),
        lidar_config=lidar, terrain_config=terrain, robot_config=action_params,
    )
    actor = load_actor(checkpoint["actor_state_dict"], env, train, device)
    if args.output_dir is None:
        root = Path(__file__).resolve().parent / "video" / "speed_eval" / model.parent.name
        _, output = runner.reserve_run_version(root, model.stem)
    else:
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any((output / name).exists() for name in ("tracking.mp4", "tracking.csv", "metrics.json")):
            parser.error(f"Ausgabedateien existieren bereits in {output}.")
    video = None if args.no_video else TrackingVideo(output / "tracking.mp4", env)
    try:
        rows, results, failure = evaluate(actor, env, phases, video, args.tolerance, args.yaw_tolerance)
    finally:
        if video is not None:
            video.close()
    with (output / "tracking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "checkpoint": str(model), "iteration": iteration, "config_source": source,
        "x_range_m_s": [low, high], "range_source": range_source,
        "robot_config": action_params,
        "terrain": args.terrain, "seed": seed, "dt_s": env.dt,
        "tolerance_m_s": args.tolerance, "yaw_tolerance_rad_s": args.yaw_tolerance,
        "completed": not failure, "end_reason": failure or "sequence_horizon", "phases": results,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for phase in results:
        mae = phase["vx_m_s"]["mae"]
        score = f"MAE vx {mae:.3f} m/s" if mae is not None else "nicht erreicht"
        print(f"  {phase['name']:<20} {phase['measured_s']:5.2f} s   {score}")
    print(f"Ausgabe: {output}")


if __name__ == "__main__":
    main()
