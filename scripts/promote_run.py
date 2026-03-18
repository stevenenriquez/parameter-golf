#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

from compare_runs import parse_env_file, parse_log

TRACK_DIRS = {
    "timed": "track_10min_16mb",
    "fun": "track_non_record_16mb",
}

TRACK_LABELS = {
    "timed": "10-minute / 16MB leaderboard-shaped run",
    "fun": "non-record / fun-run 16MB track",
}


def sanitize_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return slug or "experiment"


def title_from_slug(slug: str) -> str:
    return re.sub(r"[_-]+", " ", slug).strip() or "Experiment"


def read_text_if_exists(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def pick_log_file(source_dir: Path, run_id: str | None) -> Path:
    candidates = [
        source_dir / "trainer.log",
        source_dir / "train.log",
    ]
    if run_id:
        candidates.append(source_dir / f"{run_id}.txt")
    candidates.append(source_dir / "stdout.log")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find a log file in {source_dir}")


def pick_trainer_snapshot(source_dir: Path, trainer_name: str | None) -> Path | None:
    candidates: list[Path] = []
    if trainer_name:
        candidates.append(source_dir / Path(trainer_name).name)
    candidates.extend(
        [
            source_dir / "train_gpt.py",
            source_dir / "train_gpt_mlx.py",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def record_date(source_dir: Path) -> str:
    match = re.match(r"(\d{4})(\d{2})(\d{2})_", source_dir.name)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return datetime.now(UTC).strftime("%Y-%m-%d")


def infer_submission_track(args_track: str, resolved_env: dict[str, str]) -> str | None:
    if args_track != "fun":
        return None
    max_wallclock = float(resolved_env.get("MAX_WALLCLOCK_SECONDS", "0") or "0")
    if max_wallclock > 600:
        return "non-record-unlimited-compute-16mb"
    return "non-record-16mb"


def read_command_block(source_dir: Path) -> str | None:
    command = read_text_if_exists(source_dir / "command.sh")
    if not command:
        return None
    lines = command.strip().splitlines()
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]
    return "\n".join(lines).strip() or None


def build_config_lines(resolved_env: dict[str, str], track: str) -> list[str]:
    lines: list[str] = []

    layout_keys = ["VOCAB_SIZE", "NUM_LAYERS", "MODEL_DIM", "NUM_HEADS", "NUM_KV_HEADS", "MLP_MULT"]
    layout = " ".join(f"{key}={resolved_env[key]}" for key in layout_keys if key in resolved_env)
    if layout:
        lines.append(f"- Layout: `{layout}`")

    if "TIE_EMBEDDINGS" in resolved_env:
        lines.append(f"- Tied output/input embeddings: `TIE_EMBEDDINGS={resolved_env['TIE_EMBEDDINGS']}`")

    if "TIED_EMBED_LR" in resolved_env:
        lines.append(f"- Tied embedding LR: `TIED_EMBED_LR={resolved_env['TIED_EMBED_LR']}`")

    batch_keys = ["TRAIN_BATCH_TOKENS", "TRAIN_SEQ_LEN", "VAL_LOSS_EVERY", "TRAIN_LOG_EVERY"]
    batch = " ".join(f"{key}={resolved_env[key]}" for key in batch_keys if key in resolved_env)
    if batch:
        lines.append(f"- Batching / cadence: `{batch}`")

    timing_keys = ["ITERATIONS", "MAX_WALLCLOCK_SECONDS", "NPROC_PER_NODE"]
    timing = " ".join(f"{key}={resolved_env[key]}" for key in timing_keys if key in resolved_env)
    if timing:
        lines.append(f"- Timing / scale: `{timing}`")

    if track == "fun" and "MAX_WALLCLOCK_SECONDS" in resolved_env:
        lines.append(f"- Track note: unlimited-compute style run with `MAX_WALLCLOCK_SECONDS={resolved_env['MAX_WALLCLOCK_SECONDS']}`")

    return lines


def build_readme(
    source_dir: Path,
    record_dir: Path,
    args: argparse.Namespace,
    resolved_env: dict[str, str],
    metrics: dict[str, object],
    trainer_snapshot: Path | None,
    log_name: str,
) -> str:
    source_rel = source_dir.relative_to(args.repo_root) if source_dir.is_relative_to(args.repo_root) else source_dir
    config_lines = build_config_lines(resolved_env, args.track)
    command_block = read_command_block(source_dir)
    lines = [
        f"This record was promoted from `{source_rel}`.",
        "",
        "Edit this README before submitting. The scaffold below is intentionally minimal.",
        "",
        "Track:",
        f"- `{TRACK_LABELS[args.track]}`",
    ]
    if args.track == "fun":
        inferred_track = infer_submission_track(args.track, resolved_env)
        if inferred_track:
            lines.append(f"- Suggested submission track value: `{inferred_track}`")

    lines.extend(
        [
            "",
            "Configuration:",
            *config_lines,
            "",
            "Key metrics (parsed from log):",
            f"- Final int8+zlib roundtrip: `val_loss={metrics['final_loss']:.8f}` `val_bpb={metrics['final_bpb']:.8f}`",
        ]
    )

    if metrics.get("best_prequant_bpb") is not None:
        lines.append(
            f"- Best pre-quant eval: `val_loss={metrics['best_prequant_loss']:.4f}` `val_bpb={metrics['best_prequant_bpb']:.4f}`"
        )
    if metrics.get("last_eval_step") is not None and metrics.get("last_eval_total") is not None:
        lines.append(f"- Last eval step: `{metrics['last_eval_step']}/{metrics['last_eval_total']}`")
    if metrics.get("train_time_ms") is not None:
        lines.append(f"- Approx wallclock from log: `{metrics['train_time_ms'] / 1000.0:.3f}s`")
    if metrics.get("bytes_model_int8_zlib") is not None:
        lines.append(f"- Serialized model int8+zlib: `{metrics['bytes_model_int8_zlib']} bytes`")
    if metrics.get("bytes_code") is not None:
        lines.append(f"- Code size: `{metrics['bytes_code']} bytes`")
    if metrics.get("bytes_total") is not None:
        lines.append(f"- Total submission size int8+zlib: `{metrics['bytes_total']} bytes`")

    if command_block:
        lines.extend(["", "Command:", "```bash", command_block, "```"])

    included = ["README.md", "submission.json", log_name]
    if trainer_snapshot is not None:
        included.append(trainer_snapshot.name)
    for extra_name in ["resolved.env", "command.sh", "preset.env", "stdout.log"]:
        if (record_dir / extra_name).exists():
            included.append(extra_name)

    lines.extend(["", "Included files:"])
    lines.extend(f"- `{name}`" for name in included)
    return "\n".join(lines) + "\n"


def build_submission(
    args: argparse.Namespace,
    resolved_env: dict[str, str],
    metrics: dict[str, object],
) -> dict[str, object]:
    submission: dict[str, object] = {
        "author": args.author,
        "github_id": args.github_id,
        "name": args.name,
        "blurb": args.blurb
        or f"Promoted from {Path(metrics['path']).name}; edit this blurb before submitting.",
        "date": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "val_loss": metrics["final_loss"],
        "val_bpb": metrics["final_bpb"],
    }

    inferred_track = infer_submission_track(args.track, resolved_env)
    if inferred_track is not None:
        submission["track"] = inferred_track

    if metrics.get("best_prequant_loss") is not None:
        submission["pre_quant_val_loss"] = round(float(metrics["best_prequant_loss"]), 8)
    if metrics.get("best_prequant_bpb") is not None:
        submission["pre_quant_val_bpb"] = round(float(metrics["best_prequant_bpb"]), 8)
    if metrics.get("last_eval_step") is not None:
        submission["step_stop"] = int(metrics["last_eval_step"])
    if metrics.get("train_time_ms") is not None:
        submission["wallclock_seconds"] = round(float(metrics["train_time_ms"]) / 1000.0, 3)
    if metrics.get("bytes_total") is not None:
        submission["bytes_total"] = int(metrics["bytes_total"])
    if metrics.get("bytes_model_int8_zlib") is not None:
        submission["bytes_model_int8_zlib"] = int(metrics["bytes_model_int8_zlib"])
    if metrics.get("bytes_code") is not None:
        submission["bytes_code"] = int(metrics["bytes_code"])
    return submission


def copy_if_exists(src: Path | None, dest: Path | None) -> None:
    if src is None or dest is None or not src.exists():
        return
    if src.resolve() == dest.resolve():
        return
    shutil.copy2(src, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Promote a run directory into records/.")
    parser.add_argument("source", help="Run-like directory to promote.")
    parser.add_argument("--track", choices=sorted(TRACK_DIRS), default="fun")
    parser.add_argument("--slug", help="Record slug; defaults to the experiment name.")
    parser.add_argument("--name", help="Human-readable submission name.")
    parser.add_argument("--author", default="TODO")
    parser.add_argument("--github-id", default="TODO")
    parser.add_argument("--blurb", help="Optional submission blurb.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    args.repo_root = repo_root
    source_dir = Path(args.source).expanduser().resolve()
    if not source_dir.is_dir():
        raise SystemExit(f"Source directory not found: {source_dir}")

    resolved_env = parse_env_file(source_dir / "resolved.env")
    run_id = resolved_env.get("RUN_ID")
    log_path = pick_log_file(source_dir, run_id)
    metrics = parse_log(log_path)
    if metrics.get("final_bpb") is None or metrics.get("final_loss") is None:
        raise SystemExit(f"Could not find final metric lines in {log_path}")

    trainer_snapshot = pick_trainer_snapshot(source_dir, resolved_env.get("TRAINER"))
    if source_dir.parent.parent.name == "runs":
        default_slug_source = source_dir.parent.name
    else:
        default_slug_source = source_dir.name
    slug_source = args.slug or resolved_env.get("NAME") or default_slug_source
    slug = sanitize_slug(slug_source)
    args.name = args.name or title_from_slug(slug)

    date_prefix = record_date(source_dir)
    record_dir = repo_root / "records" / TRACK_DIRS[args.track] / f"{date_prefix}_{slug}"

    if args.dry_run:
        print(f"source={source_dir}")
        print(f"log={log_path}")
        print(f"dest={record_dir}")
        print(f"name={args.name}")
        print(f"final_val_bpb={metrics['final_bpb']:.8f}")
        print(f"bytes_total={metrics.get('bytes_total')}")
        return 0

    if record_dir.exists():
        raise SystemExit(f"Destination already exists: {record_dir}")

    record_dir.mkdir(parents=True, exist_ok=False)

    destination_log = record_dir / "train.log"
    copy_if_exists(log_path, destination_log)
    if trainer_snapshot is not None:
        copy_if_exists(trainer_snapshot, record_dir / trainer_snapshot.name)

    for extra_name in ["resolved.env", "command.sh", "preset.env", "stdout.log", "git_commit.txt", "git_branch.txt", "git_status.txt"]:
        extra_path = source_dir / extra_name
        if extra_path.exists():
            copy_if_exists(extra_path, record_dir / extra_name)

    if run_id:
        run_log = source_dir / f"{run_id}.txt"
        if run_log.exists():
            copy_if_exists(run_log, record_dir / run_log.name)

    readme = build_readme(source_dir, record_dir, args, resolved_env, metrics, trainer_snapshot, destination_log.name)
    (record_dir / "README.md").write_text(readme, encoding="utf-8")

    submission = build_submission(args, resolved_env, metrics)
    (record_dir / "submission.json").write_text(json.dumps(submission, indent=2) + "\n", encoding="utf-8")

    print(record_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
