#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shlex
from pathlib import Path

NUMBER_RE = r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
FINAL_RE = re.compile(
    rf"^final_int8_zlib_roundtrip_exact val_loss:({NUMBER_RE}) val_bpb:({NUMBER_RE})$"
)
EVAL_RE = re.compile(
    rf"^step:(\d+)/(\d+) val_loss:({NUMBER_RE}) val_bpb:({NUMBER_RE}) train_time:(\d+)ms step_avg:({NUMBER_RE})ms$"
)
SIZE_RE = re.compile(r"^Total submission size int8\+zlib: (\d+) bytes$")
MODEL_SIZE_RE = re.compile(r"^Serialized model int8\+zlib: (\d+) bytes(?:\s|$)")
MLX_MODEL_SIZE_RE = re.compile(r"^serialized_model_int8_zlib:(\d+) bytes(?:\s|$)")
CODE_SIZE_RE = re.compile(r"^Code size: (\d+) bytes$")


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        try:
            parsed = shlex.split(value)
            if len(parsed) == 1:
                value = parsed[0]
        except ValueError:
            pass
        values[key] = value
    return values


def discover_logs(paths: list[str], repo_root: Path) -> list[Path]:
    if not paths:
        paths = [str(repo_root / "runs")]

    logs: list[Path] = []
    seen: set[Path] = set()
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        candidates: list[Path] = []
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            if (path / "stdout.log").exists():
                candidates = [path / "stdout.log"]
            elif (path / "train.log").exists():
                candidates = [path / "train.log"]
            else:
                candidates = sorted(path.rglob("stdout.log")) + sorted(path.rglob("train.log"))
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                logs.append(candidate)
    return logs


def parse_log(log_path: Path) -> dict[str, object]:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    run_dir = log_path.parent
    env = parse_env_file(run_dir / "resolved.env")

    final_loss = None
    final_bpb = None
    best_prequant_loss = None
    best_prequant_bpb = None
    last_eval_step = None
    last_eval_total = None
    last_train_time_ms = None
    last_step_avg_ms = None
    size_bytes = None
    model_size_bytes = None
    code_size_bytes = None

    for line in lines:
        match = EVAL_RE.search(line)
        if match:
            step = int(match.group(1))
            total = int(match.group(2))
            val_loss = float(match.group(3))
            val_bpb = float(match.group(4))
            train_time_ms = int(match.group(5))
            step_avg_ms = float(match.group(6))

            last_eval_step = step
            last_eval_total = total
            last_train_time_ms = train_time_ms
            last_step_avg_ms = step_avg_ms
            if best_prequant_bpb is None or val_bpb < best_prequant_bpb:
                best_prequant_bpb = val_bpb
                best_prequant_loss = val_loss
            continue

        match = FINAL_RE.search(line)
        if match:
            final_loss = float(match.group(1))
            final_bpb = float(match.group(2))
            continue

        match = SIZE_RE.search(line)
        if match:
            size_bytes = int(match.group(1))
            continue

        match = MODEL_SIZE_RE.search(line)
        if match:
            model_size_bytes = int(match.group(1))
            continue

        match = MLX_MODEL_SIZE_RE.search(line)
        if match:
            model_size_bytes = int(match.group(1))
            continue

        match = CODE_SIZE_RE.search(line)
        if match:
            code_size_bytes = int(match.group(1))

    if code_size_bytes is None:
        for candidate_name in ["train_gpt.py", "train_gpt_mlx.py"]:
            candidate = run_dir / candidate_name
            if candidate.exists():
                code_size_bytes = candidate.stat().st_size
                break
    if size_bytes is None and model_size_bytes is not None and code_size_bytes is not None:
        size_bytes = model_size_bytes + code_size_bytes

    run_name = env.get("NAME")
    if not run_name:
        if run_dir.parent.parent.name == "runs":
            run_name = run_dir.parent.name
        else:
            run_name = run_dir.name

    return {
        "name": run_name,
        "trainer": env.get("TRAINER", "unknown"),
        "run_id": env.get("RUN_ID", run_dir.name),
        "status": "ok" if final_bpb is not None else "incomplete",
        "final_bpb": final_bpb,
        "final_loss": final_loss,
        "best_prequant_bpb": best_prequant_bpb,
        "best_prequant_loss": best_prequant_loss,
        "last_eval_step": last_eval_step,
        "last_eval_total": last_eval_total,
        "train_time_min": None if last_train_time_ms is None else last_train_time_ms / 60000.0,
        "step_avg_ms": last_step_avg_ms,
        "size_mb": None if size_bytes is None else size_bytes / 1_000_000.0,
        "bytes_total": size_bytes,
        "bytes_model_int8_zlib": model_size_bytes,
        "bytes_code": code_size_bytes,
        "train_time_ms": last_train_time_ms,
        "path": str(run_dir),
    }


def fmt(value: object, width: int, decimals: int | None = None) -> str:
    if value is None:
        return "-".rjust(width)
    if isinstance(value, float) and decimals is not None:
        text = f"{value:.{decimals}f}"
    else:
        text = str(value)
    if len(text) > width:
        return text[: width - 1] + "~"
    return text.rjust(width)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare parameter-golf run logs.")
    parser.add_argument("paths", nargs="*", help="Run directories, log files, or roots to scan.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    logs = discover_logs(args.paths, repo_root)
    if not logs:
        print("No run logs found.")
        return 1

    rows = [parse_log(path) for path in logs]
    rows.sort(key=lambda row: (row["final_bpb"] is None, row["final_bpb"] or 999.0, row["name"]))

    run_width = 28
    step_width = 14
    header = (
        f"{'run':>{run_width}} {'status':>10} {'final_bpb':>10} {'pre_bpb':>10} "
        f"{'size_mb':>8} {'mins':>8} {'ms/step':>9} {'step':>{step_width}} path"
    )
    print(header)
    print("-" * len(header))

    for row in rows:
        step_text = "-"
        if row["last_eval_step"] is not None and row["last_eval_total"] is not None:
            step_text = f"{row['last_eval_step']}/{row['last_eval_total']}"
        print(
            f"{fmt(row['name'], run_width)} "
            f"{fmt(row['status'], 10)} "
            f"{fmt(row['final_bpb'], 10, 4)} "
            f"{fmt(row['best_prequant_bpb'], 10, 4)} "
            f"{fmt(row['size_mb'], 8, 3)} "
            f"{fmt(row['train_time_min'], 8, 1)} "
            f"{fmt(row['step_avg_ms'], 9, 2)} "
            f"{fmt(step_text, step_width)} "
            f"{row['path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
