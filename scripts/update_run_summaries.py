#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
from pathlib import Path

try:
    from compare_runs import parse_env_file, parse_log
except ModuleNotFoundError:
    from scripts.compare_runs import parse_env_file, parse_log

RUN_TIMESTAMP_RE = re.compile(r"^(\d{8})_(\d{6})$")
RUN_GLOB = "*/*"
SUMMARY_NAME = "summary.txt"
JOURNAL_NAME = "RUNS.csv"
LEGACY_JOURNAL_NAME = "RUNS.txt"

SUMMARY_KEYS = [
    "DATA_PATH",
    "ITERATIONS",
    "MAX_WALLCLOCK_SECONDS",
    "TRAIN_BATCH_TOKENS",
    "TRAIN_SEQ_LEN",
    "VAL_BATCH_SIZE",
    "NUM_LAYERS",
    "MODEL_DIM",
    "NUM_HEADS",
    "NUM_KV_HEADS",
    "MLP_MULT",
    "TIE_EMBEDDINGS",
    "TIED_EMBED_LR",
    "EMBED_LR",
    "HEAD_LR",
    "MATRIX_LR",
    "SCALAR_LR",
    "MUON_MOMENTUM",
    "MUON_BACKEND_STEPS",
    "QK_GAIN_INIT",
    "ROPE_BASE",
    "LOGIT_SOFTCAP",
    "GRAD_ACCUM_STEPS",
    "MLX_MAX_MICROBATCH_TOKENS",
    "TRAIN_LOG_EVERY",
]


def preferred_log_path(run_dir: Path) -> Path | None:
    env = parse_env_file(run_dir / "resolved.env")
    run_id = env.get("RUN_ID")
    candidates = [
        run_dir / "trainer.log",
        run_dir / "train.log",
        run_dir / f"{run_id}.txt" if run_id else None,
        run_dir / "stdout.log",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


def run_timestamp(run_dir: Path) -> tuple[dt.datetime, str]:
    match = RUN_TIMESTAMP_RE.match(run_dir.name)
    if match:
        parsed = dt.datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
        return parsed, parsed.strftime("%Y-%m-%d %H:%M:%S")
    modified = dt.datetime.fromtimestamp(run_dir.stat().st_mtime)
    return modified, modified.strftime("%Y-%m-%d %H:%M:%S")


def classify_status(run_dir: Path, parsed: dict[str, object]) -> str:
    if parsed.get("final_bpb") is not None:
        return "ok"
    exit_code_path = run_dir / "exit_code.txt"
    if exit_code_path.exists():
        try:
            code = int(exit_code_path.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            code = 1
        return "failed" if code != 0 else "incomplete"
    return "running"


def format_value(key: str, value: str) -> str:
    if key in {"DATA_PATH", "TOKENIZER_PATH", "TRAINER"}:
        return Path(value).name or value
    return value


def infer_note(env: dict[str, str], preset_env: dict[str, str]) -> str:
    explicit = env.get("NOTE")
    if explicit:
        return explicit

    diffs: list[str] = []
    for key in SUMMARY_KEYS:
        value = env.get(key)
        if value is None:
            continue
        if preset_env.get(key) == value:
            continue
        diffs.append(f"{key}={format_value(key, value)}")
    if not diffs:
        preset_name = env.get("PRESET_NAME")
        if preset_name:
            return f"preset={preset_name}"
        return "no explicit overrides"
    if len(diffs) > 4:
        return " ".join(diffs[:4]) + f" +{len(diffs) - 4} more"
    return " ".join(diffs)


def fmt_metric(value: object, decimals: int = 4) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{decimals}f}"


def fmt_size(value: object) -> str:
    if value is None:
        return "-"
    return f"{float(value) / 1_000_000.0:.3f}MB"


def shorten(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[: width - 1] + "~"


def collect_run_info(run_dir: Path) -> dict[str, object] | None:
    log_path = preferred_log_path(run_dir)
    if log_path is None:
        return None

    parsed = parse_log(log_path)
    env = parse_env_file(run_dir / "resolved.env")
    preset_env = parse_env_file(run_dir / "preset.env")
    _, timestamp_text = run_timestamp(run_dir)
    note = infer_note(env, preset_env)
    status = classify_status(run_dir, parsed)

    info: dict[str, object] = {
        "timestamp": timestamp_text,
        "status": status,
        "name": parsed["name"],
        "note": note,
        "run_id": parsed["run_id"],
        "final_bpb": parsed["final_bpb"],
        "best_prequant_bpb": parsed["best_prequant_bpb"],
        "bytes_total": parsed["bytes_total"],
        "path": str(run_dir),
        "log_path": str(log_path),
    }
    return info


def write_run_summary(run_dir: Path, info: dict[str, object]) -> None:
    lines = [
        f"name: {info['name']}",
        f"run_id: {info['run_id']}",
        f"status: {info['status']}",
        f"tried: {info['note']}",
        f"final_bpb: {fmt_metric(info['final_bpb'], 8)}",
        f"pre_quant_bpb: {fmt_metric(info['best_prequant_bpb'], 8)}",
        f"bytes_total: {info['bytes_total'] if info['bytes_total'] is not None else '-'}",
        f"timestamp: {info['timestamp']}",
        f"run_dir: {info['path']}",
        f"log_file: {info['log_path']}",
    ]
    (run_dir / SUMMARY_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_journal(runs_root: Path, infos: list[dict[str, object]]) -> None:
    journal_path = runs_root / JOURNAL_NAME
    with journal_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timestamp",
                "status",
                "final_bpb",
                "pre_quant_bpb",
                "size_mb",
                "name",
                "note",
                "run_id",
            ]
        )
        for info in infos:
            writer.writerow(
                [
                    info["timestamp"],
                    info["status"],
                    fmt_metric(info["final_bpb"]),
                    fmt_metric(info["best_prequant_bpb"]),
                    fmt_size(info["bytes_total"]).removesuffix("MB"),
                    info["name"],
                    info["note"],
                    info["run_id"],
                ]
            )

    legacy_path = runs_root / LEGACY_JOURNAL_NAME
    if legacy_path.exists():
        legacy_path.unlink()


def gather_runs(runs_root: Path) -> list[Path]:
    return sorted((path for path in runs_root.glob(RUN_GLOB) if path.is_dir()), reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Write per-run summaries and rebuild runs/RUNS.csv.")
    parser.add_argument("run_dirs", nargs="*", help="Optional run directories to refresh before rebuilding the journal.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    runs_root = repo_root / "runs"
    runs_root.mkdir(exist_ok=True)

    selected = [Path(path).expanduser().resolve() for path in args.run_dirs]
    if not selected:
        selected = gather_runs(runs_root)

    selected_set = {path.resolve() for path in selected}
    infos_by_path: dict[Path, dict[str, object]] = {}

    for run_dir in gather_runs(runs_root):
        info = collect_run_info(run_dir)
        if info is None:
            continue
        resolved_path = run_dir.resolve()
        if not selected_set or resolved_path in selected_set:
            write_run_summary(run_dir, info)
        summary_path = run_dir / SUMMARY_NAME
        if not summary_path.exists():
            write_run_summary(run_dir, info)
        infos_by_path[resolved_path] = info

    infos = sorted(
        infos_by_path.values(),
        key=lambda info: info["timestamp"],
        reverse=True,
    )
    write_journal(runs_root, infos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
