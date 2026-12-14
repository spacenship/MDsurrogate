#!/usr/bin/env python3
"""Log mdCATH download progress when shards complete and on a heartbeat."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time


HEARTBEAT_SECONDS = 10 * 60


def scan_complete(expected: list[tuple[Path, int]]) -> dict[Path, int]:
    """Return expected shards currently present at their exact manifest size."""
    complete = {}
    for path, size in expected:
        if path.is_file() and path.stat().st_size == size:
            complete[path] = size
    return complete


def observed_progress(
    data_dir: Path,
    complete: dict[Path, int],
    total_bytes: int,
) -> tuple[int, list[Path]]:
    partials = sorted(data_dir.glob("*.h5.part"))
    complete_bytes = sum(complete.values())
    partial_bytes = sum(path.stat().st_size for path in partials)
    observed_bytes = complete_bytes + partial_bytes
    return observed_bytes, partials


def format_status(
    *,
    timestamp: str,
    event: str,
    complete: dict[Path, int],
    expected_count: int,
    observed_bytes: int,
    total_bytes: int,
    partials: list[Path],
) -> str:
    percent = 100.0 * observed_bytes / total_bytes if total_bytes else 0.0
    partial_summary = ", ".join(
        f"{path.name}:{path.stat().st_size / 1e6:.1f}MB"
        for path in partials[:5]
    ) or "none"
    return (
        f"{timestamp} {event} complete={len(complete)}/{expected_count} "
        f"progress={percent:.2f}% bytes={observed_bytes}/{total_bytes} "
        f"partial_files={len(partials)} partial=[{partial_summary}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="seconds between filesystem scans (default: 5)",
    )
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")

    data_dir = args.data_dir.resolve()
    manifest_path = data_dir / "mdcath_manifest.json"
    with manifest_path.open(encoding="utf-8") as handle:
        entries = json.load(handle)["shards"]
    expected = [
        (data_dir / Path(entry["path"]).name, int(entry["size"]))
        for entry in entries
    ]
    total_bytes = sum(size for _, size in expected)
    completed = scan_complete(expected)
    observed_bytes, partials = observed_progress(data_dir, completed, total_bytes)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(
        format_status(
            timestamp=timestamp,
            event="monitor_started",
            complete=completed,
            expected_count=len(expected),
            observed_bytes=observed_bytes,
            total_bytes=total_bytes,
            partials=partials,
        ),
        flush=True,
    )
    last_report_time = time.monotonic()

    while True:
        complete_now = scan_complete(expected)
        newly_completed = sorted(set(complete_now) - set(completed))
        now = time.monotonic()
        if newly_completed:
            for path in newly_completed:
                completed[path] = complete_now[path]
                observed_bytes, partials = observed_progress(
                    data_dir, completed, total_bytes
                )
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                print(
                    format_status(
                        timestamp=timestamp,
                        event=f"shard_complete={path.name}",
                        complete=completed,
                        expected_count=len(expected),
                        observed_bytes=observed_bytes,
                        total_bytes=total_bytes,
                        partials=partials,
                    ),
                    flush=True,
                )
            last_report_time = now
        elif now - last_report_time >= HEARTBEAT_SECONDS:
            completed = complete_now
            observed_bytes, partials = observed_progress(
                data_dir, completed, total_bytes
            )
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            print(
                format_status(
                    timestamp=timestamp,
                    event="heartbeat",
                    complete=completed,
                    expected_count=len(expected),
                    observed_bytes=observed_bytes,
                    total_bytes=total_bytes,
                    partials=partials,
                ),
                flush=True,
            )
            last_report_time = now

        completed = complete_now
        if len(completed) == len(expected):
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            print(f"{timestamp} chunk_download_complete shards={len(expected)}", flush=True)
            return 0

        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
