"""Train the Stage 4 v4 joint model with two-slot mdCATH chunk rotation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_stage3_corpus import ShardDownloader, atomic_json, checkpoint, evict, prepare, slot
from force_md.heavy_flow.checkpoint import ARCHITECTURE_VERSION, validate_checkpoint
from force_md.heavy_flow.corpus_plan import load_plan
from experiments.heavy_flow.train_physics import load_yaml


def _seed_chunk0(work_dir: Path, source_dir: Path, plan: dict) -> int:
    """Hard-link already downloaded chunk-0 shards where they match the pinned plan."""
    if not source_dir.exists():
        return 0
    destination_dir = slot(work_dir, 0)
    destination_dir.mkdir(parents=True, exist_ok=True)
    linked = 0
    for entry in plan["shards"][: plan["chunk_size"]]:
        name = Path(entry["path"]).name
        source = source_dir / name
        destination = destination_dir / name
        if source.is_symlink() or destination.is_symlink():
            raise ValueError("refusing symlink in chunk-0 reuse path")
        if destination.exists() and destination.stat().st_size == int(entry["size"]):
            continue
        if not source.is_file() or source.stat().st_size != int(entry["size"]):
            continue
        try:
            os.link(source, destination)
            linked += 1
        except FileExistsError:
            if destination.stat().st_size != int(entry["size"]):
                raise ValueError(f"chunk-0 destination has an unexpected size: {destination}")
    return linked


def _read_rotation_checkpoint(path: Path, plan: dict) -> dict:
    payload = checkpoint(path)
    validate_checkpoint(payload, require_trained=True)
    if payload.get("stage") != "stage4_joint_force_flow":
        raise ValueError("corpus runner checkpoint is not a Stage 4 joint checkpoint")
    rotation = payload.get("corpus_rotation")
    if not isinstance(rotation, dict) or rotation.get("corpus_plan_digest") != plan["digest"]:
        raise ValueError("joint checkpoint is missing matching corpus-rotation provenance")
    total = math.ceil(len(plan["shards"]) / plan["chunk_size"])
    if rotation.get("total_chunks") != total:
        raise ValueError("checkpoint corpus chunk count disagrees with the pinned plan")
    return {"payload": payload, "rotation": rotation}


def _position_after(rotation: dict) -> tuple[int, int]:
    if rotation.get("cycle_complete") is True:
        return int(rotation["next_cycle"]), int(rotation["next_chunk"])
    if rotation.get("chunk_complete") is True:
        return int(rotation["cycle"]), int(rotation["next_chunk"])
    return int(rotation["cycle"]), int(rotation["corpus_chunk_index"])


def _load_state(state_path: Path, checkpoint_path: Path, plan: dict,
                stop_after_chunk: int) -> dict:
    total = math.ceil(len(plan["shards"]) / plan["chunk_size"])
    state_exists = state_path.exists()
    if state_exists:
        state = json.loads(state_path.read_text())
        if state.get("architecture_version") != ARCHITECTURE_VERSION:
            raise ValueError("rotation state architecture differs; use a new Stage 4 work directory")
        if state.get("corpus_plan_digest") != plan["digest"]:
            raise ValueError("rotation state belongs to a different corpus plan")
        saved_stop = int(state.get("stop_after_chunk", -2))
        state.setdefault("cycle", 0)
        state.setdefault("next_chunk", 0)
    else:
        saved_stop = stop_after_chunk
        state = {
            "architecture_version": ARCHITECTURE_VERSION,
            "corpus_plan_digest": plan["digest"],
            "cycle": 0,
            "next_chunk": 0,
            "stop_after_chunk": stop_after_chunk,
            "checkpoint": str(checkpoint_path.resolve()) if checkpoint_path.exists() else None,
        }

    if checkpoint_path.exists():
        info = _read_rotation_checkpoint(checkpoint_path, plan)
        checkpoint_pos = _position_after(info["rotation"])
        state_pos = (int(state["cycle"]), int(state["next_chunk"]))
        if checkpoint_pos < state_pos:
            raise ValueError("rotation state is ahead of its checkpoint; refusing possible lost updates")
        if checkpoint_pos > state_pos:
            state["cycle"], state["next_chunk"] = checkpoint_pos
        rotation = info["rotation"]
        at_cycle_boundary = (
            rotation.get("cycle_complete") is True
            and checkpoint_pos == (int(rotation.get("next_cycle", -1)), 0)
            and checkpoint_pos[0] > 0
        )
        checkpoint_stop = int(rotation.get("stop_after_chunk", -2))
        if (saved_stop != stop_after_chunk or checkpoint_stop != stop_after_chunk) and not at_cycle_boundary:
            raise ValueError("stop-after-chunk may change only at a completed cycle boundary")
        if at_cycle_boundary:
            state["stop_after_chunk"] = stop_after_chunk
        state["checkpoint"] = str(checkpoint_path.resolve())
    else:
        if int(state["cycle"]) != 0 or int(state["next_chunk"]) != 0:
            raise ValueError("rotation state requires a joint checkpoint that is missing")
        if saved_stop != stop_after_chunk:
            raise ValueError("stop-after-chunk may change only at a completed cycle boundary")

    if not 0 <= int(state["next_chunk"]) < total:
        raise ValueError("rotation state points outside the corpus")
    return state


def _train_command(args, index: int, cycle: int, directory: Path,
                   checkpoint_path: Path, output_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "experiments/heavy_flow/train_joint_force_flow.py"),
        "--config", str(Path(args.joint_config).resolve()),
        "--upstream-config", str(Path(args.upstream_config).resolve()),
        "--data-dir", str(directory),
        "--quarantine-path", str(directory / "mdcath_force_quarantine.json"),
        "--coord-quarantine-path", str(directory / "mdcath_coord_quarantine.json"),
        "--corpus-manifest", str(Path(args.plan).resolve()),
        "--corpus-chunk-index", str(index),
        "--corpus-cycle", str(cycle),
        "--corpus-stop-after-chunk", str(args.stop_after_chunk),
        "--steps", str(args.steps_per_chunk),
        "--batch-size", str(args.batch_size),
        "--output-dir", str(output_dir),
        "--device", args.device,
    ]
    if checkpoint_path.exists():
        command += ["--resume-joint-checkpoint", str(checkpoint_path)]
    else:
        command += ["--reuse-normalizer", str(Path(args.reuse_normalizer).resolve())]
    return command


def _run(args, plan: dict, joint_config: dict) -> None:
    work_dir = Path(args.work_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / str(joint_config["output"]["checkpoint_name"])
    state_path = work_dir / "state.json"
    total = math.ceil(len(plan["shards"]) / plan["chunk_size"])
    end = total if args.stop_after_chunk == -1 else min(total, args.stop_after_chunk + 1)
    effective_stop = end - 1

    state = _load_state(state_path, checkpoint_path, plan, effective_stop)
    index, cycle = int(state["next_chunk"]), int(state["cycle"])
    if index >= end:
        raise ValueError("saved next chunk exceeds this run limit; use the same stop-after-chunk setting")
    if index == 0 and args.chunk0_source:
        _seed_chunk0(work_dir, Path(args.chunk0_source).resolve(), plan)
    atomic_json(state_path, state)

    prep_args = argparse.Namespace(
        work_dir=str(work_dir), config=str(Path(args.precompute_config).resolve()),
        reserve_gb=args.reserve_gb, download_interval=args.download_interval,
        download_retries=args.download_retries, download_backoff=args.download_backoff,
        download_backoff_max=args.download_backoff_max,
        _downloader=ShardDownloader(args.download_interval, args.download_retries,
                                    args.download_backoff, args.download_backoff_max),
    )

    # A crash after the final checkpoint but before final cleanup can leave its
    # one speculative shard set behind. It is safe to remove at cycle boundary.
    if index == 0 and cycle > 0 and end < total:
        evict(work_dir, plan, end)

    print(json.dumps({
        "event": "rotation_start", "cycle": cycle, "next_chunk": index,
        "stop_after_chunk": effective_stop, "total_chunks": total,
        "checkpoint": str(checkpoint_path) if checkpoint_path.exists() else None,
        "work_dir": str(work_dir), "output_dir": str(output_dir),
    }), flush=True)

    ready_index = index
    ready = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        ready = pool.submit(prepare, prep_args, plan, index)
        while index < end:
            directory = ready.result()
            ready = None
            ready_index = None

            next_index = index + 1
            if next_index <= end and next_index < total:
                ready_index = next_index
                ready = pool.submit(prepare, prep_args, plan, next_index)

            print(json.dumps({
                "event": "train_chunk", "cycle": cycle, "chunk": index,
                "total_chunks": total, "steps": args.steps_per_chunk,
                "batch_size": args.batch_size,
            }), flush=True)
            env = {
                **os.environ,
                "OMP_NUM_THREADS": str(args.omp_threads),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
            subprocess.run(
                _train_command(args, index, cycle, directory, checkpoint_path, output_dir),
                cwd=ROOT, env=env, check=True,
            )
            info = _read_rotation_checkpoint(checkpoint_path, plan)
            rotation = info["rotation"]
            if (int(rotation.get("cycle", -1)) != cycle
                    or int(rotation.get("corpus_chunk_index", -1)) != index
                    or rotation.get("chunk_complete") is not True):
                raise ValueError("Stage 4 returned without a completed matching chunk checkpoint")

            if index == effective_stop:
                next_cycle, next_chunk = cycle + 1, 0
            else:
                next_cycle, next_chunk = cycle, index + 1
            state = {
                "architecture_version": ARCHITECTURE_VERSION,
                "corpus_plan_digest": plan["digest"],
                "cycle": next_cycle,
                "next_chunk": next_chunk,
                "stop_after_chunk": effective_stop,
                "checkpoint": str(checkpoint_path.resolve()),
                "last_completed_chunk": index,
                "last_completed_cycle": cycle,
            }
            atomic_json(state_path, state)
            evict(work_dir, plan, index)
            print(json.dumps({
                "event": "chunk_committed", "cycle": cycle, "chunk": index,
                "next_cycle": next_cycle, "next_chunk": next_chunk,
                "checkpoint": str(checkpoint_path),
            }), flush=True)
            index += 1

        # The one extra chunk is only a download buffer. Discard its raw H5s
        # after the last trained chunk, then restore chunk 0 for the next cycle.
        if end < total:
            if ready is None or ready_index != end:
                ready = pool.submit(prepare, prep_args, plan, end)
            ready.result()
            evict(work_dir, plan, end)
        prepare(prep_args, plan, 0)

    print(json.dumps({
        "event": "rotation_cycle_complete", "next_cycle": state["cycle"],
        "next_chunk": state["next_chunk"], "stop_after_chunk": effective_stop,
        "checkpoint": str(checkpoint_path), "chunk0_ready": True,
    }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="outputs/heavy_flow/stage3_v2/corpus_plan.json")
    parser.add_argument("--work-dir", default="data_rotation_stage4_joint_v4")
    parser.add_argument("--output-dir", default="outputs/heavy_flow/stage4_joint_v4_corpus")
    parser.add_argument(
        "--chunk0-source", default=None,
        help="Optional existing chunk-0 directory to hard-link before download; omitted by default",
    )
    parser.add_argument("--stop-after-chunk", type=int, default=5,
                        help="Inclusive zero-based last trained chunk; -1 means all plan chunks")
    parser.add_argument("--joint-config", default="configs/heavy_flow/stage4_joint.yaml")
    parser.add_argument("--upstream-config", default="configs/heavy_flow/stage3.yaml")
    parser.add_argument("--precompute-config", default="configs/heavy_flow/stage3.yaml",
                        help="Stage 3 architecture config used by the existing ESM-C precompute/cache path")
    parser.add_argument("--reuse-normalizer", default="outputs/heavy_flow/stage3/chunk_rotation_normalizer.json")
    parser.add_argument("--steps-per-chunk", type=int, default=None,
                        help="Defaults to training.steps in the joint config (currently 1000)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Defaults to training.batch_size in the joint config")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reserve-gb", type=float, default=100)
    parser.add_argument("--download-interval", type=float, default=5.0)
    parser.add_argument("--download-retries", type=int, default=8)
    parser.add_argument("--download-backoff", type=float, default=30.0)
    parser.add_argument("--download-backoff-max", type=float, default=600.0)
    parser.add_argument("--omp-threads", type=int, default=2)
    args = parser.parse_args()
    if args.stop_after_chunk < -1:
        parser.error("--stop-after-chunk must be -1 or a nonnegative index")
    if args.reserve_gb < 0 or args.omp_threads < 1:
        parser.error("reserve-gb must be nonnegative and omp-threads positive")

    os.chdir(ROOT)
    plan = load_plan(args.plan)
    joint_config = load_yaml(args.joint_config)
    total = math.ceil(len(plan["shards"]) / plan["chunk_size"])
    if args.stop_after_chunk >= total:
        parser.error(f"stop-after-chunk must be below the {total} available chunks")
    args.stop_after_chunk = total - 1 if args.stop_after_chunk == -1 else args.stop_after_chunk
    args.steps_per_chunk = int(args.steps_per_chunk or joint_config["training"]["steps"])
    args.batch_size = int(args.batch_size or joint_config["training"]["batch_size"])
    if args.steps_per_chunk < 1 or args.batch_size < 1:
        parser.error("steps-per-chunk and batch-size must be positive")

    # Fail before creating rotation state or downloading anything.
    from force_md.heavy_flow.checkpoint import load_normalizer_artifact
    load_normalizer_artifact(args.reuse_normalizer)
    lock_path = Path(args.work_dir) / ".rotation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args, plan, joint_config)


if __name__ == "__main__":
    main()
