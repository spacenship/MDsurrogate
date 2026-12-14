#!/usr/bin/env python3
"""Train the separate coordinate-only, sequence/geometry flow model on mdCATH chunks."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPT_DIR = ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_stage3_corpus import ShardDownloader, atomic_json, evict, slot

WORK_DIR = ROOT / "data_rotation_stage4_seqgeo_flow_only"
PLAN_PATH = ROOT / "outputs/heavy_flow/stage3_v2/corpus_plan.json"
TRAINER = ROOT / "experiments/heavy_flow/train_seqgeo_flow_only.py"
PYTHON = "/home/ubuntu/miniforge3/envs/esm3/bin/python"
CONFIG = ROOT / "configs/heavy_flow/stage4_seqgeo_flow_only.yaml"
SEQGEO_CONFIG = ROOT / "configs/heavy_flow/stage3.yaml"
RUN_DIR = ROOT / "outputs/heavy_flow/stage4_seqgeo_flow_only_batch4_micro2_gpu6_chunk0to5_20261016"
FIRST_CHUNK = 0
LAST_CHUNK = 5
STEPS_PER_CHUNK = 1000
BATCH_SIZE = 4
MICROBATCH_SIZE = 2
MAX_SAMPLE_RESIDUES = 350
GPU = "6"
RESERVE_GB = 100
DOWNLOAD_INTERVAL = 5.0
DOWNLOAD_RETRIES = 8
DOWNLOAD_BACKOFF = 30.0
DOWNLOAD_BACKOFF_MAX = 600.0


def log(event: str, **fields: object) -> None:
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **fields}
    print(json.dumps(record, sort_keys=True), flush=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_chunk(directory: Path, index: int, plan: dict) -> None:
    from force_md.heavy_flow.corpus_plan import chunk_entries

    manifest_path = directory / "mdcath_manifest.json"
    quarantine_path = directory / "mdcath_coord_quarantine.json"
    if not directory.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(f"corpus chunk {index} is not prepared: {directory}")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("corpus_plan_digest") != plan["digest"]
            or manifest.get("chunk_index") != index):
        raise RuntimeError(f"corpus chunk {index} manifest does not match the pinned plan")
    if not quarantine_path.is_file():
        raise FileNotFoundError(f"coordinate quarantine is missing: {quarantine_path}")
    for entry in chunk_entries(plan, index):
        shard = directory / Path(entry["path"]).name
        if not shard.is_file() or shard.stat().st_size != int(entry["size"]):
            raise RuntimeError(f"corpus chunk {index} is missing or has a truncated shard: {shard}")


def prepare_coordinate_chunk(args, plan: dict, index: int) -> Path:
    """Download, coordinate-audit, and sequence-cache one chunk without force audits."""
    from huggingface_hub import hf_hub_url
    from force_md.heavy_flow.corpus_plan import chunk_entries

    directory = slot(args.work_dir, index)
    directory.mkdir(parents=True, exist_ok=True)
    entries = chunk_entries(plan, index)
    log("chunk_prepare_start", chunk=index, directory=str(directory), shards=len(entries))
    manifest = directory / "mdcath_manifest.json"
    atomic_json(manifest, {
        "shards": entries,
        "repo_id": plan["repo_id"],
        "seed": plan["seed"],
        "revision": plan["revision"],
        "corpus_plan_digest": plan["digest"],
        "chunk_index": index,
    })

    for position, entry in enumerate(entries, start=1):
        target = directory / Path(entry["path"]).name
        temporary = target.with_suffix(".h5.part")
        if target.is_symlink() or temporary.is_symlink():
            raise ValueError(f"refusing symlink shard path: {target}")
        if target.is_file() and target.stat().st_size == int(entry["size"]):
            log("shard_ready", chunk=index, done=position, total=len(entries),
                domain=entry["domain"], reused=True)
            continue
        if shutil.disk_usage(directory).free < int(entry["size"]) + args.reserve_gb * 1e9:
            raise RuntimeError(
                "insufficient disk space for next shard plus reserve; current checkpoint retained"
            )
        url = hf_hub_url(
            plan["repo_id"], entry["path"], repo_type="dataset", revision=plan["revision"]
        )
        args._downloader.download(
            url, temporary, target, int(entry["size"]),
            chunk=index, domain=entry["domain"],
        )
        log("shard_ready", chunk=index, done=position, total=len(entries),
            domain=entry["domain"], reused=False)

    quarantine = directory / "mdcath_coord_quarantine.json"
    audit_stamp = directory / "mdcath_coord_audit_manifest.json"
    audit_identity = {
        "corpus_plan_digest": plan["digest"],
        "chunk_index": index,
        "shards": [{"path": entry["path"], "size": int(entry["size"])} for entry in entries],
    }
    audit_reused = False
    if quarantine.is_file() and audit_stamp.is_file():
        stamp = json.loads(audit_stamp.read_text())
        audit_reused = (
            stamp.get("identity") == audit_identity
            and stamp.get("quarantine_sha256") == _file_sha256(quarantine)
        )
    if not audit_reused:
        log("coordinate_audit_start", chunk=index, shards=len(entries))
        command = [
            PYTHON, str(ROOT / "scripts/audit_mdcath_coords.py"),
            "--data-dir", str(directory),
            "--out", str(quarantine),
            "--workers", str(args.audit_workers),
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"}
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        atomic_json(audit_stamp, {
            "identity": audit_identity,
            "quarantine_sha256": _file_sha256(quarantine),
        })
    log("coordinate_audit_ready", chunk=index, reused=audit_reused,
        quarantine=str(quarantine))

    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}:{ROOT / 'scripts'}",
    }
    precompute = [
        PYTHON, str(ROOT / "scripts/precompute_esmc.py"),
        "--config", str(args.seqgeo_config),
        "--data-dir", str(directory),
        "--domain-order-manifest", str(manifest),
        "--device", "cpu",
    ]
    subprocess.run(precompute, cwd=ROOT, env=env, check=True)
    _verify_chunk(directory, index, plan)
    log("chunk_ready", chunk=index, directory=str(directory))
    return directory


def read_checkpoint(path: Path) -> dict:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(payload, dict) or payload.get("stage") != "stage4_seqgeo_flow_only":
        raise RuntimeError("checkpoint is not from the separate force-free flow trainer")
    if payload.get("force_free_model") is not True:
        raise RuntimeError("checkpoint is not marked as a force-free model")
    decoder = payload.get("model_config", {}).get("flow_decoder", {})
    if decoder.get("use_physics_conditioning") is not False:
        raise RuntimeError("checkpoint has physics conditioning enabled")
    forbidden = (
        "predictor.", "force_head.", "force_adapter.", "force_gate.",
        "physics_tensor_product.", "physics_gate.",
    )
    bad = [key for key in payload.get("model_state", {}) if str(key).startswith(forbidden)]
    if bad:
        raise RuntimeError(f"force/physics weights found in flow-only checkpoint: {bad[:5]}")
    return payload


def next_chunk(checkpoint_path: Path, plan: dict, first_chunk: int, last_chunk: int) -> int:
    if not checkpoint_path.exists():
        return first_chunk
    payload = read_checkpoint(checkpoint_path)
    rotation = payload.get("corpus_rotation")
    if not isinstance(rotation, dict) or rotation.get("corpus_plan_digest") != plan["digest"]:
        raise RuntimeError("checkpoint does not match the pinned corpus plan")
    if (rotation.get("cycle") != 0
            or rotation.get("stop_after_chunk") != last_chunk):
        raise RuntimeError(
            f"checkpoint does not match the requested chunk {first_chunk}–{last_chunk} rotation"
        )
    if rotation.get("steps_per_chunk") != STEPS_PER_CHUNK:
        raise RuntimeError("checkpoint uses a different steps-per-chunk setting")
    if rotation.get("cycle_complete") is True:
        log("run_already_complete", global_step=payload.get("step"),
            checkpoint=str(checkpoint_path))
        return last_chunk + 1
    index = int(rotation["corpus_chunk_index"])
    if rotation.get("chunk_complete") is True:
        index = int(rotation["next_chunk"])
    if not first_chunk <= index <= last_chunk:
        raise RuntimeError(f"checkpoint points outside requested chunks: {index}")
    return index


def train_chunk(index: int, directory: Path, checkpoint_path: Path, plan: dict, args) -> dict:
    _verify_chunk(directory, index, plan)
    command = [
        PYTHON, str(TRAINER),
        "--config", str(args.config),
        "--seqgeo-config", str(args.seqgeo_config),
        "--data-dir", str(directory),
        "--coord-quarantine-path", str(directory / "mdcath_coord_quarantine.json"),
        "--corpus-manifest", str(args.plan),
        "--corpus-chunk-index", str(index),
        "--corpus-cycle", "0",
        "--corpus-stop-after-chunk", str(args.last_chunk),
        "--steps", str(args.steps_per_chunk),
        "--batch-size", str(args.batch_size),
        "--microbatch-size", str(args.microbatch_size),
        "--max-sample-residues", str(args.max_sample_residues),
        "--output-dir", str(args.output_dir),
        "--device", "cuda:0",
    ]
    if checkpoint_path.exists():
        command.extend(["--resume-checkpoint", str(checkpoint_path)])
    log(
        "train_chunk_start", chunk=index, command=command, gpu=int(args.gpu),
        objective="rectified_flow_mse", force_labels_used=False,
        force_modules_present=False, physics_conditioning=False,
        geometry_scale=0.0, max_sample_residues=args.max_sample_residues,
    )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": args.gpu,
        "OMP_NUM_THREADS": str(args.omp_threads),
        "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}:{ROOT / 'scripts'}",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    with (args.output_dir / "training.log").open("a", encoding="utf-8") as output:
        subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                       stderr=subprocess.STDOUT, check=True)
    payload = read_checkpoint(checkpoint_path)
    rotation = payload.get("corpus_rotation")
    if (not isinstance(rotation, dict)
            or rotation.get("corpus_plan_digest") != plan["digest"]
            or rotation.get("corpus_chunk_index") != index
            or rotation.get("cycle") != 0
            or rotation.get("step_in_chunk") != args.steps_per_chunk
            or rotation.get("chunk_complete") is not True):
        raise RuntimeError(f"checkpoint did not complete corpus chunk {index}")
    log("train_chunk_complete", chunk=index, global_step=payload.get("step"),
        checkpoint=str(checkpoint_path))
    return payload


def _run(args, plan: dict) -> None:
    from force_md.heavy_flow.corpus_plan import chunk_entries

    total = (len(plan["shards"]) + int(plan["chunk_size"]) - 1) // int(plan["chunk_size"])
    if args.first_chunk < 0 or args.first_chunk > args.last_chunk:
        raise ValueError("chunk range must satisfy 0 <= first-chunk <= last-chunk")
    if args.last_chunk >= total:
        raise ValueError(
            f"pinned corpus has only {total} chunks; requested through chunk {args.last_chunk}"
        )
    if not 1 <= args.steps_per_chunk or min(args.batch_size, args.microbatch_size) < 1:
        raise ValueError("steps, batch size, and microbatch size must be positive")
    if args.microbatch_size > args.batch_size:
        args.microbatch_size = args.batch_size
    if args.max_sample_residues is not None and args.max_sample_residues < 1:
        raise ValueError("max-sample-residues must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    metrics_path = args.output_dir / "metrics.jsonl"
    if not checkpoint_path.exists() and metrics_path.exists():
        raise FileExistsError(f"run has metrics but no checkpoint; refusing to overwrite: {args.output_dir}")
    index = next_chunk(checkpoint_path, plan, args.first_chunk, args.last_chunk)
    if index > args.last_chunk:
        log("run_complete", checkpoint=str(checkpoint_path))
        return
    # Recover a crash after a completed checkpoint was committed but before
    # its previous raw shard set was evicted.
    if index > args.first_chunk:
        evict(args.work_dir, plan, index - 1)

    log(
        "run_start", next_chunk=index, first_chunk=args.first_chunk,
        last_chunk=args.last_chunk,
        fresh_model=not checkpoint_path.exists(), steps_per_chunk=args.steps_per_chunk,
        batch_size=args.batch_size, microbatch_size=args.microbatch_size,
        gpu=int(args.gpu), objective="rectified_flow_mse",
        force_labels_used=False, force_modules_present=False,
        physics_conditioning=False, plan_digest=plan["digest"],
    )
    args._downloader = ShardDownloader(
        args.download_interval, args.download_retries,
        args.download_backoff, args.download_backoff_max,
    )

    # One preparation worker rotates between the current and next chunks while
    # the GPU trains. Only the raw HDF5 shards of a completed chunk are evicted.
    with ThreadPoolExecutor(max_workers=1) as pool:
        ready = pool.submit(prepare_coordinate_chunk, args, plan, index)
        while index <= args.last_chunk:
            directory = ready.result()
            ready = None
            if index + 1 <= args.last_chunk:
                ready = pool.submit(prepare_coordinate_chunk, args, plan, index + 1)
            train_chunk(index, directory, checkpoint_path, plan, args)
            evict(args.work_dir, plan, index)
            log("chunk_committed", chunk=index, next_chunk=index + 1,
                checkpoint=str(checkpoint_path))
            index += 1
        if ready is not None:
            raise RuntimeError("unexpected speculative chunk left after final chunk")
    log("run_complete", checkpoint=str(checkpoint_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=str(PLAN_PATH))
    parser.add_argument("--work-dir", default=str(WORK_DIR))
    parser.add_argument("--output-dir", default=str(RUN_DIR))
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--seqgeo-config", default=str(SEQGEO_CONFIG))
    parser.add_argument("--first-chunk", type=int, default=FIRST_CHUNK)
    parser.add_argument("--last-chunk", type=int, default=LAST_CHUNK)
    parser.add_argument("--steps-per-chunk", type=int, default=STEPS_PER_CHUNK)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--microbatch-size", type=int, default=MICROBATCH_SIZE)
    parser.add_argument("--max-sample-residues", type=int, default=MAX_SAMPLE_RESIDUES)
    parser.add_argument("--gpu", default=GPU)
    parser.add_argument("--reserve-gb", type=float, default=RESERVE_GB)
    parser.add_argument("--download-interval", type=float, default=DOWNLOAD_INTERVAL)
    parser.add_argument("--download-retries", type=int, default=DOWNLOAD_RETRIES)
    parser.add_argument("--download-backoff", type=float, default=DOWNLOAD_BACKOFF)
    parser.add_argument("--download-backoff-max", type=float, default=DOWNLOAD_BACKOFF_MAX)
    parser.add_argument("--audit-workers", type=int, default=12)
    parser.add_argument("--omp-threads", type=int, default=2)
    args = parser.parse_args()

    os.chdir(ROOT)
    args.plan = Path(args.plan).resolve()
    args.work_dir = Path(args.work_dir).resolve()
    args.output_dir = Path(args.output_dir).resolve()
    args.config = Path(args.config).resolve()
    args.seqgeo_config = Path(args.seqgeo_config).resolve()
    for path in (args.plan, args.config, args.seqgeo_config):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.reserve_gb < 0 or args.audit_workers < 1 or args.omp_threads < 1:
        parser.error("reserve-gb must be nonnegative; audit-workers and omp-threads must be positive")

    sys.path.insert(0, str(ROOT / "src"))
    from force_md.heavy_flow.corpus_plan import load_plan

    plan = load_plan(str(args.plan))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.work_dir / ".rotation.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another corpus rotation owns {lock_path}") from error
        _run(args, plan)


if __name__ == "__main__":
    main()
