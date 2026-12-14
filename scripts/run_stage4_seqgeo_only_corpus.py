#!/usr/bin/env python3
"""Train a fresh Stage 4 joint model whose flow decoder omits physics latents."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "data_rotation_stage4_joint_v4"
PLAN_PATH = ROOT / "outputs/heavy_flow/stage3_v2/corpus_plan.json"
NORMALIZER = ROOT / "outputs/heavy_flow/stage3/chunk_rotation_normalizer.json"
TRAINER = ROOT / "experiments/heavy_flow/train_joint_force_flow.py"
PYTHON = "/home/ubuntu/miniforge3/envs/esm3/bin/python"
CONFIG = ROOT / "configs/heavy_flow/stage4_joint_seqgeo_only.yaml"
UPSTREAM_CONFIG = ROOT / "configs/heavy_flow/stage3.yaml"
RUN_DIR = ROOT / "outputs/heavy_flow/stage4_joint_v4_seqgeo_only_batch4_micro2_gpu7_chunk2to5_20261016"
FIRST_CHUNK = 2
LAST_CHUNK = 5
STEPS_PER_CHUNK = 1000
MAX_SAMPLE_RESIDUES = 350
GPU = "7"


def log(event: str, **fields: object) -> None:
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **fields}
    print(json.dumps(record, sort_keys=True), flush=True)


def verify_ready_chunk(index: int, plan: dict) -> Path:
    from force_md.heavy_flow.corpus_plan import chunk_entries

    directory = WORK_DIR / f"chunk_{index:04d}"
    manifest_path = directory / "mdcath_manifest.json"
    if not directory.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(f"corpus chunk {index} is not prepared: {directory}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("corpus_plan_digest") != plan["digest"] or manifest.get("chunk_index") != index:
        raise RuntimeError(f"corpus chunk {index} manifest does not match the pinned plan")
    for entry in chunk_entries(plan, index):
        shard = directory / Path(entry["path"]).name
        if not shard.is_file() or shard.stat().st_size != int(entry["size"]):
            raise RuntimeError(f"corpus chunk {index} is missing or has a truncated shard: {shard}")
    return directory


def read_checkpoint(path: Path) -> dict:
    import torch
    from force_md.heavy_flow.checkpoint import validate_checkpoint

    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    validate_checkpoint(payload, require_trained=True)
    if payload.get("stage") != "stage4_joint_force_flow":
        raise RuntimeError("checkpoint is not a Stage 4 joint checkpoint")
    config = payload.get("joint_config", {})
    if config.get("flow", {}).get("use_physics_conditioning", True):
        raise RuntimeError("checkpoint has physics conditioning enabled")
    return payload


def next_chunk(path: Path, plan: dict) -> int:
    if not path.exists():
        return FIRST_CHUNK
    payload = read_checkpoint(path)
    rotation = payload.get("corpus_rotation")
    if not isinstance(rotation, dict) or rotation.get("corpus_plan_digest") != plan["digest"]:
        raise RuntimeError("checkpoint does not match the pinned corpus plan")
    if rotation.get("cycle") != 0 or rotation.get("stop_after_chunk") != LAST_CHUNK:
        raise RuntimeError("checkpoint does not match the requested chunk 2–5 rotation")
    if rotation.get("steps_per_chunk") != STEPS_PER_CHUNK:
        raise RuntimeError("checkpoint uses a different steps-per-chunk setting")
    if rotation.get("cycle_complete") is True:
        log("run_already_complete", global_step=payload.get("step"), checkpoint=str(path))
        return LAST_CHUNK + 1
    index = int(rotation["corpus_chunk_index"])
    if rotation.get("chunk_complete") is True:
        index = int(rotation["next_chunk"])
    if not FIRST_CHUNK <= index <= LAST_CHUNK:
        raise RuntimeError(f"checkpoint points outside requested chunks: {index}")
    return index


def train_chunk(index: int, checkpoint_path: Path, plan: dict) -> dict:
    directory = verify_ready_chunk(index, plan)
    command = [
        PYTHON, str(TRAINER),
        "--config", str(CONFIG),
        "--upstream-config", str(UPSTREAM_CONFIG),
        "--data-dir", str(directory),
        "--quarantine-path", str(directory / "mdcath_force_quarantine.json"),
        "--coord-quarantine-path", str(directory / "mdcath_coord_quarantine.json"),
        "--corpus-manifest", str(PLAN_PATH),
        "--corpus-chunk-index", str(index),
        "--corpus-cycle", "0",
        "--corpus-stop-after-chunk", str(LAST_CHUNK),
        "--steps", str(STEPS_PER_CHUNK),
        "--batch-size", "4",
        "--microbatch-size", "2",
        "--max-sample-residues", str(MAX_SAMPLE_RESIDUES),
        "--output-dir", str(RUN_DIR),
        "--device", "cuda:0",
    ]
    if checkpoint_path.exists():
        command.extend(["--resume-joint-checkpoint", str(checkpoint_path)])
    else:
        command.extend(["--reuse-normalizer", str(NORMALIZER)])
    log("train_chunk_start", chunk=index, command=command, gpu=int(GPU),
        lambda_flow=1.0, lambda_force=1.0, geometry_scale=0.0,
        use_physics_conditioning=False, max_sample_residues=MAX_SAMPLE_RESIDUES)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": GPU,
        "OMP_NUM_THREADS": "2",
        "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}:{ROOT / 'scripts'}",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    with (RUN_DIR / "training.log").open("a", encoding="utf-8") as output:
        subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                       stderr=subprocess.STDOUT, check=True)
    payload = read_checkpoint(checkpoint_path)
    rotation = payload.get("corpus_rotation")
    if (not isinstance(rotation, dict)
            or rotation.get("corpus_plan_digest") != plan["digest"]
            or rotation.get("corpus_chunk_index") != index
            or rotation.get("cycle") != 0
            or rotation.get("step_in_chunk") != STEPS_PER_CHUNK
            or rotation.get("chunk_complete") is not True):
        raise RuntimeError(f"checkpoint did not complete corpus chunk {index}")
    log("train_chunk_complete", chunk=index, global_step=payload.get("step"),
        checkpoint=str(checkpoint_path))
    return payload


def main() -> None:
    os.chdir(ROOT)
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from force_md.heavy_flow.corpus_plan import load_plan

    for path in (CONFIG, UPSTREAM_CONFIG, NORMALIZER, PLAN_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    plan = load_plan(str(PLAN_PATH))
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = RUN_DIR / "checkpoint.pt"
    if not checkpoint_path.exists() and (RUN_DIR / "metrics.jsonl").exists():
        raise FileExistsError(f"run has metrics but no checkpoint; refusing to overwrite: {RUN_DIR}")

    lock_path = WORK_DIR / ".rotation.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another corpus rotation owns {lock_path}") from error
        index = next_chunk(checkpoint_path, plan)
        log("run_start", next_chunk=index, last_chunk=LAST_CHUNK,
            fresh_model=not checkpoint_path.exists(), steps_per_chunk=STEPS_PER_CHUNK,
            batch_size=4, microbatch_size=2, gpu=int(GPU), lambda_flow=1.0,
            lambda_force=1.0, use_physics_conditioning=False,
            plan_digest=plan["digest"])
        for chunk_index in range(index, LAST_CHUNK + 1):
            train_chunk(chunk_index, checkpoint_path, plan)
        log("run_complete", checkpoint=str(checkpoint_path))


if __name__ == "__main__":
    main()
