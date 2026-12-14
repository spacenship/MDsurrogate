from __future__ import annotations

import importlib.util
from pathlib import Path

from force_md.heavy_flow.corpus_plan import build_plan, chunk_entries


def runner():
    path = Path(__file__).resolve().parents[2] / "scripts/run_stage4_joint_corpus.py"
    spec = importlib.util.spec_from_file_location("stage4_corpus_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan():
    return build_plan(
        [(f"data/mdcath_dataset_d{i}.h5", i + 10) for i in range(20)],
        repo_id="test/data", revision="fixed-sha", chunk_size=5,
    )


def test_chunk0_seed_reuses_only_size_matching_plan_files(tmp_path):
    module, corpus = runner(), plan()
    source = tmp_path / "source"
    source.mkdir()
    for entry in chunk_entries(corpus, 0):
        (source / Path(entry["path"]).name).write_bytes(b"x" * entry["size"])
    (source / "mdcath_dataset_not_in_plan.h5").write_bytes(b"unplanned")

    work = tmp_path / "work"
    linked = module._seed_chunk0(work, source, corpus)
    assert linked == len(chunk_entries(corpus, 0))
    for entry in chunk_entries(corpus, 0):
        target = work / "chunk_0000" / Path(entry["path"]).name
        assert target.stat().st_size == entry["size"]
        assert target.stat().st_ino == (source / target.name).stat().st_ino
    assert not (work / "chunk_0000" / "mdcath_dataset_not_in_plan.h5").exists()


def test_rotation_checkpoint_position_moves_to_chunk_then_next_cycle():
    module = runner()
    assert module._position_after({
        "cycle": 0, "corpus_chunk_index": 2, "chunk_complete": True,
        "cycle_complete": False, "next_chunk": 3,
    }) == (0, 3)
    assert module._position_after({
        "cycle": 0, "corpus_chunk_index": 5, "chunk_complete": True,
        "cycle_complete": True, "next_chunk": 0, "next_cycle": 1,
    }) == (1, 0)
    assert module._position_after({
        "cycle": 1, "corpus_chunk_index": 0, "chunk_complete": False,
        "cycle_complete": False, "next_chunk": 0,
    }) == (1, 0)


def test_stage4_checkpoint_rotation_metadata_restarts_next_cycle_at_chunk0():
    from experiments.heavy_flow.train_joint_force_flow import _corpus_rotation_payload

    corpus = plan()
    middle = _corpus_rotation_payload(corpus, 1, 1000, 1000, cycle=0, stop_after_chunk=2)
    assert middle["chunk_complete"] is True
    assert middle["cycle_complete"] is False
    assert (middle["next_cycle"], middle["next_chunk"]) == (0, 2)

    last = _corpus_rotation_payload(corpus, 2, 1000, 1000, cycle=0, stop_after_chunk=2)
    assert last["cycle_complete"] is True
    assert (last["next_cycle"], last["next_chunk"]) == (1, 0)


def test_stop_limit_can_expand_only_after_cycle_checkpoint(tmp_path):
    import json

    module, corpus = runner(), plan()
    state_path = tmp_path / "state.json"
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.touch()
    state_path.write_text(json.dumps({
        "architecture_version": module.ARCHITECTURE_VERSION,
        "corpus_plan_digest": corpus["digest"],
        "cycle": 1,
        "next_chunk": 0,
        "stop_after_chunk": 2,
    }))
    rotation = {
        "cycle": 0, "corpus_chunk_index": 2, "chunk_complete": True,
        "cycle_complete": True, "next_chunk": 0, "next_cycle": 1,
        "stop_after_chunk": 2,
    }
    module._read_rotation_checkpoint = lambda _path, _plan: {"rotation": rotation}

    state = module._load_state(state_path, checkpoint_path, corpus, stop_after_chunk=3)
    assert state["stop_after_chunk"] == 3
    assert (state["cycle"], state["next_chunk"]) == (1, 0)


def test_stop_limit_cannot_change_mid_cycle(tmp_path):
    import json
    import pytest

    module, corpus = runner(), plan()
    state_path = tmp_path / "state.json"
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.touch()
    state_path.write_text(json.dumps({
        "architecture_version": module.ARCHITECTURE_VERSION,
        "corpus_plan_digest": corpus["digest"],
        "cycle": 0,
        "next_chunk": 0,
        "stop_after_chunk": 2,
    }))
    rotation = {
        "cycle": 0, "corpus_chunk_index": 0, "chunk_complete": False,
        "cycle_complete": False, "next_chunk": 0, "next_cycle": 0,
        "stop_after_chunk": 2,
    }
    module._read_rotation_checkpoint = lambda _path, _plan: {"rotation": rotation}

    with pytest.raises(ValueError, match="completed cycle boundary"):
        module._load_state(state_path, checkpoint_path, corpus, stop_after_chunk=3)
