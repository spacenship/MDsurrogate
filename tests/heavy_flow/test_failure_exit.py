"""Failure reporting must precede potentially blocking DDP/thread cleanup."""
import os
import subprocess
import sys
from types import SimpleNamespace
import pytest
from experiments.heavy_flow import train_physics_chunks as entry


def test_ddp_failure_exits_without_cleanup():
    code = '''
from experiments.heavy_flow.physics_runtime import report_training_failure
try:
    try:
        raise ValueError("rank-specific fixture failure")
    except Exception:
        report_training_failure(phase="test", step=5196)
finally:
    print("UNSAFE_CLEANUP_REACHED", flush=True)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                            text=True, timeout=30,
                            env={**os.environ, 'WORLD_SIZE': '2', 'RANK': '1'})
    assert result.returncode == 1
    assert 'rank-specific fixture failure' in result.stderr
    assert '"rank": "1"' in result.stderr
    assert '5196' in result.stderr
    assert 'UNSAFE_CLEANUP_REACHED' not in result.stdout


@pytest.mark.parametrize('fail', [False, True])
def test_main_only_destroys_group_on_success(monkeypatch, fail):
    monkeypatch.setenv('WORLD_SIZE', '1')
    monkeypatch.setattr(entry, '_parse_args', lambda: SimpleNamespace(device='cpu'))
    calls = []
    def run(args):
        if fail:
            raise ValueError('fixture')
    monkeypatch.setattr(entry, '_run', run)
    monkeypatch.setattr(entry.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(entry.dist, 'destroy_process_group', lambda: calls.append('destroy'))
    if fail:
        with pytest.raises(ValueError, match='fixture'):
            entry.main()
        assert not calls
    else:
        entry.main()
        assert calls == ['destroy']
