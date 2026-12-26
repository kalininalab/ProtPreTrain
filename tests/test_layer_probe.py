import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

for _name in ("torch", "paper_probe"):  # this file tests bookkeeping only, so it also runs outside the probe container
    try:
        importlib.import_module(_name)
    except ImportError:
        sys.modules[_name] = types.SimpleNamespace(probe=None)


@pytest.fixture
def probe_run(tmp_path, monkeypatch):
    """layer_probe.main over a 3-layer cache, with the probe replaced by a counter that can be made to die."""
    import layer_probe

    monkeypatch.setattr(layer_probe, "load", lambda path: (np.zeros((4, 3, 2)), np.zeros((4, 2)), np.zeros(4)))
    for name in ("train", "val", "test"):
        (tmp_path / f"{name}.pt").touch()
    out = tmp_path / "paper_z_layers_ec.json"
    done = []

    def run(die_after=None):
        def probe(*args, **kwargs):
            if die_after is not None and len(done) >= die_after:
                raise KeyboardInterrupt  # stands in for the scheduler killing the job
            done.append(len(done))
            return {"test/f1max": 0.1 * len(done)}

        monkeypatch.setattr(layer_probe, "probe", probe)
        monkeypatch.setattr(
            sys, "argv", ["layer_probe.py", "--cache", str(tmp_path), "--task", "multilabel", "--out", str(out)]
        )
        layer_probe.main()

    return run, out, done


def test_resumes_after_a_kill(probe_run):
    """A killed run keeps the layers it finished, and the rerun probes only the rest."""
    run, out, done = probe_run
    with pytest.raises(KeyboardInterrupt):
        run(die_after=2)
    assert sorted(json.loads(out.read_text())["layers"]) == ["0", "1"]
    run()
    assert sorted(json.loads(out.read_text())["layers"]) == ["0", "1", "2", "last"]
    assert len(done) == 4  # layers 0 and 1 were not probed twice


def test_ignores_a_file_from_another_cache(probe_run, tmp_path):
    """A json left by a different cache is replaced, not continued."""
    run, out, done = probe_run
    out.write_text(json.dumps({"cache": "/somewhere/else", "n_layers": 3, "layers": {"0": {"test/f1max": 9.0}}}))
    run()
    assert len(done) == 4
    assert json.loads(out.read_text())["layers"]["0"]["test/f1max"] == 0.1
