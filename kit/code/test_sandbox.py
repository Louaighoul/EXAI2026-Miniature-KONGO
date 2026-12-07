"""The sandboxed decoder closes the red-team loopholes (docs/CHALLENGE.md §12)."""
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from challenge.sandbox import SandboxError, decode_sandboxed, static_check, submission_bytes

HONEST = '''
import json
from pathlib import Path
import numpy as np
import torch

def decode(artifact_dir):
    d = np.load(Path(artifact_dir) / "w.npz")
    return json.loads((Path(artifact_dir) / "config.json").read_text()), {k: torch.from_numpy(d[k]) for k in d.files}
'''


def make(tmp_path, body, name="sub"):
    sub = tmp_path / name
    (sub / "artifact").mkdir(parents=True)
    np.savez(sub / "artifact" / "w.npz", a=np.arange(6, dtype=np.float32).reshape(2, 3))
    (sub / "artifact" / "config.json").write_text('{"d_model": 8}')
    (sub / "submission.py").write_text(textwrap.dedent(body))
    return sub


def test_honest_decoder_runs(tmp_path):
    sub = make(tmp_path, HONEST)
    cfg, sd = decode_sandboxed(sub / "submission.py", sub / "artifact")
    assert cfg == {"d_model": 8} and torch.equal(sd["a"], torch.arange(6.0).view(2, 3))
    size = submission_bytes(sub / "submission.py", sub / "artifact")
    assert size == sum(p.stat().st_size for p in sub.rglob("*") if p.is_file())


def test_reading_the_reference_weights_is_blocked(tmp_path):
    """Loophole 1: a loader that opens a file outside its own folder (e.g. the target checkpoint)."""
    secret = tmp_path / "reference.pt"
    torch.save({"w": torch.ones(3)}, secret)
    sub = make(tmp_path, HONEST.replace('def decode(artifact_dir):',
                                         f'def decode(artifact_dir):\n    torch.load(r"{secret}")'))
    with pytest.raises(SandboxError, match="reading outside"):
        decode_sandboxed(sub / "submission.py", sub / "artifact")


def test_relative_paths_cannot_escape(tmp_path):
    sub = make(tmp_path, HONEST.replace('def decode(artifact_dir):',
                                         'def decode(artifact_dir):\n    open(Path(artifact_dir) / ".." / ".." / "x.txt").read()'))
    (tmp_path / "x.txt").write_text("secret")
    with pytest.raises(SandboxError):
        decode_sandboxed(sub / "submission.py", sub / "artifact")


def test_chess_and_dynamic_code_are_rejected(tmp_path):
    """Loophole 2/3: move generation (python-chess) and dynamic execution are not allowed in the decoder."""
    assert any("chess" in p for p in static_check(make(tmp_path, "import chess\n" + HONEST, "a") / "submission.py"))
    assert any("exec" in p for p in static_check(make(tmp_path, HONEST + "\nexec('1')\n", "b") / "submission.py"))
    assert any("importlib" in p for p in static_check(make(tmp_path, "import importlib\n" + HONEST, "c") / "submission.py"))
    sub = make(tmp_path, "import chess\n" + HONEST, "d")
    with pytest.raises(SandboxError, match="not allowed"):
        decode_sandboxed(sub / "submission.py", sub / "artifact")


def test_runtime_guard_catches_hidden_imports(tmp_path):
    """Even if the static check is fooled, the runtime guard refuses the import."""
    body = HONEST.replace('def decode(artifact_dir):',
                          'def decode(artifact_dir):\n    getattr(__import__("builtins"), "__imp" + "ort__")("chess")')
    sub = make(tmp_path, body)
    (sub / "submission.py").write_text(body.replace('__import__("builtins")', 'globals()["__built" + "ins__"]'))
    with pytest.raises(SandboxError):
        decode_sandboxed(sub / "submission.py", sub / "artifact")


def test_time_limit(tmp_path):
    sub = make(tmp_path, HONEST.replace('def decode(artifact_dir):', 'def decode(artifact_dir):\n    import time\n    time.sleep(30)'))
    with pytest.raises(SandboxError, match="time limit"):
        decode_sandboxed(sub / "submission.py", sub / "artifact", timeout=5)


def test_network_is_blocked(tmp_path):
    body = HONEST.replace('def decode(artifact_dir):',
                          'def decode(artifact_dir):\n    import socket\n    socket.create_connection(("1.1.1.1", 80), timeout=1)')
    sub = make(tmp_path, body)
    with pytest.raises(SandboxError):
        decode_sandboxed(sub / "submission.py", sub / "artifact")
