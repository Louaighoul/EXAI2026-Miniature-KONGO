"""Running participant decoders safely (closes loopholes 1 and 3 of the red-team report, see
docs/CHALLENGE.md §12).

decode() is the only participant code that touches the scored result. It runs:

* in a **separate process**, on CPU, with a **time limit** (AuditConfig.decode_seconds);
* in a **fresh folder** that contains only the participant module and the artifact, so nothing else
  of the organisers' machine (the reference checkpoint, the evaluation set) sits next to it;
* behind a **runtime guard** (sys.addaudithook) that refuses to open files outside that folder (reads are
  also allowed in the Python installation and the official `src/` package; writes only in the folder),
  and refuses network access, subprocesses, ctypes, and imports outside ALLOWED_IMPORTS;
* after a **static check** of the module's imports and of dynamic-execution builtins.

The decoded result comes back as a torch file loaded with weights_only=True (no code execution).
"""
from __future__ import annotations

import ast
import re
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from .guard import os_sandbox, resource_limits

REPO = Path(__file__).resolve().parents[1]

ALLOWED_IMPORTS = frozenset({
    "__future__", "numpy", "torch",
    "math", "cmath", "struct", "array", "zlib", "lzma", "bz2", "gzip", "base64", "binascii",
    "json", "io", "os", "pathlib", "re", "itertools", "functools", "operator", "collections", "typing",
    "dataclasses", "enum", "abc", "hashlib", "copy", "time", "random", "heapq", "bisect", "warnings",
})
# Official packages: only the model code, the loss helper, the move map and the pool type. Not allowed:
# anything that generates chess moves or positions (python-chess, the organisers' data and self-play code):
# the only training data is the official pool (rule R2). No compression helpers are provided.
ALLOWED_OFFICIAL = frozenset({
    "src", "src.model", "src.model.chessformer", "src.model.gab", "src.model.heads", "src.train", "src.train.losses",
    "src.data", "src.data.movemap",
    "challenge", "challenge.pool", "challenge.spec",
})
DECODE_MAX_FILE_BYTES = 1 << 30          # the decoded weights file: ~114 MB in fp32
DECODE_MAX_MEMORY_BYTES = 16 << 30       # Linux only (address space)
FORBIDDEN_CALLS = frozenset({"exec", "eval", "compile", "__import__", "breakpoint", "vars", "globals", "locals"})
# Introspection: reaching into closures, frames, code objects or object internals (for example to get past
# the counted view that compress() receives). Forbidden as attributes and as getattr/setattr/... names.
FORBIDDEN_ATTRS = frozenset({
    "__closure__", "cell_contents", "__globals__", "__code__", "__defaults__", "__kwdefaults__", "__dict__",
    "__class__", "__bases__", "__mro__", "__subclasses__", "__getattribute__", "__self__", "__func__",
    "__wrapped__", "__reduce__", "__reduce_ex__", "__builtins__", "__loader__", "__spec__",
    "f_globals", "f_locals", "f_back", "f_builtins", "f_code", "gi_frame", "gi_code", "cr_frame", "cr_code",
    "ag_frame", "tb_frame", "tb_next", "__traceback__",
})
# process, environment and native-code APIs (the runtime guard blocks them too; this rejects them up front)
FORBIDDEN_ATTRS |= frozenset({
    "system", "popen", "fork", "forkpty", "kill", "killpg", "posix_spawn", "posix_spawnp",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "environ", "environb", "putenv", "unsetenv", "symlink", "cpp_extension", "load_library", "hub",
    "_getframe", "settrace", "setprofile",
    # module internals and interpreter access (os.sys is sys; numpy.ctypeslib hands out ctypes)
    "sys", "modules", "builtins", "ctypeslib", "__import__", "_C", "jit",
    # native file access that bypasses Python's audit events (numpy's tofile/fromfile and np.save/np.load do not)
    "from_file", "PyTorchFileWriter", "PyTorchFileReader",
    # forward/backward hooks on the official model (the audit uses them)
    "register_forward_pre_hook", "register_forward_hook", "_forward_pre_hooks", "_forward_hooks",
    "_backward_hooks", "_global_forward_pre_hooks", "_global_forward_hooks",
})
ARTIFACT_MAX_FILES = 16
ARTIFACT_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
REFLECTION_CALLS = frozenset({"getattr", "hasattr"})
FORBIDDEN_BUILTINS = frozenset({"setattr", "delattr"})
# loading pickled data executes code: these keywords must not be set to anything but the safe value
SAFE_KEYWORDS = {"weights_only": True, "allow_pickle": False}
# attribute assignment on an imported module or class is monkeypatching official or library code;
# only these prefixes may be assigned (determinism settings)
ASSIGNABLE_PREFIXES = ("torch.backends.",)
REVIEW_CONSTANT_BYTES = 4096          # a string/bytes constant longer than this is flagged for review
REVIEW_LITERAL_ITEMS = 1024           # a list/tuple/set/dict literal with more items than this is flagged


def module_allowed(name: str) -> bool:
    top = name.split(".")[0]
    if top in ("src", "challenge"):
        return name in ALLOWED_OFFICIAL
    return top in ALLOWED_IMPORTS


class SandboxError(RuntimeError):
    pass


def static_check(path: str | Path) -> list[str]:
    """Problems found in the participant module's source (empty list = fine)."""
    src = Path(path).read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    problems = []
    imported, modules = set(), set()
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {(a.asname or a.name).split(".")[0] for a in node.names}
            modules |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {a.asname or a.name for a in node.names}

    def dotted(node) -> str | None:
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            return ".".join([node.id] + parts[::-1])
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods = [node.module]
            if node.module.split(".")[0] in ("src", "challenge"):
                # "from src.model import gab": a name that is itself a module is checked as a module
                base = REPO.joinpath(*node.module.split("."))
                mods += [f"{node.module}.{a.name}" for a in node.names
                         if (base / f"{a.name}.py").is_file() or (base / a.name).is_dir()]
        elif isinstance(node, ast.ImportFrom):
            mods = ["<relative import>"]
        else:
            mods = []
        for m in mods:
            if not module_allowed(m):
                problems.append(f"import of '{m}' is not allowed (see challenge/sandbox.py: ALLOWED_IMPORTS, "
                                f"ALLOWED_OFFICIAL)")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            problems.append(f"call to {node.func.id}() is not allowed")
        if isinstance(node, (ast.Name, ast.Attribute)) and \
                (node.id if isinstance(node, ast.Name) else node.attr) in ("attrgetter", "methodcaller"):
            problems.append("operator.attrgetter / methodcaller are not allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in FORBIDDEN_ATTRS:
            problems.append(f"the string {node.value!r} is not allowed")
        if isinstance(node, ast.Attribute) and (node.attr in FORBIDDEN_ATTRS or node.attr.startswith("_pool")):
            problems.append(f"use of .{node.attr} is not allowed")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
            problems.append(f"call to {node.func.id}() is not allowed")
        if isinstance(node, ast.keyword) and node.arg in SAFE_KEYWORDS:
            if not (isinstance(node.value, ast.Constant) and node.value.value is SAFE_KEYWORDS[node.arg]):
                problems.append(f"{node.arg}= may only be {SAFE_KEYWORDS[node.arg]} (loading pickled data runs code)")
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for t in targets:
                for el in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                    name = dotted(el) if isinstance(el, ast.Attribute) else None
                    if name and name.split(".")[0] in imported and not name.startswith(ASSIGNABLE_PREFIXES):
                        problems.append(f"assigning {name} changes an imported module or class: not allowed")
        if isinstance(node, ast.Name) and node.id in REFLECTION_CALLS | FORBIDDEN_BUILTINS:
            parent_ok = any(isinstance(c, ast.Call) and c.func is node for c in calls)
            if not parent_ok:
                problems.append(f"{node.id} may only be called directly, not passed around")
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in modules:
            problems.append(f"aliasing the module {node.value.id} is not allowed (import it under the name you want)")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in REFLECTION_CALLS:
            name = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                problems.append(f"{node.func.id}() needs a literal attribute name")
            elif name.value in FORBIDDEN_ATTRS or name.value.startswith("__"):
                problems.append(f"{node.func.id}(..., {name.value!r}) is not allowed")
        if isinstance(node, ast.Name) and node.id in ("__builtins__", "importlib"):
            problems.append(f"use of {node.id} is not allowed")
    return problems


_RUNNER = r'''
import os, sys
work, module, artifact, out, repo = sys.argv[1:6]
sys.path.insert(0, repo)
import numpy, torch                                     # imported before the guard
import torch.nn, torch.nn.functional                    # noqa: E401
import src.model.chessformer                            # official model code
import importlib.util
from challenge.guard import install, system_read_roots
install(read_roots=[work] + system_read_roots(repo), write_roots=[work],
        allowed_imports=sys.argv[6].split(","), official_modules=sys.argv[7].split(","))
spec = importlib.util.spec_from_file_location("_submission_decoder", module)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
config, sd = mod.decode(__import__("pathlib").Path(artifact))
if not isinstance(config, dict) or not isinstance(sd, dict) or not all(torch.is_tensor(v) for v in sd.values()):
    raise TypeError("decode() must return (config dict, state dict of tensors)")
torch.save({"config": dict(config), "state_dict": {k: v.detach().cpu().contiguous() for k, v in sd.items()}}, out)
'''


def review_flags(path: str | Path) -> list[str]:
    """Things a person should look at (not failures): data embedded in the code. submission.py may hold
    code and small constants, never training data (positions, moves, games, outputs of other models)."""
    tree = ast.parse(Path(path).read_text())
    flags = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)) and len(node.value) > REVIEW_CONSTANT_BYTES:
            flags.append(f"line {node.lineno}: a {type(node.value).__name__} constant of {len(node.value):,} characters")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and len(node.elts) > REVIEW_LITERAL_ITEMS:
            flags.append(f"line {node.lineno}: a literal with {len(node.elts):,} items")
        elif isinstance(node, ast.Dict) and len(node.keys) > REVIEW_LITERAL_ITEMS:
            flags.append(f"line {node.lineno}: a dict literal with {len(node.keys):,} items")
    return flags


def artifact_problems(artifact_dir: str | Path) -> list[str]:
    """The artifact must be a flat folder of at most ARTIFACT_MAX_FILES regular files with plain names: no
    sub-folders, links or empty folders (names, folders and timestamps would carry bytes that are not counted)."""
    a = Path(artifact_dir)
    if not a.is_dir() or a.is_symlink():
        return ["artifact/ is missing or not a plain folder"]
    entries = list(a.iterdir())
    problems = []
    if len(entries) > ARTIFACT_MAX_FILES:
        problems.append(f"artifact/ holds {len(entries)} entries (cap {ARTIFACT_MAX_FILES})")
    for e in entries:
        if e.is_symlink() or not e.is_file():
            problems.append(f"artifact/{e.name}: only plain files are allowed (no folders or links)")
        elif not ARTIFACT_NAME.match(e.name):
            problems.append(f"artifact/{e.name}: file names may use letters, digits, '.', '_', '-' (64 at most)")
    return problems


def submission_bytes(module: str | Path, artifact_dir: str | Path) -> int:
    """Scored size: every byte the decoder can see (its module and the artifact folder)."""
    files = [p for p in Path(artifact_dir).rglob("*") if p.is_file()]
    return sum(p.stat().st_size for p in files) + Path(module).stat().st_size


def decode_sandboxed(module: str | Path, artifact_dir: str | Path, timeout: float = 300.0) -> tuple[dict, dict]:
    """Run module.decode(artifact) in an isolated process. -> (config, state_dict)."""
    problems = static_check(module) + artifact_problems(artifact_dir)
    if problems:
        raise SandboxError("; ".join(problems))
    with tempfile.TemporaryDirectory(prefix="decode_") as tmp:
        work = Path(tmp)
        shutil.copyfile(module, work / "submission.py")
        (work / "artifact").mkdir()
        for f in sorted(Path(artifact_dir).iterdir()):           # contents only: no timestamps, no folders
            shutil.copyfile(f, work / "artifact" / f.name)
        out = work / "decoded.pt"
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "HOME", "USERPROFILE", "TEMP", "TMP")}
        env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"})
        cmd = [sys.executable, "-I", "-c", _RUNNER, str(work), str(work / "submission.py"), str(work / "artifact"),
               str(out), str(REPO), ",".join(sorted(ALLOWED_IMPORTS)), ",".join(sorted(ALLOWED_OFFICIAL))]
        cmd = os_sandbox(cmd, [str(REPO / "src"), str(REPO / "challenge")], [str(work)], gpu=False)
        try:
            p = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout,
                               preexec_fn=resource_limits(DECODE_MAX_FILE_BYTES, DECODE_MAX_MEMORY_BYTES)
                               if os.name == "posix" else None)
        except subprocess.TimeoutExpired as e:
            raise SandboxError(f"decode() exceeded the time limit of {timeout:.0f}s") from e
        if p.returncode != 0 or not out.exists():
            tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
            raise SandboxError("decode() failed: " + " | ".join(tail))
        d = torch.load(out, map_location="cpu", weights_only=True)
    bad = [k for k, v in d["state_dict"].items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        raise SandboxError(f"decoded weights hold NaN or infinite values: {bad[:5]}")
    return d["config"], d["state_dict"]


def describe() -> dict:
    return {"allowed_imports": sorted(ALLOWED_IMPORTS), "allowed_official_modules": sorted(ALLOWED_OFFICIAL),
            "forbidden_calls": sorted(FORBIDDEN_CALLS)}


if __name__ == "__main__":
    print(json.dumps(describe(), indent=1))
