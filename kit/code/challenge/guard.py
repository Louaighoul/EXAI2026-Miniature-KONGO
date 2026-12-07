"""Runtime guard for participant code: the decoder sandbox and the audit worker install it in their own
process, after the official modules are imported and before any participant code is loaded.

IMPORTANT: an audit hook only sees what Python reports. Some native functions (for example
torch.from_file, torch._C.PyTorchFileWriter) open files without a Python event, so this guard is a second
line, not a sandbox. On the audit and scoring machines, also run every participant process inside an
operating-system sandbox: set MINIATURE_SANDBOX=require and install bubblewrap (bwrap); see os_sandbox().

It refuses, for the rest of the process's life (an audit hook cannot be removed):
  * opening a file outside the read roots (reading) or the write roots (writing);
  * network access, subprocesses, os.system / exec / spawn / fork / kill, ctypes;
  * importing a module outside the allowed set.
Everything the guard needs is bound when it is installed, so later changes to os, os.path or sys made by
participant code cannot weaken it.
"""
from __future__ import annotations

import os
import sys

BLOCKED_EVENTS = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                  "os.forkpty", "os.kill", "os.killpg", "ctypes.", "winreg.", "webbrowser.", "pty.", "shutil.",
                  "os.chmod", "os.chown", "os.remove", "os.rmdir", "os.rename", "os.symlink", "os.link",
                  "os.truncate", "os.putenv", "os.unsetenv", "sys.setprofile", "sys.settrace",
                  "object.__setattr__", "object.__delattr__", "code.__new__")
OFFICIAL_PACKAGES = ("challenge", "src")
# Modules that give network, process, native-code or introspection powers. Libraries such as torch import
# other standard modules lazily (on first use, after the guard is installed), so the guard refuses only
# these; which modules PARTICIPANT code may import is decided by the stricter code check (sandbox.static_check).
DANGEROUS_MODULES = frozenset({
    "subprocess", "socket", "ssl", "ctypes", "_ctypes", "cffi", "multiprocessing", "pty", "pdb", "code", "codeop",
    "runpy", "webbrowser", "http", "urllib", "urllib3", "requests", "ftplib", "smtplib", "poplib", "imaplib",
    "telnetlib", "xmlrpc", "asyncio", "selectors", "inspect", "gc", "marshal", "shelve", "dill", "cloudpickle",
    "chess", "shutil", "tempfile", "glob", "importlib", "zipimport", "pkgutil", "sysconfig",
})


def install(read_roots, write_roots, allowed_imports, official_modules, allow_import_of_loaded=True) -> None:
    realpath, fsdecode, sep = os.path.realpath, os.fsdecode, os.sep
    write = tuple(realpath(p) for p in write_roots if p)
    read = tuple(realpath(p) for p in read_roots if p) + write
    allowed, official = frozenset(allowed_imports), frozenset(official_modules)
    preloaded = frozenset(m.split(".")[0] for m in sys.modules) if allow_import_of_loaded else frozenset()
    modules = sys.modules
    blocked = BLOCKED_EVENTS
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    official_pkgs = OFFICIAL_PACKAGES
    dangerous = DANGEROUS_MODULES

    def under(p, roots):
        return any(p == r or p.startswith(r + sep) for r in roots)

    def guard(event, args):
        if event == "open":
            path, mode = args[0], args[1]
            if isinstance(path, int):
                return
            p = realpath(fsdecode(path))
            if mode is None:   # os.open: the access mode is in the flags
                writing = bool(len(args) > 2 and isinstance(args[2], int) and args[2] & write_flags)
            else:
                writing = any(c in str(mode) for c in "wax+")
            if writing and not under(p, write):
                raise PermissionError(f"guard: writing outside the allowed folder: {p}")
            if not writing and not under(p, read):
                raise PermissionError(f"guard: reading outside the allowed folders: {p}")
        elif event == "os.mkdir":
            p = realpath(fsdecode(args[0])) if not isinstance(args[0], int) else None
            if p is not None and not under(p, write):
                raise PermissionError(f"guard: creating a folder outside the allowed folder: {p}")
        elif event in ("os.listdir", "os.scandir"):
            path = args[0] if args and args[0] is not None else "."
            if isinstance(path, int):
                return
            p = realpath(fsdecode(path))
            if not under(p, read):
                raise PermissionError(f"guard: listing a folder outside the allowed folders: {p}")
        elif event == "import":
            name = str(args[0])
            top = name.split(".")[0]
            if top in ("src", "challenge"):
                if name not in official and name not in modules:
                    raise ImportError(f"guard: import of '{name}' is not allowed")
            elif top in dangerous and top not in preloaded and top not in allowed:
                raise ImportError(f"guard: import of '{name}' is not allowed")
        elif event.startswith(blocked):
            # changing a class's attributes: refused only on the official classes (driver, data, model code);
            # libraries such as torch legitimately update their own classes at run time
            if event in ("object.__setattr__", "object.__delattr__"):
                obj = args[0]
                owner = obj if isinstance(obj, type) else type(obj)
                if not str(getattr(owner, "__module__", "")).startswith(official_pkgs):
                    return
            raise PermissionError(f"guard: {event} is not allowed")

    sys.addaudithook(guard)


def resource_limits(max_file_bytes: int, max_memory_bytes: int | None = None):
    """A preexec_fn for subprocess: caps the size of any file written, disables core dumps, and on Linux caps
    the address space (not used for GPU workers: CUDA reserves far more address space than it uses)."""
    def apply():
        try:
            import resource
        except ImportError:          # Windows: no limits (the audit runs on Linux)
            return
        for lim, val in ((resource.RLIMIT_FSIZE, max_file_bytes), (resource.RLIMIT_CORE, 0)):
            try:
                resource.setrlimit(lim, (val, val))
            except (ValueError, OSError):
                pass
        if max_memory_bytes and sys.platform.startswith("linux"):
            try:
                resource.setrlimit(resource.RLIMIT_AS, (max_memory_bytes, max_memory_bytes))
            except (ValueError, OSError):
                pass
    return apply


def system_read_roots(repo: str) -> list[str]:
    """Folders participant code may read: the Python installation, the official code, system libraries, and
    only this process's own entries in /proc (not other processes': their command lines name private files)."""
    roots = [os.path.join(repo, "src"), os.path.join(repo, "challenge")]
    roots += [p for p in {sys.prefix, sys.base_prefix, sys.exec_prefix} if p]
    roots += [p for p in sys.path if p and os.path.isdir(p) and "site-packages" in p]
    roots += ["/usr", "/lib", "/lib64", "/System", "/Library", "/opt/homebrew", "/dev",
              "/proc/self", "/proc/thread-self", "/proc/cpuinfo", "/proc/meminfo", "/proc/stat",
              "/proc/driver/nvidia", "/sys/devices/system/cpu", "/sys/devices/system/node", "/sys/bus/pci",
              "/sys/module/nvidia", "/sys/fs/cgroup", "/etc/ld.so.cache", "/etc/localtime"]
    return roots


def os_sandbox(cmd: list[str], ro_paths: list[str], rw_paths: list[str], gpu: bool = False) -> list[str]:
    """Wrap a command in an operating-system sandbox when MINIATURE_SANDBOX is set (Linux, bubblewrap):
      unset / "off"   no wrapping (teams' own machines, tests on a Mac)
      "bwrap"         wrap if bwrap is installed, else run as is
      "require"       wrap, and refuse to run if bwrap is missing (set this on the audit and scoring machines)
    Inside: no network, own pid namespace, an empty file system except the Python installation, the official
    code and data (read-only) and the job's own folders; /tmp and home are empty tmpfs."""
    mode = os.environ.get("MINIATURE_SANDBOX", "off").lower()
    if mode in ("", "off", "0", "no"):
        return cmd
    bwrap = shutil_which("bwrap")
    if bwrap is None:
        if mode == "require":
            raise RuntimeError("MINIATURE_SANDBOX=require but bubblewrap (bwrap) is not installed")
        return cmd
    args = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL",
            "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/home", "--tmpfs", "/root"]
    args += ["--dev-bind", "/dev", "/dev"] if gpu else ["--dev", "/dev"]
    for p in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives"):
        if os.path.exists(p):
            args += ["--ro-bind", p, p]
    if gpu:
        for p in ("/sys", "/proc/driver/nvidia", "/run/nvidia-persistenced"):
            if os.path.exists(p):
                args += ["--ro-bind", p, p]
    py = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix) if p}
    for p in sorted(py | {os.path.realpath(p) for p in ro_paths}):
        if os.path.exists(p):
            args += ["--ro-bind", p, p]
    for p in rw_paths:
        args += ["--bind", os.path.realpath(p), os.path.realpath(p)]
    return args + ["--chdir", os.path.realpath(rw_paths[0]) if rw_paths else "/tmp", "--"] + cmd


def shutil_which(name: str) -> str | None:
    for d in os.environ.get("PATH", "").split(os.pathsep):
        f = os.path.join(d, name)
        if os.path.isfile(f) and os.access(f, os.X_OK):
            return f
    return None
