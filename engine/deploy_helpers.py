"""
Shared runtime for hosted deployments (Colab, Kaggle, Docker, ephemeral VMs).

The notebooks and the Docker entrypoint are deliberately thin: everything they
need to do that is not "show the user a form" lives here, so the Colab and
Kaggle variants cannot drift apart and the behaviour is testable without a
notebook or a GPU.

Three rules shape this module:

* **No heavy imports at module import time.** `import torch` is not here; it is
  imported lazily inside `hardware_report`. A caller can import this module in a
  bare interpreter and still get the pure helpers (platform detection, runtime
  root choice, URL building).

* **`configure_runtime` must run before `app` is imported.** `engine/app.py`
  reads `UPLOAD_DIR` (and the sweep settings) from the environment at import
  time and creates the folder. Redirecting the working tree afterwards would be
  too late, so the caller runs this first, before anything imports the app.

* **One process, one worker.** `start_server` runs uvicorn in a thread of the
  *current* process: the pipeline holds multi-gigabyte models and an in-process
  job registry, so a second worker would double the memory and split the
  registry. A notebook cannot afford a subprocess tree either, since the kernel
  must stay responsive.

Nothing here is VideoTrans-specific except the health path and the environment
variable names; the layout mirrors the shape a hosted deployment always needs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

__all__ = [
    "ServerHandle",
    "cloudflared_public_url",
    "colab_proxy_url",
    "configure_runtime",
    "constraints_path",
    "default_runtime_root",
    "detect_platform",
    "ensure_ffmpeg",
    "follow_log",
    "hardware_report",
    "is_notebook",
    "mirror_suspended",
    "notebook_public_url",
    "public_url",
    "repo_dir",
    "runtime_dirs",
    "runtime_root",
    "server_log_path",
    "stale_modules",
    "start_server",
    "stop_tunnel",
    "stray_cuda13_packages",
    "wait_until_ready",
]

# Where each platform is happy to write. Colab and Kaggle both mount a
# persistent, writable volume; writing into the checkout is not durable there
# and on Kaggle the checkout can be read-only.
_PLATFORM_ROOTS = {
    "colab": "/content/videotrans-runtime",
    "kaggle": "/kaggle/working/videotrans-runtime",
    "docker": "/data",
}

# The directory names under the runtime root. Declared once so `runtime_dirs`
# and `configure_runtime` cannot disagree about what exists. `hf` is the model
# cache: it belongs on the writable volume too, both because it is many
# gigabytes and because the Docker image already keeps it at /data/hf, so one
# layout covers every hosted platform. `logs` holds the server log, so a
# notebook can hand the user a file to read after something has gone wrong.
_SUBDIRS = ("uploads", "output", "hf", "logs")

# Where the notebook checkout lives, per platform. It has to be chosen with the
# SAME test `detect_platform` uses, in the same order: a Colab instance that
# also has a /kaggle directory otherwise put the checkout under
# /kaggle/working/video-dubbing while the runtime tree - and the server log the
# user is told to read - landed under /content/videotrans-runtime, splitting one
# session across two volumes.
_REPO_DIRS = {
    "colab": "/content/video-dubbing",
    "kaggle": "/kaggle/working/video-dubbing",
}


def detect_platform() -> str:
    """
    Which hosted environment this is: `colab`, `kaggle`, `docker`, or `local`.

    Detection is by the marker each platform actually sets, not by guessing from
    the hostname. Environment variables come FIRST, because they are definitive
    and the directory markers are not: a Kaggle image also mounts `/content`, so
    testing `/content` first mislabelled Kaggle as Colab. The runtime tree then
    went to `/content/videotrans-runtime` while the checkout was under
    `/kaggle/working`, and the next cell's `os.chdir("/content/video-dubbing")`
    raised `FileNotFoundError` on a session that had cloned perfectly well.

    Order for the directory fallback: `/kaggle` before `/content`, matching the
    notebook's repo-dir expression, so the two never disagree on a machine that
    carries both.
    """
    if (os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None
            or os.path.isdir("/kaggle")):
        return "kaggle"
    if os.environ.get("COLAB_GPU") is not None or os.path.isdir("/content"):
        return "colab"
    if os.path.exists("/.dockerenv"):
        return "docker"
    return "local"


def is_notebook() -> bool:
    """
    Whether we are running inside an IPython kernel.

    Checked via the shell class rather than `__file__` sniffing, which is wrong
    for a notebook launched from a path without a name.
    """
    try:
        from IPython import get_ipython  # type: ignore

        shell = get_ipython()
    except Exception:  # noqa: BLE001 - IPython is optional
        return False
    return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"


def runtime_root(platform: str | None = None) -> Path:
    """
    The runtime root a platform uses when nothing overrides it.

    Kept separate from `default_runtime_root` so a notebook can name its own
    platform instead of asking: a Colab VM has been seen to answer "kaggle",
    which put the renders on a volume the session does not keep.
    """
    platform = platform or detect_platform()
    return Path(_PLATFORM_ROOTS.get(platform, "/tmp/videotrans-runtime"))


def default_runtime_root(platform: str | None = None) -> Path:
    """
    The directory the runtime tree should live under on this platform.

    An explicit `RUNTIME_DIR` environment variable always wins, so a user can pin
    the location (for example onto a mounted Drive) without editing a notebook.
    """
    override = os.environ.get("RUNTIME_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return runtime_root(platform)


def repo_dir(platform: str | None = None) -> Path:
    """
    The checkout directory a notebook should clone into on this platform.

    Each notebook inlines this path as a literal, because the cells that clone
    and `chdir` run before the checkout is on `sys.path` and so cannot import
    this module yet: `build_colab.py` writes `/content/video-dubbing` into
    `colab.ipynb`, `build_kaggle.py` writes `/kaggle/working/video-dubbing`
    into `kaggle.ipynb`. `tests/test_platform_layout.py` asserts that each
    literal is this function's answer for that platform.

    The repo and the runtime tree always share a parent, so one session never
    spans two volumes.
    """
    platform = platform or detect_platform()
    return Path(_REPO_DIRS.get(platform, Path.cwd()))


def constraints_path(root: str | Path | None = None) -> Path:
    """
    The constraints file the notebook passes to the optional-engine installs.

    Lives in the checkout (`deploy/constraints.txt`), next to `requirements.txt`,
    so a `-c` flag can name it the same way on Colab and Kaggle. Returns the
    path whether or not it exists; the caller decides how to react to a missing
    file, because a checkout that predates the file should still install.
    """
    base = Path(root) if root is not None else repo_dir()
    return base / "deploy" / "constraints.txt"


def runtime_dirs(root: str | Path | None = None) -> dict[str, Path]:
    """
    The runtime layout as absolute paths, without creating anything.

    Pure and side-effect-free so a caller can show the user where things will go
    before committing to it.
    """
    base = Path(root) if root is not None else default_runtime_root()
    return {name: base / name for name in _SUBDIRS}


def configure_runtime(root: str | Path | None = None) -> dict[str, Path]:
    """
    Point the application's runtime directories at a writable tree and create it.

    Sets `VIDEOTRANS_UPLOAD_DIR` and `VIDEOTRANS_OUTPUT_DIR` in the environment, then
    creates each directory. **Call this before importing `app`**: `engine/app.py`
    snapshots the upload directory at import time and creates it, and
    `engines.output_dir()` reads the output variable.

    Returns the layout it created. Idempotent: calling twice with the same root
    is a no-op beyond re-setting the same variables.
    """
    dirs = runtime_dirs(root)
    base = next(iter(dirs.values())).parent
    base.mkdir(parents=True, exist_ok=True)

    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    os.environ["VIDEOTRANS_UPLOAD_DIR"] = str(dirs["uploads"])
    os.environ["VIDEOTRANS_OUTPUT_DIR"] = str(dirs["output"])
    # Pin the Hugging Face cache to the runtime tree. Left to itself it uses
    # ~/.cache/huggingface, which on a hosted runtime is either small or
    # discarded on restart, so the ~7.5 GB of weights would be re-fetched every
    # session (and can fail outright when the home volume is full).
    os.environ.setdefault("HF_HOME", str(dirs["hf"]))
    # Four models share one GPU here (Whisper, NLLB, Wav2Lip, the voice model),
    # and their load-time peaks are transient. The default caching allocator
    # keeps those freed blocks reserved, so the reserved total climbs to the sum
    # of every peak and a 14.56 GiB T4 OOMs even though the live tensors fit.
    # `expandable_segments` lets the allocator hand those blocks back, which is
    # what keeps the peak near the high-water mark of the *live* set instead of
    # the running sum. Only a default: an operator who set it keeps theirs.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return dirs


def server_log_path() -> Path:
    """
    The file the server's own output is mirrored to.

    `start_server` tees uvicorn and the application's stdout/stderr here, so a
    notebook user has one file to read when something goes wrong rather than
    having to scroll a cell. Lives under the runtime root because on Colab and
    Kaggle the checkout is not writable for long.
    """
    return runtime_dirs()["logs"] / "server.log"


def ensure_ffmpeg() -> bool:
    """
    Make sure FFmpeg is on PATH, installing it on Debian-based hosted images.

    Returns whether FFmpeg is available afterwards. Never raises: a failed
    install leaves the answer `False` and the caller decides what to do. On
    Colab and Kaggle `apt-get` works without a password prompt; elsewhere the
    install is skipped and the caller is expected to have provided FFmpeg.
    """
    if shutil.which("ffmpeg"):
        return True

    platform = detect_platform()
    if platform not in ("colab", "kaggle", "docker"):
        return False

    commands = [
        ["apt-get", "update", "-qq"],
        ["apt-get", "install", "-y", "-qq", "ffmpeg"],
    ]
    for cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True,
                                    timeout=600)
        except (OSError, subprocess.SubprocessError):
            return False
        if result.returncode != 0 and cmd[1] != "update":
            # `apt-get update` can fail on a flaky mirror while the package is
            # already cached; only the install result decides.
            return False
    return shutil.which("ffmpeg") is not None


def hardware_report() -> dict:
    """
    What the machine offers, and which preset it can realistically run.

    Imports torch lazily so this can be called (and tested) before the pipeline
    is set up. Returns a plain dict with a `recommended_preset` key, which the
    notebook shows and uses to pick the flow-matching step count.

    The mapping is a judgement, stated so it can be argued with: lip-sync is the
    VRAM-hungry stage and IndicF5 is the slow one, so a large GPU gets `HIGH`
    (32 steps), a mid-range one `BALANCED` (16 steps), and a small one `FAST`
    (8 steps).
    """
    report: dict = {
        "platform": detect_platform(),
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
        "device": "cpu",
        "recommended_preset": "FAST",
        "notes": [],
    }

    try:
        import torch  # local import: keep module import cheap
    except Exception as exc:  # noqa: BLE001 - torch may be absent entirely
        report["notes"].append(f"torch is not importable: {exc}")
        return report

    report["torch_version"] = getattr(torch, "__version__", None)

    if torch.cuda.is_available():
        report["cuda_available"] = True
        report["device"] = "cuda"
        try:
            props = torch.cuda.get_device_properties(0)
            report["gpu_name"] = props.name
            report["vram_gb"] = round(props.total_memory / (1024 ** 3), 1)
        except Exception as exc:  # noqa: BLE001
            report["notes"].append(f"Could not read GPU properties: {exc}")
            return report

        vram = report["vram_gb"] or 0
        if vram >= 16:
            report["recommended_preset"] = "HIGH"
        elif vram >= 8:
            report["recommended_preset"] = "BALANCED"
        else:
            report["recommended_preset"] = "FAST"
            report["notes"].append(
                f"{vram} GB VRAM is tight; FAST keeps the render inside it.")
        return report

    # No CUDA. Apple silicon is the other accelerator worth naming, because the
    # engine uses it and a user on a Mac should not be told they are on "CPU".
    try:
        if torch.backends.mps.is_available():
            report["device"] = "mps"
            report["notes"].append(
                "Apple silicon (MPS). Renders work, roughly 1.5x faster than "
                "CPU; the CUDA paths below do not apply.")
            return report
    except Exception:  # noqa: BLE001 - older torch builds have no mps module
        pass

    report["notes"].append(
        "No CUDA GPU. Renders will run on CPU: correct, but slow. Select a GPU "
        "runtime (Runtime/Accelerator menu) to speed this up.")
    return report


# The packages a hosted image ships at one version and the pinned install then
# changes on disk. Each is a compiled extension that Python cannot swap once it
# has been imported: `pip install` in a subprocess rewrites the files, but the
# running kernel keeps the old module object in `sys.modules` and every later
# `import numpy` returns it. That is why a session can verify `numpy==2.2.6`
# (the fresh subprocess) and then start a server that reports NumPy 2.5 (the
# stale kernel) - and numba refuses it, so the voice model and lip sync fail.
_WATCHED = ("torch", "torchaudio", "torchvision", "numpy", "numba",
            "transformers", "huggingface_hub")

# The CUDA 12.4 wheels torch 2.6.0+cu124 ships with. A CUDA 13 build instead
# installs the `-cu13` twins, and having both on the path is what makes
# `import torch` fail with "undefined symbol: ncclCommResume": libtorch_cuda.so
# was linked against the CUDA 12 NCCL, but the dynamic linker can resolve a
# symbol from the CUDA 13 one first.
_CUDA13_STRAY = (
    "nvidia-nccl-cu13",
    "nvidia-cublas-cu13",
    "nvidia-cuda-runtime-cu13",
    "nvidia-cuda-nvrtc-cu13",
    "nvidia-cufft-cu13",
    "nvidia-curand-cu13",
    "nvidia-cusolver-cu13",
    "nvidia-cusparse-cu13",
    "nvidia-cudnn-cu13",
    "nvidia-cusparselt-cu13",
)


def stray_cuda13_packages() -> list[str]:
    """Installed `nvidia-*-cu13` distributions that must not be next to torch 2.6.

    torch 2.6.0+cu124 depends on the `-cu12` NVIDIA wheels. If anything pulled a
    CUDA 13 build of torch (or of a dependency) in, pip left the `-cu13` wheels
    behind, and `import torch` then dies with

        ImportError: libtorch_cuda.so: undefined symbol: ncclCommResume

    because the loader binds the CUDA 13 NCCL ahead of the CUDA 12 one. Removing
    them is what lets the CUDA 12 build import again; it is safe because nothing
    in this stack asks for a `-cu13` wheel.
    """
    import importlib.metadata as md

    found: list[str] = []
    for name in _CUDA13_STRAY:
        try:
            md.version(name)
        except md.PackageNotFoundError:
            continue
        except Exception:                             # noqa: BLE001
            continue
        found.append(name)
    return found


def stale_modules() -> dict:
    """Packages this process imported at a version that is no longer on disk.

    Returns `{name: (loaded, installed)}` for the watched packages that are
    already in `sys.modules` AND whose on-disk distribution now differs. An
    empty dict means the interpreter is consistent with what was installed, so
    it is safe to start the server in this process.

    This is the check that a `--version` probe cannot make: the probe runs in a
    fresh subprocess and always sees the new files, while the server inherits
    the kernel's stale modules. Only the kernel's own `sys.modules` can answer
    "will the server see the version I just installed".
    """
    import importlib.metadata as md

    stale: dict = {}
    for name in _WATCHED:
        module = sys.modules.get(name)
        if module is None:
            continue                                  # not imported: nothing stale
        loaded = getattr(module, "__version__", None)
        try:
            installed = md.version(name)
        except md.PackageNotFoundError:
            continue                                  # not a distribution here
        except Exception:                             # noqa: BLE001
            continue
        if loaded and installed and loaded != installed:
            stale[name] = (loaded, installed)
    return stale


def public_url(port: int, host: str = "127.0.0.1") -> str:
    """
    The URL to show the user.

    A wildcard bind is not navigable, so it is shown as loopback. When
    `PUBLIC_HOST` is set (a tunnel, a proxy, a reserved hostname) that wins,
    because on Colab and Kaggle the loopback address is reachable only from
    inside the VM and the user is on a different machine.
    """
    override = os.environ.get("PUBLIC_HOST", "").strip()
    if override:
        scheme = os.environ.get("PUBLIC_SCHEME", "https").strip() or "https"
        return f"{scheme}://{override}"
    display = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    return f"http://{display}:{port}"


def notebook_public_url(port: int, host: str = "0.0.0.0") -> str:
    """
    The URL a notebook user should click, using the platform's own proxy.

    Colab can proxy a port with no account or token
    (`google.colab.kernel.proxyPort`), so that is preferred when available: the
    result is reachable from the user's browser, which `127.0.0.1:port` is not.
    Kaggle has no equivalent built-in proxy, so a tunnel must be supplied
    through `PUBLIC_HOST`; without one the loopback URL is returned and the
    notebook tells the user it is only reachable inside the VM.

    The Colab call is retried and its answer validated. `eval_js` returns
    `None` when the frontend is busy - which it is right after `start_server`,
    with a model loading - and a single unvalidated call then hands the user
    `127.0.0.1:8000`, an address their browser cannot reach. Only an `https://`
    URL that embeds the port counts as a proxy.

    Never raises: any failure falls back to `public_url`.
    """
    if detect_platform() == "colab":
        proxy = colab_proxy_url(port)
        if proxy is not None:
            return proxy
    return public_url(port, host)


# The tunnel process `cloudflared_public_url` starts, if any, so the notebook's
# Stop cell can end it without a global the cell has to carry itself.
_TUNNEL_PROC = None


def cloudflared_public_url(port: int, timeout: int = 90) -> str | None:
    """
    A public https URL for `port` from a Cloudflare quick tunnel, or None.

    Kaggle has no built-in port proxy, so a tunnel is the only way to open the
    studio from the user's own browser; on Colab the kernel proxy is preferred
    and this is the fallback. A quick tunnel needs no account and prints a
    throwaway `https://<random>.trycloudflare.com` that lives only as long as
    the notebook.

    The binary is fetched once into the runtime tree - a writable volume - not
    into the checkout, which can be read-only. Never raises: a failed download,
    a spawn failure, or a timeout waiting for the URL all return None so the
    caller can fall back to the loopback URL and say so.
    """
    import re

    proc = None
    try:
        tools = runtime_dirs()["logs"].parent / "tools"
        tools.mkdir(parents=True, exist_ok=True)
        binary = tools / "cloudflared"
        if not binary.exists():
            url = ("https://github.com/cloudflare/cloudflared/releases/latest/"
                   "download/cloudflared-linux-amd64")
            fetched = subprocess.run(
                ["wget", "-q", "-O", str(binary), url],
                capture_output=True, text=True, timeout=300)
            if fetched.returncode != 0 or not binary.exists():
                return None
            binary.chmod(0o755)

        log_path = tools / "cloudflared.log"
        log = open(log_path, "w")
        try:
            proc = subprocess.Popen(
                [str(binary), "tunnel", "--url", f"http://127.0.0.1:{port}",
                 "--no-autoupdate"],
                stdout=log, stderr=subprocess.STDOUT)
        finally:
            log.close()

        pattern = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com")
        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(1)
            try:
                text = log_path.read_text(errors="replace")
            except OSError:
                continue
            match = pattern.search(text)
            if match:
                global _TUNNEL_PROC
                _TUNNEL_PROC = proc
                host = match.group(0).replace("https://", "")
                os.environ["PUBLIC_HOST"] = host
                return match.group(0)
            if proc.poll() is not None:
                return None
        return None
    except Exception:                                        # noqa: BLE001
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.terminate()
        return None


def stop_tunnel() -> bool:
    """
    Terminate the tunnel `cloudflared_public_url` started, if any.

    Returns whether one was running. The tunnel is a child of the kernel, so it
    dies with the kernel anyway; this is for the notebook's Stop cell, which
    frees the port and the GPU while the kernel stays up.
    """
    global _TUNNEL_PROC
    proc = _TUNNEL_PROC
    _TUNNEL_PROC = None
    if proc is None or proc.poll() is not None:
        return False
    with contextlib.suppress(Exception):
        proc.terminate()
        proc.wait(timeout=10)
    return True


def colab_proxy_url(port: int, attempts: int = 3) -> str | None:
    """
    Colab's proxy URL for `port`, or None if it could not be obtained.

    Public because a notebook written for Colab asks for it directly: the
    Colab notebook has no platform detection to do, so it calls this rather
    than `notebook_public_url`, which would first ask what platform it is on.
    Kept apart from `notebook_public_url` so the retry and validation policy is
    one unit that can be tested without a Colab frontend. A reply is accepted
    only when it is an `https://` string that embeds the port; a `None`, a
    loopback address, or an exception is treated as "try again", and after
    `attempts` the caller falls back.
    """
    try:
        from google.colab import output  # type: ignore
    except Exception:  # noqa: BLE001 - not Colab, or the API moved
        return None

    script = f"google.colab.kernel.proxyPort({port})"
    for attempt in range(attempts):
        try:
            try:
                # Bound the wait: an unresponsive frontend must not hang the cell.
                proxy = output.eval_js(script, timeout_sec=10)
            except TypeError:
                proxy = output.eval_js(script)  # older colabtools: no timeout_sec
        except Exception:  # noqa: BLE001 - frontend gone, or the API changed
            proxy = None
        if (isinstance(proxy, str) and proxy.startswith("https://")
                and str(port) in proxy):
            return proxy.rstrip("/")
        if attempt + 1 < attempts:
            time.sleep(1.0)
    return None


def wait_until_ready(url: str, timeout: float = 120.0,
                     interval: float = 0.5) -> bool:
    """
    Poll the health endpoint until it answers, or `timeout` elapses.

    Polls over HTTP rather than a bare TCP connect, so a port that is open but
    serving 500s does not read as ready.
    """
    health = url.rstrip("/") + "/api/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=5) as response:
                if 200 <= response.status < 300:
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(interval)
    return False


@dataclasses.dataclass
class ServerHandle:
    """
    A running server in this process, and a way to stop it.

    `stop()` sets uvicorn's `should_exit` flag and joins the thread with a
    timeout, so re-running a notebook cell does not leave a server holding the
    port. Safe to call more than once.

    `log_file` is the mirrored log, or None when logging to a file was off.
    """

    url: str
    host: str
    port: int
    server: object
    thread: threading.Thread
    log_file: Path | None = None

    def is_running(self) -> bool:
        return self.thread.is_alive()

    def tail(self, lines: int = 60) -> str:
        """
        The last `lines` of the server log, for printing after a failure.

        Returns "" when there is no log to read, so a caller can print it
        unconditionally.
        """
        if self.log_file is None or not self.log_file.is_file():
            return ""
        try:
            with open(self.log_file, encoding="utf-8", errors="replace") as fh:
                return "".join(fh.readlines()[-lines:])
        except OSError:
            return ""

    def stop(self, timeout: float = 15.0) -> None:
        try:
            self.server.should_exit = True  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - a non-uvicorn server has no flag
            pass
        if self.thread.is_alive():
            self.thread.join(timeout=timeout)

    def __enter__(self) -> "ServerHandle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


# Set while a thread must not have its writes mirrored into the log file.
# Thread-local on purpose: suspending the mirror for one thread must not drop a
# render worker's line that happens to be written at the same moment.
_mirror_state = threading.local()


@contextlib.contextmanager
def mirror_suspended():
    """
    Stop mirroring *this thread's* stdout/stderr into the log file.

    Needed by `follow_log`, whose output would otherwise be appended to the very
    file it is reading. Re-entrant, so nested use is safe.
    """
    depth = getattr(_mirror_state, "depth", 0)
    _mirror_state.depth = depth + 1
    try:
        yield
    finally:
        _mirror_state.depth = depth


class _Tee:
    """
    Mirror a stream to a second one, so output is both shown and filed.

    The server runs inside the notebook kernel, so its output normally exists
    only as cell output: it is lost when the cell is cleared and impossible to
    attach to a bug report. Teeing stdout/stderr to a log file under the
    runtime root keeps it, without the engine needing a logging framework.
    """

    def __init__(self, original, mirror) -> None:
        self._original = original
        self._mirror = mirror
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        with self._lock:
            if not getattr(_mirror_state, "depth", 0):
                try:
                    self._mirror.write(text)
                    self._mirror.flush()
                except Exception:  # noqa: BLE001 - logging must never break a render
                    pass
            return self._original.write(text)

    def flush(self) -> None:
        with self._lock:
            try:
                self._mirror.flush()
            except Exception:  # noqa: BLE001
                pass
            self._original.flush()

    def isatty(self) -> bool:
        return False


def _unwrap_tee(stream):
    """
    The real stream under any `_Tee` layers.

    The server cell is meant to be re-run, and each run tees stdout again. Left
    alone that nests the wrappers and writes every line to the log once per
    previous run, so the file grows quadratically with the number of restarts.
    """
    seen = 0
    while isinstance(stream, _Tee) and seen < 32:
        stream = stream._original
        seen += 1
    return stream


# The log tee is process-wide and installed once. The engine's logging handler
# captures `sys.stderr` when it is created, so installing a fresh tee on every
# server start would leave the previous tee reachable from that handler and
# write each line to the log twice.
_log_state: dict = {"path": None, "handle": None}


def _install_log_tee(path: Path):
    """
    Mirror stdout/stderr to `path`, once per process; return the log handle.

    Installing once matters: the engine's logging handler captures `sys.stderr`
    when it is created, so teeing again on a re-run of the server cell would
    leave the previous tee reachable from that handler and write each line to
    the log twice. Returns None if the file cannot be opened.
    """
    if _log_state["handle"] is None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(path, "a", encoding="utf-8", buffering=1)
        except OSError:
            return None
        sys.stdout = _Tee(_unwrap_tee(sys.stdout), handle)
        sys.stderr = _Tee(_unwrap_tee(sys.stderr), handle)
        _log_state["path"] = path
        _log_state["handle"] = handle
    return _log_state["handle"]


def follow_log(path: str | Path | None = None, poll: float = 0.5,
               *, stop_at_eof: bool = False) -> None:
    """
    Print a log from the top and then follow it as it grows.

    Used by the notebook's "watch the server log" cell. It MUST go through this
    function rather than a plain `print()` loop: `_install_log_tee` mirrors
    stdout into the same file this reads, so printing a line that was just read
    appends a copy of it to the log, which the next `readline()` reads and
    prints again. That is an unbounded feedback loop - one session grew
    `server.log` to 548 MB and 9.1M lines, of which only 86 lines were real.
    Every write this function makes is done with the mirror suspended, so the
    loop cannot form; other threads keep logging normally.

    Returns only if `stop_at_eof` is set, or on KeyboardInterrupt from the
    caller's cell.
    """
    target = Path(path) if path is not None else server_log_path()
    with open(target, encoding="utf-8", errors="replace") as fh:
        with mirror_suspended():
            print(fh.read(), end="")
        while True:
            line = fh.readline()
            if line:
                with mirror_suspended():
                    print(line, end="")
                continue
            if stop_at_eof:
                return
            time.sleep(poll)


def start_server(host: str = "0.0.0.0", port: int = 8000,
                 *, ready_timeout: float = 300.0,
                 log_level: str = "info",
                 warmup: bool = False,
                 log_to_file: bool = True) -> ServerHandle:
    """
    Start the API (and the built UI, if present) in a background thread.

    Imports `app` and serves it with uvicorn in a daemon thread of this process.
    Returns a `ServerHandle` whose `url` is the address to show the user and
    whose `stop()` shuts it down. `PUBLIC_HOST` overrides the displayed URL for
    tunnelled platforms.

    The bind defaults to `0.0.0.0` because a notebook is reached through a proxy
    or tunnel that connects from outside the loopback interface.

    `warmup` preloads the models before the first render. It is off by default
    because the engine starts a warmup thread of its own at boot; pass True only
    when the caller wants the server to answer only once the weights are ready.

    With `log_to_file`, everything the server writes to stdout/stderr is also
    appended to `server_log_path()`, and the path is on the returned handle.
    That is the file to read (or attach) when a render fails: on Colab and
    Kaggle the server's output otherwise lives only in the cell.
    """
    # Make `engine/` importable regardless of the caller's cwd, so `import app`
    # resolves to engine/app.py and not to some other module named "app".
    engine_dir = str(Path(__file__).resolve().parent)
    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)

    log_file: Path | None = None
    if log_to_file:
        log_file = server_log_path()
        handle = _install_log_tee(log_file)
        if handle is None:
            print(f"[deploy] Could not open the server log at {log_file}.")
            log_file = None
        else:
            # A visible break between runs, so a log from a re-run cell is
            # readable rather than one long undivided stream.
            handle.write(f"\n{'=' * 62}\n"
                         f"server starting {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                         f"{'=' * 62}\n")

    if warmup:
        os.environ["WARMUP_ON_START"] = "1"

    import uvicorn  # noqa: E402  (after sys.path is set)

    import app as app_module  # noqa: E402  (after sys.path is set)

    config = uvicorn.Config(
        app_module.app, host=host, port=port, log_level=log_level, workers=1)
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, name="videotrans-server",
                              daemon=True)
    thread.start()

    url = public_url(port, host)
    if not wait_until_ready(url, timeout=ready_timeout):
        server.should_exit = True
        thread.join(timeout=15)
        hint = (f" Full log: {log_file}." if log_file else "")
        raise RuntimeError(
            f"The server did not become ready at {url} within "
            f"{ready_timeout:.0f}s.{hint} Check the log output above.")
    return ServerHandle(url=url, host=host, port=port, server=server,
                        thread=thread, log_file=log_file)
