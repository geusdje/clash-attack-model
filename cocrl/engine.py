"""Start the battle engine: one Docker container per battle.

open_pool(n) starts n workers. A worker loads the game's library and tables once, then plays one battle at a time: the
library keeps process-wide state, so two battles never share a worker. The containers have no network and a read-only
file system. Where the engine's parts are: config.py.
"""

import hashlib
import shutil
import subprocess
import sys

from . import config

GUEST = "/data/local/tmp/clash-bundle"                     # where the runtime folder appears in the container
LINKER = "/apex/com.android.runtime/bin/linker64"          # Android 14's dynamic linker


def _docker(*args, check=True):
    result = subprocess.run([shutil.which("docker") or "docker", *args], capture_output=True, text=True, timeout=600)
    if check and result.returncode:
        raise RuntimeError(f"docker {args[0]} failed (is Docker running?): {result.stderr.strip() or result.stdout.strip()}")
    return result


def docker_image() -> str:
    """The name of the Docker image made from the userland archive. The first call imports the archive."""
    archive = config.where("userland")
    stamp = archive.with_suffix(archive.suffix + ".sha256")            # its digest, kept beside it
    if stamp.is_file() and stamp.stat().st_mtime >= archive.stat().st_mtime:
        digest = stamp.read_text(encoding="ascii").strip()
    else:
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stamp.write_text(digest + "\n", encoding="ascii")
    image = f"cocrl-android34:{digest[:16]}"
    if _docker("image", "inspect", image, check=False).returncode != 0:
        print(f"Importing {archive.name} into Docker as {image}...", flush=True)
        _docker("image", "import", str(archive), image)
    return image


def open_pool(workers: int = 1):
    """A pool of workers. Use it as a context manager, so that they are stopped."""
    engine = str(config.where("engine"))
    if engine not in sys.path:
        sys.path.insert(0, engine)
    from clash_sim import ReplayPool
    return ReplayPool(workers, worker_command=[
        shutil.which("docker") or "docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--log-driver", "none",                 # Docker would otherwise also write every byte a worker sends into a log file
        "--mount", f"type=bind,source={config.where('runtime')},target={GUEST},readonly",
        "--env", f"LD_LIBRARY_PATH={GUEST}/lib", "--entrypoint", LINKER,
        docker_image(), f"{GUEST}/replay-worker", f"{GUEST}/lib/libg.so", f"{GUEST}/assets"])
