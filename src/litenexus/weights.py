"""Fetch published inference files using only the Python standard library."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
RELEASES = "https://github.com/lingcon01/LiTENexus/releases/download"
BLOCK = 1024 * 1024


def option(args, name, default=None):
    """Read the last occurrence of --flag value or --flag=value."""
    for i in range(len(args) - 1, -1, -1):
        arg = args[i]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
        if arg == name:
            return args[i + 1] if i + 1 < len(args) else ""
    return default


def select_files(task, args, files, *, prefetch=False):
    """Resolve only the assets used by a task, respecting explicit overrides."""
    if task == "all":
        return list(files)
    if task == "micro":
        return [] if option(args, "--ckpt_path") is not None else ["micro/LiTEN_DIPOLE.pt"]
    if task == "admet":
        if option(args, "--ckpt_dir") is not None:
            return []
        group = option(args, "--task_class", "all")
        if group != "all":
            return [f"admet/{group}.pt"]
        return [name for name in files if name.startswith("admet/")]
    if task == "lamgen":
        if option(args, "--checkpoint") is not None:
            return []
        if prefetch:
            return [name for name in files if name.startswith("lamgen/")]
        return [f"lamgen/{option(args, '--mode', 'dual')}_target_ckpt"]
    if task == "clip":
        return [name for name in files if name.startswith("clip/") and
                option(args, "--encoder" if name.startswith("clip/esm2_") else "--checkpoint") is None]
    if task == "molcraft":
        if (args[:1] == ["rerank"] or option(args, "--ckpt-dir") is not None
                or os.environ.get("ADMET_CKPT_DIR")):
            return []
        default = ROOT / "configs/molcraft/PRMT5_gradient_smoke.json"
        config = json.loads(Path(option(args, "--config", default)).read_text())
        gradients = config.get("guidance") == "gradient" and option(args, "--saliency-json") is None
        if not gradients and ("--generate-only" in args or option(args, "--scores-csv") is not None):
            return []
        groups = {obj["task"].split(":")[0] for obj in config["objectives"]}
        return [f"admet/{group}.pt" for group in sorted(groups)]
    raise ValueError(f"Unknown task: {task}")


def verify(path, spec):
    if path.stat().st_size != spec["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest() == spec["sha256"]


def download(url, dest, spec):
    """Verify a private temporary file before publishing it without replacing local files."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "LiTENexus-checkpoints/1"})
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".download-") as tmp:
                with urlopen(request, timeout=120) as response:
                    while True:
                        block = response.read(BLOCK)
                        if not block:
                            break
                        tmp.write(block)
                        if tmp.tell() > spec["size"]:
                            raise ValueError(f"Unexpected size for {dest.name}")
                tmp.flush()
                if not verify(Path(tmp.name), spec):
                    raise OSError("size or SHA-256 mismatch")
                try:
                    os.link(tmp.name, dest)
                except FileExistsError:
                    if not verify(dest, spec):
                        raise ValueError(f"Conflicting file at {dest}. No files were replaced.")
                return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise RuntimeError(f"Download failed for {url}: {exc}") from exc
            print(f"Retrying {dest.name}: {exc}", flush=True)
            time.sleep(2 ** attempt)


def prepare(task, args=(), *, prefetch=False):
    manifest = json.loads((CHECKPOINTS / "manifest.json").read_text())
    files = manifest["files"]
    names = select_files(task, list(args), files, prefetch=prefetch)
    offline = os.environ.get("LITENEXUS_OFFLINE") == "1"
    for name in names:
        if name not in files or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"No released checkpoint for {name}. See checkpoints/README.md.")
    for name in names:
        dest = CHECKPOINTS / name
        spec = files[name]
        if dest.exists():
            if not verify(dest, spec):
                raise ValueError(f"{dest} differs from the release. Move it aside to download the "
                                 "published file, or use an explicit checkpoint option for custom weights.")
            continue
        if offline:
            raise FileNotFoundError(f"Missing {dest} in offline mode. Run the download command online first.")
        url = f"{RELEASES}/{manifest['release']}/{quote(dest.name)}"
        print(f"Downloading {name} ({spec['size']:,} bytes)", flush=True)
        download(url, dest, spec)
    if names:
        print(f"Verified {len(names)} checkpoint files for {task}.", flush=True)
