"""Restore the exact CPU/GGUF assets used by the historical experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SPECS = json.loads((ROOT / "assets-restore.json").read_text())


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def require(path, spec):
    if not path.is_file() or digest(path) != spec["sha256"]:
        raise SystemExit(f"Missing or incorrect SHA-256: {path}")
    return path


def obtain(key, dest, cache, verify_only):
    spec = SPECS[key]
    path = dest / spec["file"]
    if path.exists() or path.is_symlink():
        return require(path, spec)
    if verify_only:
        raise SystemExit(f"Not restored yet: {path}")
    dest.mkdir(parents=True, exist_ok=True)
    part = dest / (path.name + ".restore-part")
    if part.exists() or part.is_symlink():
        raise SystemExit(f"Inspect or remove the interrupted partial file first: {part}")
    # Reserve exclusively. Never follow an existing output symlink.
    with part.open("xb") as dst:
        candidate = cache / path.name if cache else None
        if candidate and candidate.is_file():
            with require(candidate, spec).open("rb") as src:
                shutil.copyfileobj(src, dst)
        else:
            subprocess.run(
                ["curl", "--proto", "=https", "--proto-redir", "=https",
                 "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                 spec["url"]], stdout=dst, check=True
            )
    require(part, spec)
    part.replace(path)
    return path


def runtime(archive, verify_only):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("This locked llama.cpp binary is for Linux x86_64 only.")
    dest = ROOT / "llama"
    if not dest.exists():
        if verify_only:
            raise SystemExit(f"Not restored yet: {dest}")
        stage = ROOT / ".restore-llama-part"
        stage.mkdir()
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(stage, filter="data")
        children = list(stage.iterdir())
        content = stage if (stage / "llama-server").is_file() else (
            children[0] if len(children) == 1 and children[0].is_dir() else None
        )
        if content is None or not (content / "llama-server").is_file():
            raise SystemExit(f"Unexpected runtime layout under {stage}")
        content.rename(dest)
        if content != stage:
            stage.rmdir()
    version = subprocess.run(
        [str(dest / "llama-server"), "--version"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True
    ).stdout
    if "build 13368" not in version or "7b923e60a" not in version:
        raise SystemExit("Unexpected llama.cpp version:\n" + version)
    print(version.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("vision", "all"))
    parser.add_argument("--asset-cache", type=Path,
                        help="Optional directory of locally retained artifacts (verified before copy)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Do not download, write, or extract anything")
    args = parser.parse_args()
    print(obtain("mmproj", ROOT, args.asset_cache, args.verify_only).name)
    if args.profile == "all":
        print(obtain("qwen", ROOT, args.asset_cache, args.verify_only).name)
        runtime(obtain("llama", ROOT / ".restore-cache", args.asset_cache, args.verify_only), args.verify_only)


if __name__ == "__main__":
    main()
