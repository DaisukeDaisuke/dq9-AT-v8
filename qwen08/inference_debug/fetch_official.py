"""Fetch only public files of a fixed official Qwen3.5-0.8B revision."""
import argparse
import hashlib
from pathlib import Path
import subprocess

REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
URL = f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{REVISION}/"
FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "model.safetensors-00001-of-00001.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
}


def verify(path, sha):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != sha:
        raise SystemExit(f"SHA-256 mismatch: {path}\n  expected {sha}\n  received {actual}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help='local model directory outside Git')
    p.add_argument("--verify-only", action="store_true")
    a=p.parse_args()
    if not a.verify_only:
        a.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    for file, sha in FILES.items():
        done=a.output/file
        if done.is_file():
            verify(done,sha)
        elif a.verify_only:
            raise SystemExit(f"Missing {done}")
        else:
            part=done.with_name(file+".part")
            if part.exists() or part.is_symlink():
                raise SystemExit(f"Inspect or remove the interrupted partial file: {part}")
            with part.open("xb") as out:
                subprocess.run(["curl","--proto","=https","--proto-redir","=https","--fail",
                                "--silent","--show-error","--location",URL+file],stdout=out,check=True)
            verify(part,sha)
            part.replace(done)
        print(file,"verified",flush=True)


if __name__=="__main__":
    main()

