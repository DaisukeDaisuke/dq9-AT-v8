"""Smoke-test restored components without a private image or annotation."""
import argparse
import ast
import base64
from pathlib import Path
import json
import os
import socket
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]


def core():
    for path in sorted((ROOT / "repro").glob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    for path in sorted([*(ROOT / "repro").glob("*.sh"), ROOT / "restore.sh"]):
        subprocess.run(["bash", "-n", path], check=True)
    from common import cv2, grade, np
    from chat import decode
    assert grade([[128, 96], [250, 180]], [[1, 128, 96], [2, 0, 0]])[0] == [1, 1, 1]
    assert decode('[[500,500]]', "point") == ([[128.0, 96.0]], True)
    assert decode('not JSON', "point") == ([], False)
    image = np.zeros((192, 256, 3), dtype=np.uint8)
    image[64:128, 96:160, 1] = 200
    ok, encoded = cv2.imencode(".png", image)
    assert ok and np.array_equal(cv2.imdecode(encoded, cv2.IMREAD_COLOR), image)
    print("Source, coordinate decoding, one-to-one scoring, and PNG round-trip: OK", flush=True)
    return image, encoded


def vision(image):
    os.environ.setdefault("VTHREADS", "2")
    from vit import Vis, torch
    probe = Vis(layers=(1, 8, 12))
    result = probe(image[None])
    assert len(result) == 3 and all(x.shape == (1, 12, 16, 768) and torch.isfinite(x).all() for x in result)
    print("Verified image encoder ran through layer 12 on a synthetic frame: OK", flush=True)


def direct(encoded):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    addr = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    command = [
        str(ROOT / "llama" / "llama-server"), "-m", str(ROOT / "Qwen3.5-0.8B-Q4_K_M.gguf"),
        "--mmproj", str(ROOT / "mmproj-F16.gguf"), "--offline", "--host", "127.0.0.1",
        "--port", str(port), "--reasoning", "off", "-ngl", "0", "--parallel", "1",
        "-c", "2048", "-t", "2", "-tb", "2", "-a", "dq", "--image-min-tokens", "48", "--image-max-tokens", "1400"
    ]
    log = ROOT / "out" / "restore-server.log"
    with log.open("wb") as stream:
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as proc:
            try:
                for _ in range(120):
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited; inspect {log}")
                    try:
                        with opener.open(addr + "/health", timeout=1.) as resp:
                            if json.load(resp).get("status") == "ok":
                                break
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(.5)
                else:
                    raise RuntimeError(f"llama-server never became ready; inspect {log}")
                uri = "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
                msg = dict(model="dq", temperature=0, max_tokens=2, messages=[
                    dict(role="user", content=[
                        dict(type="image_url", image_url={"url": uri}),
                        dict(type="text", text="Name a color in the picture.")
                    ])
                ], chat_template_kwargs={"enable_thinking": False})
                req = Request(addr + "/v1/chat/completions", data=json.dumps(msg).encode("utf8"),
                              headers={"Content-Type": "application/json"})
                with opener.open(req, timeout=90.) as resp:
                    body = json.load(resp)
                assert body["choices"] and body["usage"]["prompt_tokens"] > 48 and body["usage"]["completion_tokens"] >= 1
                print("Verified Q4_K_M with mmproj: synthetic image accepted and response returned", flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", choices=("none", "vision", "all"), default="none")
    args = p.parse_args()
    os.chdir(ROOT)
    image, encoded = core()
    if args.assets != "none":
        vision(image)
    if args.assets == "all":
        direct(encoded)
