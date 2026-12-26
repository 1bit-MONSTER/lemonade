"""Offline Linux ownership regression. Run with Python requests and a local lemond.

Use a fake engine that emits valid direct-worker plans and records which
executable lemond actually starts. No inference or accelerator is required.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import requests


STUB = r'''
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys

root = Path(__file__).parent
args = sys.argv[1:]
if "serve" not in args and "worker" not in args:
    print("1bit 1.0.0")
    sys.exit(0)
port = args[args.index("--port") + 1]
if "--print-backend" in args:
    device = (root / "device").read_text()
    (root / "planned").write_text(device)
    print(json.dumps({"device": device, "argv": [sys.argv[0], "worker", "--port", port]}))
    sys.exit(0)
(root / "started").write_text(args[0])

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"ok","data":[]}')

HTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()
'''


def run(daemon, root, setting):
    engine = root / "engine"
    engine.write_text("#!/usr/bin/env python3\n" + STUB)
    engine.chmod(0o700)
    model = root / "stub.gguf"
    model.write_bytes(b"GGUF" + bytes(32))
    cache, config = root / "cache", root / "config"
    cache.mkdir()
    config.mkdir()
    (config / "config.json").write_text(json.dumps({
        "offline": True, "no_fetch_executables": True, "broadcast": False
    }))
    (config / "user_models.json").write_text(json.dumps({"plan": {
        "source": "local_path", "checkpoints": {"main": str(model)}, "recipe": "onebit",
        "labels": ["chat"], "recipe_options": {"onebit_backend": "auto"},
    }}))
    env = dict(os.environ, HOME=str(root), XDG_CONFIG_HOME=str(config),
               XDG_CACHE_HOME=str(cache), LEMONADE_ONEBIT_BIN=str(engine),
               HF_HUB_OFFLINE="1", HF_HOME=str(cache / "hf"))
    env.pop("LEMONADE_ONEBIT_ONE_HOP", None)
    if setting is not None:
        env["LEMONADE_ONEBIT_ONE_HOP"] = setting
    env.pop("LEMONADE_ONEBIT_LOOM_ROUTES", None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/api/v1/"
    client = requests.Session()
    client.trust_env = False
    proc = subprocess.Popen([daemon, cache, config, "--port", str(port), "--host",
                             "127.0.0.1", "--no-broadcast"], env=env, start_new_session=True)
    try:
        for _ in range(120):
            assert proc.poll() is None
            try:
                client.get(url + "models", timeout=5).raise_for_status()
                break
            except requests.ConnectionError:
                time.sleep(0.25)
        else:
            raise TimeoutError("lemond startup")
        hrx = "worker" if setting == "1" else "serve"
        for device, command in (("hrx", hrx), ("cpu", "serve"), ("loom", "serve")):
            (root / "device").write_text(device)
            for marker in ("planned", "started"):
                (root / marker).write_text("")
            data = {"model_name": "user.plan"}
            client.post(url + "load", json=data, timeout=30).raise_for_status()
            assert (root / "planned").read_text() == device
            actual = (root / "started").read_text()
            assert actual == command, (setting, device, actual, command)
            loaded, = client.get(url + "health", timeout=5).json()["all_models_loaded"]
            assert loaded["device"] == ("cpu" if device == "cpu" else "gpu"), loaded
            client.post(url + "unload", json=data, timeout=30).raise_for_status()
            assert not client.get(url + "health", timeout=5).json()["all_models_loaded"]
            print("PASS", repr(setting), device, command, flush=True)
    finally:
        client.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        sys.exit("Run without -O and pass the lemond executable")
    for setting in (None, "0", "true", "1"):
        with tempfile.TemporaryDirectory(prefix="onebit-plan-") as tmp:
            run(Path(sys.argv[1]).resolve(strict=True), Path(tmp), setting)
