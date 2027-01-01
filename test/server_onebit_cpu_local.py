"""Offline Linux and Windows smoke test with a local instruction GGUF and optional vision projector.

Run with requests, psutil on Windows, optional Pillow, a lemond build and an embedded 1bit binary.
No existing Lemonade instance or user model registry is used.
"""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

import requests

if os.name == "nt":
    import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lemond", type=Path)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--via-path", action="store_true",
                        help="Find the supplied engine on PATH without LEMONADE_ONEBIT_BIN")
    parser.add_argument("--one-hop", action="store_true", help="Request legacy direct launch for eligible plans")
    parser.add_argument("--device", choices=["auto", "cpu"], default="cpu")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    with tempfile.TemporaryDirectory(prefix="lemonade-cpu-") as tmp:
        run(args, Path(tmp))


def run(args, root):
    engine = args.engine.resolve(strict=True)
    name = "cpu-smoke"
    public = "user." + name
    cache, config = root / "cache", root / "config"
    cache.mkdir()
    config.mkdir()
    (config / "config.json").write_text(json.dumps({
        # Unversioned config is v1. Its migration replaces 4096 with auto-tuning.
        "config_version": 2,
        "offline": True, "no_fetch_executables": True, "ctx_size": 4096, "broadcast": False
    }))
    checkpoints = {"main": str(args.model.absolute())}
    if args.mmproj:
        checkpoints["mmproj"] = str(args.mmproj.absolute())
    (config / "user_models.json").write_text(json.dumps({name: {
        "source": "local_path", "checkpoints": checkpoints, "recipe": "onebit",
        "labels": ["vision"] if args.mmproj else [],
        "recipe_options": {"onebit_backend": args.device},
    }}))
    env = dict(os.environ, HOME=str(root), XDG_CACHE_HOME=str(cache),
               XDG_CONFIG_HOME=str(config), HF_HOME=str(cache / "hf"),
               HF_HUB_OFFLINE="1", LEMONADE_ONEBIT_BIN=str(engine))
    if os.name == "nt":
        env.update(USERPROFILE=str(root), APPDATA=str(config), LOCALAPPDATA=str(cache))
    if args.via_path:
        env.pop("LEMONADE_ONEBIT_BIN")
        env["PATH"] = str(engine.parent) + os.pathsep + env.get("PATH", "")
    env.pop("LEMONADE_ONEBIT_ONE_HOP", None)
    if args.one_hop:
        env["LEMONADE_ONEBIT_ONE_HOP"] = "1"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/api/v1/"
    client = requests.Session()
    client.trust_env = False

    def request(path, body=None, expected=200):
        response = client.request("GET" if body is None else "POST", url + path,
                                  json=body, timeout=180)
        assert response.status_code == expected, (path, response.status_code, response.text[:400])
        return response.json()

    def backend():
        loaded = request("health")["all_models_loaded"]
        assert len(loaded) == 1, loaded
        item = loaded[0]
        assert item["model_name"] in (name, public) and item["device"] == "cpu", item
        pid = item["pid"]
        exe = Path(psutil.Process(pid).exe()) if os.name == "nt" else Path(f"/proc/{pid}/exe")
        assert exe.resolve() == engine
        if os.name == "nt":
            argv = psutil.Process(pid).cmdline()
            assert argv[argv.index("--ctx-size") + 1] == "4096", argv
        return pid

    def chat(content):
        data = request("chat/completions", {
            "model": public, "temperature": 0, "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}],
        })
        choice = data["choices"][0]
        assert choice["finish_reason"] == "stop", choice
        answer = choice["message"]["content"].strip()
        print("Answer", answer, flush=True)
        return answer

    cmd = [args.lemond.resolve(), cache, config, "--port", str(port),
           "--host", "127.0.0.1", "--no-broadcast"]
    if os.name == "nt":
        proc = subprocess.Popen(cmd, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        for _ in range(120):
            assert proc.poll() is None, "lemond exited"
            try:
                models = request("models")["data"]
                break
            except requests.ConnectionError:
                time.sleep(0.25)
        else:
            raise TimeoutError("lemond startup")
        assert any(m["id"] in (public, name) for m in models), models
        assert request("load", {"model_name": "user.missing-cpu-smoke"}, 404)["error"]
        assert not request("health")["all_models_loaded"]
        request("load", {"model_name": public})
        pid = backend()
        if args.mmproj:
            from PIL import Image
            for color in ("red", "blue"):
                png = io.BytesIO()
                Image.new("RGB", (256, 256), color).save(png, format="PNG")
                image = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
                answer = chat([
                    {"type": "text", "text": "What color is the image? Answer with one word."},
                    {"type": "image_url", "image_url": {"url": image}},
                ])
                assert color in answer.lower(), answer
        answer = chat("What is 2 + 3? Reply with just the digit.")
        assert answer.rstrip(".").endswith("5"), answer
        assert pid == backend()
        request("unload", {"model_name": public})
        assert not request("health")["all_models_loaded"]
        if os.name == "nt":
            assert not psutil.pid_exists(pid)
        else:
            assert not Path(f"/proc/{pid}").exists()
        print("PASS", args.model.name, args.device, flush=True)
    finally:
        client.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    main()
