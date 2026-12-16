# -*- coding: utf-8 -*-
"""HTTP 端到端冒烟测试：启动真实服务进程，走完健康检查、页面、预测与批量接口。

用法：
    ..\\.venv-cxr\\Scripts\\python.exe smoke_predict.py
    make smoke
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
HERE_STR = str(HERE)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get(url: str):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read()


def _post(url: str, data: bytes, content_type: str):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": content_type})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        str(HERE / "serve_predict.py"),
        "--port",
        str(port),
        "--no-browser",
        "--log-level",
        "warning",
    ]
    srv = subprocess.Popen(
        cmd,
        cwd=str(HERE),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        deadline = time.time() + 90
        health = None
        while time.time() < deadline:
            if srv.poll() is not None:
                out = srv.stdout.read() if srv.stdout else ""
                print("服务提前退出：", out)
                return 1
            try:
                health = json.loads(_get(base + "/health"))
                break
            except (urllib.error.URLError, ConnectionError, ValueError):
                time.sleep(0.5)
        if health is None:
            print("等待 /health 超时")
            return 1
        print("health:", health["status"], "startup ok:", health["startup_selfcheck"]["ok"])
        for path in ("/", "/static/app.js", "/static/styles.css", "/info"):
            body = _get(base + path)
            print(f"{path}: {len(body)} bytes")
        fixtures = [
            ("sample_0_normal.jpg", "Normal", "negative"),
            ("sample_1_lung_opacity.jpg", "Lung_Opacity", "positive"),
            ("sample_2_viral_pneumonia.jpg", "Viral_Pneumonia", "positive"),
        ]
        for name, label, decision in fixtures:
            raw = (HERE / "service" / "fixtures" / name).read_bytes()
            body = _post(base + "/predict", raw, "application/octet-stream")
            assert body["prediction"] == label, (name, body["prediction"])
            assert body["decision"] == decision, (name, body["decision"])
            assert body["cam_base64"] and body["cam_base64"].startswith("data:image/jpeg;base64,")
            print(
                f"predict {name}: {body['prediction']} set={body['prediction_set']} "
                f"decision={body['decision']} latency={body['latency_ms']}ms"
            )
        # 批量接口：手工构造 multipart，避免引入额外依赖。
        boundary = "----cxr-smoke-boundary"
        parts = []
        for name, _, _ in fixtures:
            raw = (HERE / "service" / "fixtures" / name).read_bytes()
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="files"; filename="{name}"\r\n'
                f"Content-Type: image/jpeg\r\n\r\n".encode("utf-8")
                + raw
                + b"\r\n"
            )
        payload = b"".join(parts) + f"--{boundary}--\r\n".encode("utf-8")
        batch = _post(base + "/predict_batch?include_cam=false", payload, f"multipart/form-data; boundary={boundary}")
        assert batch["count"] == 3, batch
        assert [x["prediction"] for x in batch["results"]] == [f[1] for f in fixtures]
        print("batch:", batch["count"], [x["prediction"] for x in batch["results"]])
        print("SMOKE OK")
        return 0
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=10)
        if srv.stdout:
            out = srv.stdout.read()
            if out.strip():
                print("server log:", out.strip()[-1000:])


if __name__ == "__main__":
    raise SystemExit(main())
