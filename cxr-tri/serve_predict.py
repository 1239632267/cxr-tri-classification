# -*- coding: utf-8 -*-
"""FastAPI demo service for the CXR three-class project (方案 D7).

Run:
  python cxr-tri/serve_predict.py --port 8000
  # or: make serve
Assets are built by `python cxr-tri/export_service.py` / `make service-assets`.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def main() -> None:
    ap = argparse.ArgumentParser(description="CXR FastAPI demo service")
    ap.add_argument("--host", default=os.environ.get("CXR_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CXR_PORT", "8000")))
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args()

    import uvicorn
    from service.app import create_app

    # create_app() runs the 3-sample startup self-check; it refuses to create
    # the app when the ONNX output differs from the offline record.
    app = create_app()

    if not args.no_browser:
        display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        url = f"http://{display_host}:{args.port}/"
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
