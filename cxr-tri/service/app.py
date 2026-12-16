# -*- coding: utf-8 -*-
"""FastAPI application for the CXR three-class demo service."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .engine import CXRService, MAX_IMAGE_BYTES, LABELS

logger = logging.getLogger("cxr.service")
SERVICE_DIR = Path(__file__).resolve().parent
MAX_BATCH_FILES = 32


def create_app(service_dir: str | Path | None = None, strict_startup: bool = True) -> FastAPI:
    base = Path(service_dir) if service_dir else SERVICE_DIR
    engine = CXRService(service_dir=base, strict_startup=strict_startup)
    app = FastAPI(
        title="胸部 X 线三分类演示服务",
        description="科研演示用途，不构成医学诊断；预测需医生复核。",
        version="1.0.0",
    )
    app.state.engine = engine
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    static_dir = base / "static"
    fixtures_dir = base / "fixtures"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    if fixtures_dir.exists():
        app.mount("/samples", StaticFiles(directory=str(fixtures_dir)), name="samples")

    async def _read_single(request: Request) -> tuple[bytes, str | None]:
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > MAX_IMAGE_BYTES + 1024 * 1024:
            raise HTTPException(status_code=413, detail="请求体过大（上限 10 MB）")
        ct = request.headers.get("content-type", "")
        if "multipart/form-data" in ct:
            try:
                form = await request.form()
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail="multipart 表单无法解析") from exc
            upload: UploadFile | None = form.get("file")  # type: ignore[assignment]
            if upload is None:
                for value in form.values():
                    if hasattr(value, "read"):
                        upload = value  # type: ignore[assignment]
                        break
            if upload is None:
                raise HTTPException(status_code=422, detail="缺少 file 字段")
            data = await upload.read()
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="图像过大（上限 10 MB）")
            return data, getattr(upload, "filename", None)
        data = await request.body()
        if not data:
            raise HTTPException(status_code=400, detail="请求体为空；请上传 JPEG/PNG 图像")
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="图像过大（上限 10 MB）")
        return data, None

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = static_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="前端页面不存在")
        return FileResponse(str(index_path))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "cxr-tri-fastapi",
            "labels": engine.labels,
            "startup_selfcheck": engine.startup_selfcheck,
        }

    @app.get("/info")
    async def info() -> dict[str, Any]:
        return engine.public_info()

    @app.post("/predict")
    async def predict(request: Request, include_cam: bool = True) -> JSONResponse:
        data, filename = await _read_single(request)
        try:
            result = await run_in_threadpool(engine.predict_bytes, data, include_cam)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("inference failed")
            raise HTTPException(status_code=500, detail="推理失败，请查看服务日志") from exc
        if filename:
            result["filename"] = filename
        return JSONResponse(result)

    @app.post("/predict_batch")
    async def predict_batch(
        files: list[UploadFile] = File(...),
        include_cam: bool = True,
    ) -> dict[str, Any]:
        if len(files) > MAX_BATCH_FILES:
            raise HTTPException(status_code=413, detail=f"一次最多 {MAX_BATCH_FILES} 张")
        results = []
        for upload in files:
            data = await upload.read()
            if len(data) > MAX_IMAGE_BYTES:
                results.append({"filename": upload.filename, "error": "文件过大（上限 10 MB）"})
                continue
            try:
                res = await run_in_threadpool(engine.predict_bytes, data, include_cam)
                res["filename"] = upload.filename
                results.append(res)
            except ValueError as exc:
                results.append({"filename": upload.filename, "error": str(exc)})
            except Exception:  # noqa: BLE001
                logger.exception("batch item failed: %s", upload.filename)
                results.append({"filename": upload.filename, "error": "推理失败"})
        return {"count": len(results), "results": results}

    return app
