#!/usr/bin/env python3
"""Run the local DefakerOne2 and target-face demo."""

import argparse
from functools import cache
import json
from pathlib import Path
from threading import Lock
import traceback
from types import SimpleNamespace
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from annotate_target_video import DEFAULT_CONFIG, DEFAULT_FACE_MODELS, PROJECT_ROOT, load_defaker, render


MIB = 1024 * 1024
UPLOAD_LIMITS = {"video": 250 * MIB, "reference": 20 * MIB}
RESULT_FILES = {"preview.mp4": "video/mp4", "scores.jsonl": "text/plain"}
PAGE = PROJECT_ROOT / "demo/target_face/index.html"


def save_upload(upload, path, limit):
    size = 0
    with path.open("xb") as target:
        while block := upload.file.read(MIB):
            size += len(block)
            if size > limit:
                raise HTTPException(413, f"文件超过 {limit // MIB} MB")
            target.write(block)
        if size == 0:
            raise HTTPException(400, "文件为空")


def create_app(options, *, model_provider=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app_root = options.outdir.resolve()
    app_root.mkdir(parents=True, exist_ok=True)
    jobs = {}
    worker = Lock()
    state_lock = Lock()

    @cache
    def model():
        return load_defaker(options)

    def update(job_id, **values):
        with state_lock:
            jobs[job_id].update(values)

    def run_job(job_id, root):
        args = SimpleNamespace(**vars(options))
        args.video = root / "source.mp4"
        args.reference = root / "reference.image"
        args.outdir = root / "result"
        try:
            render(
                args, model_provider=model_provider or model,
                on_progress=lambda done, total: update(job_id, frames_done=done, total_frames=total),
            )
            summary = json.loads((args.outdir / "summary.json").read_text(encoding="utf-8"))
            update(job_id, state="complete", summary=summary)
        except Exception as exc:
            traceback.print_exc()
            update(job_id, state="failed", error=str(exc) or type(exc).__name__)
        finally:
            worker.release()

    @app.get("/")
    def index():
        return FileResponse(PAGE, media_type="text/html", headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs", status_code=202)
    def enqueue(
        request: Request, tasks: BackgroundTasks,
        video: UploadFile = File(...), reference: UploadFile = File(...),
    ):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "请从本地演示页面提交")
        if Path(video.filename or "").suffix.lower() != ".mp4":
            raise HTTPException(400, "请选择 MP4 视频")
        if Path(reference.filename or "").suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise HTTPException(400, "请选择 JPG、PNG 或 WebP 照片")
        for key, file in (("video", video), ("reference", reference)):
            if file.size is not None and file.size > UPLOAD_LIMITS[key]:
                raise HTTPException(413, f"文件超过 {UPLOAD_LIMITS[key] // MIB} MB")
        if not worker.acquire(blocking=False):
            raise HTTPException(409, "已有视频正在分析，请稍后再试")
        job_id = uuid4()
        root = app_root / job_id.hex
        try:
            root.mkdir(exist_ok=False)
            save_upload(video, root / "source.mp4", UPLOAD_LIMITS["video"])
            save_upload(reference, root / "reference.image", UPLOAD_LIMITS["reference"])
        except Exception:
            worker.release()
            raise
        with state_lock:
            jobs[job_id] = {"state": "running", "frames_done": 0, "total_frames": None}
        tasks.add_task(run_job, job_id, root)
        return {"job_id": job_id.hex}

    @app.get("/api/jobs/{job_id}")
    def status(job_id: UUID):
        with state_lock:
            if job_id not in jobs:
                raise HTTPException(404, "找不到分析任务")
            return dict(jobs[job_id])

    @app.get("/api/jobs/{job_id}/files/{name}")
    def media(job_id: UUID, name: str):
        if name not in RESULT_FILES or status(job_id)["state"] != "complete":
            raise HTTPException(404, "结果文件未就绪")
        path = app_root / job_id.hex / "result" / name
        if not path.is_file():
            raise HTTPException(404, "结果文件不存在")
        return FileResponse(path, media_type=RESULT_FILES[name])

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--outdir", type=Path, default=PROJECT_ROOT / "runs/target-demo-web")
    parser.add_argument("--defaker-model", type=Path, required=True)
    parser.add_argument("--defaker-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--face-model-dir", type=Path, default=DEFAULT_FACE_MODELS)
    parser.add_argument("--device", help="Override the configured device")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--threshold", type=float, default=0.45, help="Identity cosine threshold")
    parser.add_argument("--margin", type=float, default=0.05, help="Identity runner-up margin")
    options = parser.parse_args()
    if not -1 <= options.threshold <= 1 or not 0 <= options.margin <= 2:
        parser.error("Expected threshold in [-1, 1] and margin in [0, 2]")
    options.yunet = options.face_model_dir / "face_detection_yunet_2023mar.onnx"
    options.sface = options.face_model_dir / "face_recognition_sface_2021dec.onnx"
    options.faces_only = False
    for asset in (options.defaker_model, options.defaker_config, options.yunet, options.sface):
        if not asset.exists():
            parser.error(f"Required asset is missing: {asset}")

    import uvicorn

    uvicorn.run(create_app(options), host="127.0.0.1", port=options.port)


if __name__ == "__main__":
    main()
