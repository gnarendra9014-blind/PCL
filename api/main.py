"""
Road Safety AI — Production FastAPI Application
════════════════════════════════════════════════
Endpoints:
  GET  /              Health check
  GET  /health        Detailed health monitoring
  GET  /metrics       Model performance metrics
  POST /detect/damage Damage detection (image)
  POST /detect/lane   Lane detection (image)
  POST /detect/video  Background video processing
  GET  /jobs/{id}     Poll background job status
  GET  /results/{fn}  Download processed files
  POST /batch/damage  Batch damage detection

Features:
  ✓ RESTful API          ✓ Background video processing
  ✓ File upload/download ✓ Health monitoring
  ✓ Batch processing     ✓ Error handling & logging
  ✓ GPU/CPU support      ✓ CORS support
"""
import uuid
import time
import io
import os
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from detection import DamageDetector
from detection.detector import Detection
from lane import LaneDetector
from config import api_config, get_logger, UPLOAD_DIR, RESULT_DIR

logger = get_logger("api.main")

# ------------------------------------------------------------------
# App setup
# ------------------------------------------------------------------
app = FastAPI(
    title="Road Safety AI API",
    description=(
        "Production-ready API for YOLOv8 road damage detection and "
        "advanced lane detection. Features real-time analysis, "
        "background video processing, batch operations, and "
        "comprehensive health monitoring."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# Global detector instances
damage_detector = DamageDetector()
lane_detector   = LaneDetector()

# In-memory job store  {job_id: {"status": ..., "result": ...}}
_jobs: dict = {}

# Request metrics
_request_count = 0
_start_time = time.time()


# ------------------------------------------------------------------
# Middleware: request counting
# ------------------------------------------------------------------
@app.middleware("http")
async def count_requests(request, call_next):
    global _request_count
    _request_count += 1
    response = await call_next(request)
    return response


# ------------------------------------------------------------------
# Health monitoring
# ------------------------------------------------------------------
@app.get("/health", tags=["Monitoring"])
async def health_check():
    """Health monitoring endpoint — reports service status, detector readiness,
    uptime, and performance statistics."""
    uptime = time.time() - _start_time
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "uptime_seconds": round(uptime, 1),
        "total_requests": _request_count,
        "damage_model_ready": damage_detector.model is not None,
        "lane_detector_ready": True,
        "detector_stats": damage_detector.get_stats(),
        "lane_stats": lane_detector.get_stats(),
    }


# ------------------------------------------------------------------
# Root
# ------------------------------------------------------------------
@app.get("/", tags=["General"])
async def root():
    return {
        "message": "Welcome to Road Safety AI API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "health": "/health",
            "damage_detection": "/detect/damage",
            "lane_detection": "/detect/lane",
            "video_processing": "/detect/video",
            "batch_damage": "/batch/damage",
            "metrics": "/metrics",
        },
    }


# ------------------------------------------------------------------
# Performance metrics
# ------------------------------------------------------------------
@app.get("/metrics", tags=["Monitoring"])
async def get_metrics():
    """Return comprehensive performance metrics for both detectors."""
    return {
        "damage_detector": damage_detector.get_stats(),
        "lane_detector": lane_detector.get_stats(),
        "api": {
            "total_requests": _request_count,
            "uptime_seconds": round(time.time() - _start_time, 1),
            "active_jobs": sum(1 for j in _jobs.values() if j["status"] == "processing"),
            "completed_jobs": sum(1 for j in _jobs.values() if j["status"] == "done"),
        },
    }


# ------------------------------------------------------------------
# Damage Detection — synchronous upload/download
# ------------------------------------------------------------------
@app.post("/detect/damage", tags=["Detection"])
async def detect_damage(file: UploadFile = File(...)):
    """Upload an image and receive road damage detections with risk levels."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    logger.info("Damage detection request: %s (%d bytes)", file.filename, len(contents))

    detections = damage_detector.detect(img)

    # Save annotated result for download
    job_id    = str(uuid.uuid4())
    annotated = damage_detector.annotate(img, detections)
    out_path  = RESULT_DIR / f"{job_id}_damage.jpg"
    cv2.imwrite(str(out_path), annotated)

    # Risk summary
    risk_summary = {
        "high": sum(1 for d in detections if d.risk_level == "high"),
        "medium": sum(1 for d in detections if d.risk_level == "medium"),
        "low": sum(1 for d in detections if d.risk_level == "low"),
    }

    logger.info("Detected %d objects (H:%d M:%d L:%d)",
                len(detections), risk_summary["high"],
                risk_summary["medium"], risk_summary["low"])

    return {
        "status":       "success",
        "job_id":       job_id,
        "filename":     file.filename,
        "total_detections": len(detections),
        "risk_summary": risk_summary,
        "detections": [
            {
                "class":      d.class_name,
                "confidence": d.confidence,
                "risk_level": d.risk_level,
                "bbox":       d.bbox,
                "area":       d.area,
            }
            for d in detections
        ],
        "download_url": f"/results/{job_id}_damage.jpg",
    }


# ------------------------------------------------------------------
# Lane Detection — synchronous upload/download
# ------------------------------------------------------------------
@app.post("/detect/lane", tags=["Detection"])
async def detect_lane(file: UploadFile = File(...)):
    """Upload an image and receive lane detection results."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    logger.info("Lane detection request: %s", file.filename)

    result    = lane_detector.detect_lanes(img)
    annotated = lane_detector.draw_lanes(img, result)

    job_id   = str(uuid.uuid4())
    out_path = RESULT_DIR / f"{job_id}_lane.jpg"
    cv2.imwrite(str(out_path), annotated)

    return {
        "status":       "success",
        "job_id":       job_id,
        "filename":     file.filename,
        "left_lane":    list(result.left_line) if result.left_line else None,
        "right_lane":   list(result.right_line) if result.right_line else None,
        "confidence":   float(result.confidence),
        "parallel":     bool(result.parallel),
        "curvature":    float(result.curvature),
        "lane_width":   float(result.lane_width),
        "download_url": f"/results/{job_id}_lane.jpg",
    }


# ------------------------------------------------------------------
# Batch Damage Detection
# ------------------------------------------------------------------
@app.post("/batch/damage", tags=["Batch Processing"])
async def batch_detect_damage(files: List[UploadFile] = File(...)):
    """Upload multiple images for batch damage detection."""
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Maximum 20 images per batch.")

    logger.info("Batch damage detection: %d images", len(files))

    results = []
    for file in files:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            results.append({
                "filename": file.filename,
                "status": "error",
                "detail": "Invalid image",
            })
            continue

        detections = damage_detector.detect(img)
        results.append({
            "filename": file.filename,
            "status": "success",
            "total_detections": len(detections),
            "detections": [
                {
                    "class": d.class_name,
                    "confidence": d.confidence,
                    "risk_level": d.risk_level,
                    "bbox": d.bbox,
                }
                for d in detections
            ],
        })

    return {
        "status": "success",
        "total_images": len(files),
        "results": results,
    }


# ------------------------------------------------------------------
# Background video processing
# ------------------------------------------------------------------
def _process_video_task(job_id: str, video_path: str):
    """Background task: process video frame-by-frame for damage + lane detection."""
    logger.info("Starting video processing job: %s", job_id)
    _jobs[job_id]["status"] = "processing"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        _jobs[job_id] = {"status": "error", "result": "Cannot open video."}
        logger.error("Cannot open video: %s", video_path)
        return

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = str(RESULT_DIR / f"{job_id}_video.mp4")
    fps  = cap.get(cv2.CAP_PROP_FPS) or 25
    w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    total_detections = 0
    frame_count = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = damage_detector.detect(frame)
        frame = damage_detector.annotate(frame, detections)
        lane_result = lane_detector.detect_lanes(frame)
        frame = lane_detector.draw_lanes(frame, lane_result)
        writer.write(frame)
        total_detections += len(detections)
        frame_count += 1

        # Update progress
        if total_frames > 0:
            progress = round(frame_count / total_frames * 100, 1)
            _jobs[job_id]["progress"] = progress

    elapsed = time.time() - t0
    cap.release()
    writer.release()

    _jobs[job_id] = {
        "status":           "done",
        "result":           out_path,
        "total_detections": total_detections,
        "frames_processed": frame_count,
        "processing_time":  round(elapsed, 2),
        "avg_fps":          round(frame_count / max(elapsed, 1e-9), 1),
        "download_url":     f"/results/{job_id}_video.mp4",
        "progress":         100.0,
    }
    logger.info(
        "Video processing complete: %s — %d frames, %d detections, %.1f FPS",
        job_id, frame_count, total_detections, frame_count / max(elapsed, 1e-9),
    )


@app.post("/detect/video", tags=["Background Processing"])
async def detect_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload a video for background processing. Poll /jobs/{job_id} for status."""
    job_id    = str(uuid.uuid4())
    save_path = str(UPLOAD_DIR / f"{job_id}_{file.filename}")
    with open(save_path, "wb") as f:
        f.write(await file.read())

    logger.info("Video upload: %s → job %s", file.filename, job_id)

    _jobs[job_id] = {"status": "queued", "result": None, "progress": 0.0}
    background_tasks.add_task(_process_video_task, job_id, save_path)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Processing started in background.",
        "poll_url": f"/jobs/{job_id}",
    }


@app.get("/jobs/{job_id}", tags=["Background Processing"])
async def get_job_status(job_id: str):
    """Poll the status of a background video processing job."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"job_id": job_id, **job}


# ------------------------------------------------------------------
# File download
# ------------------------------------------------------------------
@app.get("/results/{filename}", tags=["File Download"])
async def download_result(filename: str):
    """Download a processed result file (image or video)."""
    path = RESULT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Result file not found.")
    return FileResponse(str(path), filename=filename)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Starting Road Safety AI API on %s:%d", api_config.host, api_config.port)
    uvicorn.run(
        app,
        host=api_config.host,
        port=api_config.port,
        workers=api_config.workers,
    )
