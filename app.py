import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from dubber import dub_video_to_hindi

app = FastAPI(title="AI Hindi Video Dubber")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

JOBS = {}
ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def run_dubbing_job(job_id: str, input_path: str, output_path: str, voice: str, keep_bg: bool):
    def update_status(progress: int, message: str):
        JOBS[job_id]["progress"] = progress
        JOBS[job_id]["message"] = message

    try:
        dub_video_to_hindi(input_path, output_path, voice, keep_bg, update_status)
        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["download_url"] = f"/api/video/{job_id}"
    except Exception as e:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["message"] = f"Error aaya: {str(e)}"
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


@app.get("/", response_class=HTMLResponse)
async def home():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    voice: str = Form("male"),
    keep_bg: bool = Form(True),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Valid video file select karein.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Sirf MP4, MKV, MOV, WEBM ya AVI video upload karein.")

    job_id = str(uuid.uuid4())[:8]
    input_path = os.path.join(UPLOAD_DIR, f"{job_id}{ext}")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}_hindi.mp4")

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    JOBS[job_id] = {
        "status": "processing",
        "progress": 5,
        "message": "Video upload ho gaya, processing shuru ho rahi hai...",
        "download_url": None,
    }
    background_tasks.add_task(run_dubbing_job, job_id, input_path, output_path, voice, keep_bg)
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job nahi mila.")
    return JOBS[job_id]


@app.get("/api/video/{job_id}")
async def get_video(job_id: str, download: bool = False):
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}_hindi.mp4")
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Video file nahi mili.")
    if download:
        return FileResponse(output_path, media_type="video/mp4", filename=f"hindi_dubbed_{job_id}.mp4")
    return FileResponse(output_path, media_type="video/mp4")
