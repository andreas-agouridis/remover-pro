import os
import uuid
import asyncio
import subprocess
import threading
import fractions
from io import BytesIO
from pathlib import Path
from typing import Optional

import av
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import imageio_ffmpeg
import uvicorn

from rembg import remove, new_session

UPLOAD_DIR = Path("uploads")
RESULT_DIR = Path("results")
MAX_SIZE_MB = 100
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/bmp", "image/tiff"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska", "video/x-msvideo", "video/ogg", "video/3gpp", "video/mpeg"}

FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()

app = FastAPI(title="Background Remover Pro", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

image_session = new_session("u2net")
video_session = new_session("u2netp")

jobs: dict[str, dict] = {}


def validate_image(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(400, f"Unsupported image format: {file.content_type}")
    data = file.file.read()
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"File too large ({MAX_SIZE_MB}MB max)")
    file.file.seek(0)
    return data


def validate_video(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(400, f"Unsupported video format: {file.content_type}. Use MP4, WebM, MOV, MKV, AVI.")
    data = file.file.read()
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"Video too large ({MAX_SIZE_MB}MB max)")
    file.file.seek(0)
    return data


def save_upload(data: bytes, ext: str = "png") -> tuple[Path, str]:
    name = f"{uuid.uuid4().hex}.{ext}"
    path = UPLOAD_DIR / name
    with open(path, "wb") as f:
        f.write(data)
    return path, name


def process_image(input_path: Path, output_path: Path, replace_color: str | None = None, replace_image: Path | None = None) -> Path:
    with open(input_path, "rb") as f:
        input_data = f.read()
    result_data = remove(input_data, session=image_session)
    if replace_color or replace_image:
        foreground = Image.open(BytesIO(result_data)).convert("RGBA")
        if replace_image:
            bg = Image.open(replace_image).convert("RGBA")
            bg = bg.resize(foreground.size, Image.LANCZOS)
        else:
            r = int(replace_color[1:3], 16)
            g = int(replace_color[3:5], 16)
            b = int(replace_color[5:7], 16)
            bg = Image.new("RGBA", foreground.size, (r, g, b, 255))
        combined = Image.alpha_composite(bg, foreground)
        combined.save(output_path, "PNG")
        return output_path
    with open(output_path, "wb") as f:
        f.write(result_data)
    return output_path


def probe_video(path: Path) -> dict:
    width = height = 0
    fps = 30.0
    duration = 0.0
    codec = "unknown"
    has_audio = False
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            width = stream.width
            height = stream.height
            fps = float(stream.average_rate) if stream.average_rate else 30.0
            codec = stream.codec_context.name
            has_audio = len(container.streams.audio) > 0
    except Exception:
        pass
    try:
        result = subprocess.run(
            [FFMPEG_BIN, "-i", str(path)],
            capture_output=True, text=True, timeout=10
        )
        for line in result.stderr.split("\n"):
            if "Duration" in line:
                parts = line.split("Duration:")[1].split(",")[0].strip().split(":")
                if len(parts) == 3:
                    duration = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except Exception:
        pass
    total_frames = int(duration * fps) if duration > 0 else 0
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "duration": round(duration, 2),
        "total_frames": total_frames,
        "codec": codec,
        "has_audio": has_audio,
    }


def composite_frame(foreground_rgba: Image.Image, bg_r: int, bg_g: int, bg_b: int) -> np.ndarray:
    bg = Image.new("RGBA", foreground_rgba.size, (bg_r, bg_g, bg_b, 255))
    combined = Image.alpha_composite(bg, foreground_rgba).convert("RGB")
    return np.array(combined)


def encode_frame_yuv(rgb: np.ndarray, dst_w: int, dst_h: int) -> av.VideoFrame:
    yuv = Image.fromarray(rgb).convert("YCbCr").resize((dst_w, dst_h), Image.BILINEAR)
    return av.VideoFrame.from_ndarray(np.array(yuv), format="yuv420p")


def process_video_job(
    job_id: str,
    input_path: Path,
    output_path: Path,
    bg_mode: str,
    bg_color: Optional[str],
    max_dim: int,
    target_fps: float,
    transparent: bool,
):
    jobs[job_id].update({"status": "processing", "progress": 0, "frames_done": 0, "error": None})
    try:
        with av.open(str(input_path)) as in_container:
            in_stream = in_container.streams.video[0]
            in_stream.thread_type = "AUTO"
            src_fps = float(in_stream.average_rate) if in_stream.average_rate else 30.0
            src_w, src_h = in_stream.width, in_stream.height

            scale = min(1.0, max_dim / max(src_w, src_h))
            dst_w = max(2, int(src_w * scale) // 2 * 2)
            dst_h = max(2, int(src_h * scale) // 2 * 2)

            frame_skip = 1
            if target_fps > 0 and target_fps < src_fps:
                frame_skip = max(1, int(round(src_fps / target_fps)))

            out_fps = target_fps if target_fps > 0 else src_fps
            if frame_skip > 1 and target_fps <= 0:
                out_fps = src_fps / frame_skip

            sample_duration = float(in_container.duration) / 1_000_000 if in_container.duration else 0
            if sample_duration <= 0:
                try:
                    probe = subprocess.run(
                        [FFMPEG_BIN, "-i", str(input_path)],
                        capture_output=True, text=True, timeout=10
                    )
                    for line in probe.stderr.split("\n"):
                        if "Duration" in line:
                            parts = line.split("Duration:")[1].split(",")[0].strip().split(":")
                            if len(parts) == 3:
                                sample_duration = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                except Exception:
                    sample_duration = 0

            total_frames_est = int(sample_duration * out_fps) if sample_duration > 0 else 0

            jobs[job_id]["total_frames"] = total_frames_est
            jobs[job_id]["output_resolution"] = f"{dst_w}x{dst_h}"
            jobs[job_id]["output_fps"] = round(out_fps, 2)

            if transparent:
                pix_fmt_in = "rgba"
                pix_fmt_out = "yuva420p"
                vcodec = "libvpx-vp9"
                container_format = "webm"
            else:
                pix_fmt_in = "rgb24"
                pix_fmt_out = "yuv420p"
                vcodec = "libx264"
                container_format = "mp4"

            fps_fraction = fractions.Fraction(out_fps).limit_denominator(100) if out_fps > 0 else fractions.Fraction(30, 1)

            with av.open(str(output_path), mode="w", format=container_format) as out_container:
                out_stream = out_container.add_stream(vcodec, rate=fps_fraction)
                out_stream.width = dst_w
                out_stream.height = dst_h
                out_stream.pix_fmt = pix_fmt_out
                if vcodec == "libx264":
                    out_stream.options = {"crf": "23", "preset": "fast"}
                elif vcodec == "libvpx-vp9":
                    out_stream.options = {"crf": "30", "b:v": "0", "deadline": "realtime", "cpu-used": "8"}

                bg_r, bg_g, bg_b = 0, 0, 0
                if bg_color and not transparent:
                    bg_r = int(bg_color[1:3], 16)
                    bg_g = int(bg_color[3:5], 16)
                    bg_b = int(bg_color[5:7], 16)

                frame_count = 0
                decoded_count = 0
                last_pct = -1
                out_tb = out_stream.time_base
                if out_tb is None:
                    out_tb = fractions.Fraction(1, fps_fraction)

                for frame in in_container.decode(in_stream):
                    if frame_count % frame_skip != 0:
                        frame_count += 1
                        continue
                    
                    arr = frame.to_ndarray(format="rgb24")
                    # Ensure the array is resized to dst_w, dst_h before processing for consistency and speed
                    if (arr.shape[1], arr.shape[0]) != (dst_w, dst_h):
                        pil = Image.fromarray(arr).resize((dst_w, dst_h), Image.BILINEAR)
                        arr = np.array(pil)

                    pil_img = Image.fromarray(arr).convert("RGBA")
                    foreground = remove(pil_img, session=video_session, only_mask=False).convert("RGBA")

                    if transparent:
                        # Convert RGBA to YUVA420P preserving alpha
                        frame_rgba = av.VideoFrame.from_ndarray(np.array(foreground), format="rgba")
                        new_frame = frame_rgba.reformat(format="yuva420p")
                    else:
                        rgb_arr = composite_frame(foreground, bg_r, bg_g, bg_b)
                        # Convert RGB to YUV420P
                        frame_rgb = av.VideoFrame.from_ndarray(rgb_arr, format="rgb24")
                        new_frame = frame_rgb.reformat(format="yuv420p")

                    new_frame.pts = decoded_count
                    new_frame.time_base = out_tb
                    for packet in out_stream.encode(new_frame):
                        out_container.mux(packet)

                    decoded_count += 1
                    frame_count += 1

                    if total_frames_est > 0:
                        pct = min(95, int(decoded_count / total_frames_est * 100))
                        if pct != last_pct:
                            jobs[job_id]["progress"] = pct
                            last_pct = pct
                    jobs[job_id]["frames_done"] = decoded_count

                for packet in out_stream.encode():
                    out_container.mux(packet)

        jobs[job_id]["progress"] = 97
        jobs[job_id]["frames_done"] = decoded_count
        jobs[job_id]["actual_frames"] = decoded_count

        audio_added = False
        if jobs[job_id].get("preserve_audio", True):
            try:
                audio_added = mux_audio(input_path, output_path, transparent)
            except Exception as e:
                jobs[job_id]["audio_error"] = str(e)
                audio_added = False

        jobs[job_id]["progress"] = 100
        jobs[job_id]["status"] = "done"
        jobs[job_id]["output_url"] = f"/results/{output_path.name}"
        jobs[job_id]["has_audio"] = audio_added
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)
        import traceback
        traceback.print_exc()


def mux_audio(input_path: Path, output_path: Path, transparent: bool) -> bool:
    ext = "webm" if transparent else "mp4"
    tmp_output = output_path.with_suffix(f".tmp.{ext}")
    try:
        probe = subprocess.run(
            [FFMPEG_BIN, "-i", str(input_path)],
            capture_output=True, text=True, timeout=10
        )
        audio_present = "Audio:" in probe.stderr
    except Exception:
        audio_present = False
    if not audio_present:
        return False

    cmd = [
        FFMPEG_BIN, "-y",
        "-i", str(output_path),
        "-i", str(input_path),
        "-c:v", "copy",
        "-c:a", "aac" if ext == "mp4" else "libopus",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        str(tmp_output)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode == 0 and tmp_output.exists() and tmp_output.stat().st_size > 0:
        os.replace(tmp_output, output_path)
        return True
    if tmp_output.exists():
        tmp_output.unlink()
    return False


@app.get("/")
async def root():
    with open("static/index.html", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.post("/api/remove-bg")
async def remove_bg(file: UploadFile = File(...)):
    data = validate_image(file)
    ext = file.content_type.split("/")[1].replace("jpeg", "jpg")
    input_path, name = save_upload(data, ext)
    output_name = f"no-bg-{name.rsplit('.', 1)[0]}.png"
    output_path = RESULT_DIR / output_name
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, process_image, input_path, output_path, None, None)
    return JSONResponse({"url": f"/results/{output_name}", "filename": output_name})


@app.post("/api/replace-bg-color")
async def replace_bg_color(file: UploadFile = File(...), color: str = Form(...)):
    data = validate_image(file)
    ext = file.content_type.split("/")[1].replace("jpeg", "jpg")
    input_path, name = save_upload(data, ext)
    output_name = f"recolored-{name.rsplit('.', 1)[0]}.png"
    output_path = RESULT_DIR / output_name
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, process_image, input_path, output_path, color, None)
    return JSONResponse({"url": f"/results/{output_name}", "filename": output_name})


@app.post("/api/replace-bg-image")
async def replace_bg_image(file: UploadFile = File(...), bg_file: UploadFile = File(...)):
    data = validate_image(file)
    ext = file.content_type.split("/")[1].replace("jpeg", "jpg")
    input_path, name = save_upload(data, ext)
    bg_data = validate_image(bg_file)
    bg_ext = bg_file.content_type.split("/")[1].replace("jpeg", "jpg")
    bg_path, _ = save_upload(bg_data, bg_ext)
    output_name = f"replaced-{name.rsplit('.', 1)[0]}.png"
    output_path = RESULT_DIR / output_name
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, process_image, input_path, output_path, None, bg_path)
    return JSONResponse({"url": f"/results/{output_name}", "filename": output_name})


@app.post("/api/batch-process")
async def batch_process(files: list[UploadFile] = File(...)):
    tasks = []
    for f in files:
        data = validate_image(f)
        ext = f.content_type.split("/")[1].replace("jpeg", "jpg")
        input_path, name = save_upload(data, ext)
        output_name = f"batch-{name.rsplit('.', 1)[0]}.png"
        output_path = RESULT_DIR / output_name
        tasks.append((input_path, output_path))
    loop = asyncio.get_event_loop()
    results = []
    for input_path, output_path in tasks:
        await loop.run_in_executor(None, process_image, input_path, output_path, None, None)
        results.append(f"/results/{output_path.name}")
    return JSONResponse({"urls": results})


@app.post("/api/upload-video")
async def upload_video(file: UploadFile = File(...)):
    data = validate_video(file)
    ext_map = {
        "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov",
        "video/x-matroska": "mkv", "video/x-msvideo": "avi", "video/ogg": "ogv",
        "video/3gpp": "3gp", "video/mpeg": "mpeg"
    }
    ext = ext_map.get(file.content_type, "mp4")
    job_id = uuid.uuid4().hex
    input_path, name = save_upload(data, ext)
    try:
        info = probe_video(input_path)
    except Exception as e:
        input_path.unlink()
        raise HTTPException(400, f"Could not read video: {e}")
    jobs[job_id] = {
        "status": "uploaded",
        "filename": file.filename,
        "input_path": str(input_path),
        "info": info,
    }
    return JSONResponse({
        "job_id": job_id,
        "filename": file.filename,
        **info,
    })


@app.post("/api/process-video/{job_id}")
async def process_video(
    job_id: str,
    background_tasks: BackgroundTasks,
    mode: str = Form("transparent"),
    color: str = Form("#00ff00"),
    max_dim: int = Form(1280),
    target_fps: float = Form(0),
    preserve_audio: str = Form("true"),
):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    input_path = Path(job["input_path"])
    transparent = mode == "transparent"
    ext = "webm" if transparent else "mp4"
    output_name = f"video-{job_id}.{ext}"
    output_path = RESULT_DIR / output_name
    job["preserve_audio"] = preserve_audio.lower() in ("true", "1", "yes")
    job["output_path"] = str(output_path)
    job["mode"] = mode
    job["color"] = color
    job["max_dim"] = max_dim
    job["target_fps"] = target_fps
    job["transparent"] = transparent

    thread = threading.Thread(
        target=process_video_job,
        args=(job_id, input_path, output_path, mode, color, max_dim, target_fps, transparent),
        daemon=True,
    )
    thread.start()
    return JSONResponse({"job_id": job_id, "status": "processing"})


@app.get("/api/video-status/{job_id}")
async def video_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    return JSONResponse({
        "job_id": job_id,
        "status": job.get("status", "unknown"),
        "progress": job.get("progress", 0),
        "frames_done": job.get("frames_done", 0),
        "total_frames": job.get("total_frames", 0),
        "output_url": job.get("output_url"),
        "error": job.get("error"),
        "has_audio": job.get("has_audio", False),
        "info": job.get("info", {}),
        "output_resolution": job.get("output_resolution"),
        "output_fps": job.get("output_fps"),
        "actual_frames": job.get("actual_frames"),
        "mode": job.get("mode"),
    })


app.mount("/results", StaticFiles(directory="results"), name="results")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
