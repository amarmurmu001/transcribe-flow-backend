import os
import sys
import json
import uuid
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ---------------------------------------------------------------------------
# Model lazy-loading — only imported when /transcribe is first hit
# ---------------------------------------------------------------------------
_model = None
_model_lock = asyncio.Lock()

UPLOAD_DIR = Path(os.environ.get("TRANSCRIBE_UPLOAD_DIR", "/tmp/transcribe-uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4", ".webm", ".aac", ".wma"}


def get_model():
    """Lazy-load the whisper model."""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        compute_type = "int8"
        print("⏳ Loading faster-whisper model (tiny)...", file=sys.stderr)
        _model = WhisperModel("tiny", device="cpu", compute_type=compute_type)
        print("✅ Model loaded.", file=sys.stderr)
    return _model


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm the model on startup
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_model)
    yield


app = FastAPI(title="TranscribeFlow API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return {
        "app": "TranscribeFlow API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/api/health",
            "transcribe": "/api/transcribe",
        },
    }

@app.get("/api/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(None),
    response_format: str = Form("default"),
):
    # Validate extension
    ext = Path(file.filename or "audio.mp3").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # Save upload
    file_id = str(uuid.uuid4())
    dest = UPLOAD_DIR / f"{file_id}{ext}"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file upload")
    dest.write_bytes(content)

    try:
        model = await asyncio.get_event_loop().run_in_executor(None, get_model)

        # Run transcription in thread pool
        loop = asyncio.get_event_loop()
        segments, info = await loop.run_in_executor(
            None,
            lambda: model.transcribe(
                str(dest),
                language=language if language else None,
                beam_size=5,
                vad_filter=True,
            ),
        )

        seg_list = list(segments)

        # Build output
        detected_lang = info.language if info else "?"
        lang_prob = round(info.language_probability, 3) if info else 0

        result = {
            "language": detected_lang,
            "language_probability": lang_prob,
            "duration": round(info.duration, 2) if info else 0,
            "segments": [],
        }

        for seg in seg_list:
            result["segments"].append({
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
            })

        # Format line-by-line output for default format
        lines = []
        for seg in seg_list:
            ts = format_ts(seg.start)
            lines.append(f"[{ts}] {seg.text.strip()}")
        result["text"] = "\n".join(lines)

        # SRT format
        srt_lines = []
        for idx, seg in enumerate(seg_list, 1):
            start_s = format_ts_srt(seg.start)
            end_s = format_ts_srt(seg.end)
            srt_lines.append(f"{idx}\n{start_s} --> {end_s}\n{seg.text.strip()}")
        result["srt"] = "\n\n".join(srt_lines)

        return JSONResponse(content=result)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        # Cleanup uploaded file
        if dest.exists():
            dest.unlink()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def format_ts(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"

def format_ts_srt(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
