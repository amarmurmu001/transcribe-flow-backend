FROM python:3.11-slim

WORKDIR /app

# Install system deps (ffmpeg needed for audio processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY main.py .

# Hugging Face Spaces uses port 7860; Render/Koyeb use PORT env var
ENV PORT=7860
ENV TRANSCRIBE_UPLOAD_DIR=/tmp/uploads

EXPOSE 7860

CMD uvicorn main:app --host 0.0.0.0 --port ${PORT}
