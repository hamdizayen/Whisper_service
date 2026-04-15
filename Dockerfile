# Multi-stage — builder compiles C extensions, runtime keeps image lean 
  
# ── Stage 1: Builder ───────────────────────────────────────────────── 
FROM python:3.11.9-slim AS builder 
RUN apt-get update && apt-get install -y --no-install-recommends \ 
    build-essential gcc && rm -rf /var/lib/apt/lists/*
WORKDIR /build 
COPY requirements.txt . 
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt 
  
# ── Stage 2: Runtime ───────────────────────────────────────────────── 
FROM python:3.11.9-slim AS runtime 
  
# FFmpeg binary + OpenMP (required by CTranslate2) 
RUN apt-get update && apt-get install -y --no-install-recommends \ 
    ffmpeg libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY --from=builder /install /usr/local 
WORKDIR /app 
COPY main.py preprocessor.py . 
  
# Pre-bake model weights into the image 
# → No 145 MB download on first run — instant startup for the boss demo 
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8'); print('Model baked into image successfully')" 
  
# CPU thread tuning 
ENV CT2_INTER_THREADS=4 
ENV CT2_INTRA_THREADS=1 
  
EXPOSE 8001 
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \ 
    CMD curl -f http://localhost:8001/health || exit 1 
    
CMD ["uvicorn","main:app","--host","0.0.0.0","--port","8001","--workers","1"]