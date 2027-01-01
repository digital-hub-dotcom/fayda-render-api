FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    fonts-noto-core \
    fonts-dejavu-core \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

ENV U2NET_HOME=/app/.u2net
ENV REMBG_MODEL=u2netp
ENV ALPHA_MATTING=0
ENV POST_PROCESS_MASK=0
ENV FORCE_REMBG=0
ENV OMP_NUM_THREADS=1
ENV ORT_NUM_THREADS=1
ENV MALLOC_ARENA_MAX=2
ENV PORT=7860

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache u2netp.onnx (~4.6 MB) during Docker build so cold starts never download at request time
RUN python -c "from rembg import new_session; new_session('u2netp')" || echo "u2netp pre-download skipped"

COPY . .

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 75"]
