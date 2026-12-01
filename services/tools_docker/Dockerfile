FROM python:3.12-slim-bookworm

ARG http_proxy
ARG https_proxy
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# exiftool: EXIF; libzbar0: pyzbar; ffmpeg: audio decode; libreoffice: DOCX/PPTX pagination;
# fonts-noto-cjk: CJK rendering; espeak-ng: speech fixtures; libgl1/libglib2.0-0: opencv runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libimage-exiftool-perl libzbar0 ffmpeg \
        libreoffice-writer-nogui libreoffice-impress-nogui libreoffice-calc-nogui \
        fonts-noto-cjk fonts-dejavu-core espeak-ng \
        libgl1 libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# torchaudio must come from the same CUDA 12.8 index: beat_this depends on it and the PyPI wheel targets CUDA 13.
RUN pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128

WORKDIR /app
# The pinned versions of the evaluation image (requirements.lock); requirements.in only lists the direct dependencies.
COPY requirements.in /app/requirements.in
COPY requirements.lock /tmp/requirements.pinned
RUN pip install -r /tmp/requirements.pinned --extra-index-url https://download.pytorch.org/whl/cu128 \
    && rm /tmp/requirements.pinned && pip freeze > /app/requirements.lock

# Frozen ECB euro reference rates (history). The snapshot date is recorded next to the data.
RUN mkdir -p /app/data && cd /app/data \
    && curl -fsSL -o eurofxref-hist.zip https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip \
    && python -c "import zipfile; zipfile.ZipFile('eurofxref-hist.zip').extractall('.')" \
    && rm eurofxref-hist.zip \
    && date -u +%Y-%m-%d > eurofxref-hist.snapshot_date

# RapidOCR fetches its ONNX weights on first use; bake them into the image.
RUN python -c "from rapidocr import RapidOCR; RapidOCR()"

# ripgrep backs the glob/grep tools.
RUN apt-get update && apt-get install -y --no-install-recommends ripgrep && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY tests /app/tests
RUN pip install --no-deps -e /app

ENV http_proxy= https_proxy= \
    TEB_WORKSPACE=/workspace \
    TEB_CACHE=/cache \
    TEB_LOGS=/logs \
    HF_HOME=/models/hf \
    TEB_DATA=/app/data

WORKDIR /workspace
EXPOSE 8080
CMD ["python", "-m", "teb_tools.server"]
