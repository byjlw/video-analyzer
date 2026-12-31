FROM python:3.12-slim

# ffmpeg: audio extraction; libgl1/libglib2.0-0: required by opencv-python
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# CPU-only torch keeps the image several GB smaller than the default CUDA build.
# setuptools is capped because video_analyzer imports pkg_resources, which newer
# releases no longer ship.
RUN pip install "setuptools<81" \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /src
COPY requirements.txt ./
# faster-whisper still uses an av.open() argument that newer PyAV releases removed
RUN pip install -r requirements.txt "av<18"

COPY setup.py MANIFEST.in readme.md LICENSE ./
COPY video_analyzer ./video_analyzer
COPY video-analyzer-ui ./video-analyzer-ui
RUN pip install . ./video-analyzer-ui

# Relative paths such as videos/clip.mp4 and output/ resolve against this directory
WORKDIR /workspace
ENTRYPOINT ["video-analyzer"]
CMD ["--help"]
