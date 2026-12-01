# TAE-Bench task container: one per benchmark run, destroyed afterwards. Internet access and passwordless sudo, no keys.
# General-purpose tooling only; domain capabilities (OCR, barcode, EXIF, PDF parsing, ASR) come from teb-tools.
# Each run starts from a per-task checkpoint image built FROM this one (materials and setup baked in).
FROM python:3.12-slim-bookworm

ARG http_proxy
ARG https_proxy
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        jq ripgrep sqlite3 unzip file less procps sudo curl git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# numpy pandas scipy openpyxl matplotlib sympy (matplotlib pulls in Pillow), at the versions of the evaluation image.
COPY requirements.lock /tmp/requirements.pinned
RUN pip install -r /tmp/requirements.pinned && rm /tmp/requirements.pinned && pip freeze > /opt/requirements.lock

RUN useradd --uid 1001 --create-home --shell /bin/bash task \
    && echo 'task ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/task && chmod 440 /etc/sudoers.d/task
COPY exec_server.py fsop.py /opt/teb/

ENV TEB_TASK_USER=task
WORKDIR /workspace
EXPOSE 8000
CMD ["python3", "/opt/teb/exec_server.py"]
