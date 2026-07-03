FROM nvcr.io/nvidia/cuda:13.0.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    git \
    python3 \
    python3-pip \
    python3-venv \
    python3-numpy \
    python3-pandas \
    python3-matplotlib \
    python3-yaml \
    python3-tabulate \
    python3-rich \
    jq \
    curl \
    ca-certificates \
    pkg-config \
    binutils \
    linux-tools-common \
    && rm -rf /var/lib/apt/lists/*

RUN (python3 -m pip install --break-system-packages --index-url https://pypi.org/simple \
    numpy pandas matplotlib pyyaml tabulate rich || true) && \
    python3 - <<'PY'
import matplotlib
import numpy
import pandas
import rich
import tabulate
import yaml
print("Python analysis packages import successfully")
PY

WORKDIR /workspace
