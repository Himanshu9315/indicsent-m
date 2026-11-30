# IndicSent-M reproducible environment.
# CPU (default, works on Intel/Apple Silicon/Linux):  docker build -t indicsent-m .
# NVIDIA GPU (x86_64 only):  docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 -t indicsent-m:gpu .
FROM python:3.11-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    GRADIO_SERVER_NAME=0.0.0.0

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN pip install --index-url ${TORCH_INDEX} "torch>=2.2,<3" torchvision
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 7860 5000 8888
CMD ["python", "-m", "src.env_check"]
