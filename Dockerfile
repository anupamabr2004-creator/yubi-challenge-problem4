# syntax=docker/dockerfile:1.7

FROM python:3.11-slim

WORKDIR /app

ENV HF_HOME=/opt/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/opt/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY requirements.txt ./requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.4.1+cpu"

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements.txt

RUN --mount=type=cache,target=/opt/huggingface \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('/opt/models/all-MiniLM-L6-v2')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VOXGUARD_MODEL_PATH=/opt/models/all-MiniLM-L6-v2

COPY src ./src
COPY tests ./tests

CMD ["/bin/sh", "-c", "pytest -v && python -m src.benchmark"]
