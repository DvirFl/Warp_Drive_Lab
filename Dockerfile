# syntax=docker/dockerfile:1
#
# Warp Metric Discovery Lab. Targets:  runtime (default: CLI, API, UI)  |  dev (adds pytest, ruff, mypy).
#   docker build -t warp-lab .
#   docker build --target dev -t warp-lab:dev .
# GPU (Linux host with the NVIDIA container toolkit; never run on a GPU by the authors, see docs/DOCKER.md):
#   docker build --build-arg EXTRAS="ui,api,training,gpu-gtx1650s" -t warp-lab:gpu .
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS base
# pip extras of pyproject.toml to install (jax >= 0.12 needs Python >= 3.12)
ARG EXTRAS="ui,api,training,jax"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# 1) dependencies in their own layer: only pyproject.toml changes invalidate it
COPY pyproject.toml ./
COPY docker/requirements.py /tmp/requirements.py
RUN python /tmp/requirements.py "${EXTRAS}" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# 2) the project, installed editable: the code locates data/ and artifacts/ relative to the source tree
COPY . .
RUN pip install --no-deps -e . \
    && useradd --create-home --uid 1000 warp \
    && chown -R warp:warp /app
USER warp
ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["warp-lab", "--help"]

FROM base AS dev
USER root
RUN pip install "pytest>=7.4" "pytest-cov" "ruff>=0.4" "mypy>=1.7"
USER warp

FROM base AS runtime
