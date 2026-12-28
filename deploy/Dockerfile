FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# PP45 checks for clang++ even after the native caches are built.
RUN apt-get update && apt-get install -y --no-install-recommends clang make g++ \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/requirements.lock
RUN python -m pip install --no-cache-dir --only-binary=:all: --no-deps --require-hashes \
    -r /tmp/requirements.lock
WORKDIR /app
COPY app/ ./
RUN if [ -d projects/pp45 ]; then make -j1 build PYTHON=python; fi && \
    if [ -f deploy/gd_inference.json ]; then python -B -m evolution.gd_native; fi && \
    chmod -R a+rX /app
ENTRYPOINT ["python", "-B", "-m", "services.server"]
