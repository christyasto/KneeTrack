ARG PYTHON_IMAGE=python:3.11.18-slim-bookworm
FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home app \
    && mkdir -p /data /release && chown app:app /data
COPY --chown=app:app knee_demo ./knee_demo
USER app:app
ENV KNEE_DATA_DIR=/data KNEE_RELEASE_DIR=/release KNEE_SECRET_FILE=/run/secrets/signing.key
EXPOSE 8000
CMD ["python", "-m", "knee_demo.app"]

FROM runtime AS test
USER root
COPY requirements-test.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-test.txt
COPY --chown=app:app tests ./tests
USER app:app
CMD ["python", "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]

FROM runtime AS production

