FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
COPY --from=uv /uv /bin/uv
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libnuma1 libgomp1 build-essential && rm -rf /var/lib/apt/lists/*
COPY services/unlimited_ocr2/requirements.in services/unlimited_ocr2/requirements.lock services/unlimited_ocr2/audit-policy.json /srv/
COPY services/unlimited_ocr2/launch.py services/unlimited_ocr2/ocr_json.py services/unlimited_ocr2/ocr_wheel.py /srv/
RUN python /srv/ocr_wheel.py --out /tmp/ocr-wheels \
    && uv venv /venv \
    && uv pip sync --no-cache --python /venv/bin/python --require-hashes --find-links /tmp/ocr-wheels /srv/requirements.lock \
    && uv pip check --python /venv/bin/python \
    && rm -rf /tmp/ocr-wheels
COPY services/unlimited_ocr2/check_install.py /srv/check_install.py
RUN /venv/bin/python /srv/check_install.py
RUN useradd --uid 1000 --create-home app && mkdir -p /data/hf && chown -R app:app /data
# The pinned nvcc wheel supplies the toolkit; DeepGEMM discovers it through CUDA_HOME.
ENV CUDA_HOME=/venv/lib/python3.12/site-packages/nvidia/cu13
# SGLang JIT links -L$CUDA_HOME/lib64 -lcudart; PyPI supplies lib/libcudart.so.13.
RUN ln -s lib "$CUDA_HOME/lib64" \
    && ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so" \
    && echo "$CUDA_HOME/lib" > /etc/ld.so.conf.d/uocr-cuda.conf \
    && ldconfig
ENV PATH="/venv/bin:/venv/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH" \
    HF_HOME=/data/hf PYTHONUNBUFFERED=1 SGLANG_HOST=0.0.0.0
USER app
EXPOSE 10000
CMD ["python", "/srv/launch.py"]
