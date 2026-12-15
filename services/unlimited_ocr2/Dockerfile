FROM ghcr.io/astral-sh/uv:0.12.23@sha256:61d393e44e249f2e4b526b6c7ddcecce245946826e608e11c93ad4f5bba55b21 AS uv
FROM python:3.12-slim-bookworm@sha256:54c85f3c47607a77f32adec749d3c81d1348bf25833671f512b26a9b6d778cb3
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
