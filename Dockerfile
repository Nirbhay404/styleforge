# Container for Hugging Face Spaces (Docker SDK); also runs anywhere Docker does.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch first (the default PyPI build pulls ~2 GB of CUDA libraries)
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
 && pip install -r requirements.txt

COPY --chown=user . .
RUN mkdir -p static/uploads && chown -R user:user static/uploads

USER user
ENV PORT=7860 \
    DECODER_PATH=experiments/full/decoder_final.pth \
    UPLOAD_MAX_AGE=3600
EXPOSE 7860

# one process keeps a single copy of the model in memory; threads serve requests in parallel
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120 app:app"]
