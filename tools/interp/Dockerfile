# CPU-only image for running okc submissions' Triton kernels under TRITON_INTERPRET=1.
# Versions match the judge (torch 2.14.1, triton 3.8.0); no GPU, so correctness only, never timing.
FROM python:3.12-slim
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
 && pip install --no-cache-dir triton==3.8.0 numpy
ENV TRITON_INTERPRET=1
WORKDIR /work
