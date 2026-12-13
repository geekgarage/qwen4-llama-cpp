FROM python:3.12-slim
ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir "uvicorn>=0.30" "httpx>=0.27" "starlette>=0.40"
RUN useradd -r -M -d /app app && mkdir -p /data && chown app /data
WORKDIR /app
COPY server.py /app/server.py
USER app
EXPOSE 8080
CMD ["python", "/app/server.py"]
