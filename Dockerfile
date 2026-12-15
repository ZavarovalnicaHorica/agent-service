FROM python:3.12-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /data && chown 10001:10001 /data

USER 10001:10001
VOLUME ["/data"]
ENTRYPOINT ["python", "main.py"]
