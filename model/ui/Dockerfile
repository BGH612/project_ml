FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY requirements-ui.txt /app/requirements-ui.txt
RUN uv pip install --system -r /app/requirements-ui.txt

COPY front.py /app/front.py

CMD ["python", "front.py"]