FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CN_ALPR_CONFIG=/app/configs/default.yaml

WORKDIR /app

# OpenCV headless 运行时依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY cn_alpr ./cn_alpr
COPY configs ./configs
COPY models ./models
COPY demo ./demo

EXPOSE 8000

CMD ["uvicorn", "cn_alpr.service:app", "--host", "0.0.0.0", "--port", "8000"]
