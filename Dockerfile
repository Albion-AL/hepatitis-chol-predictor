# ─────────────────────────────────────────────────────────
# Dockerfile — hepatitis_chol_predictor
# Запускает Gradio-демо на порту 8080
#
# Сборка:
#   docker build -t hepatitis-chol .
#
# Запуск:
#   docker run -p 8080:8080 hepatitis-chol
#
# После запуска открыть браузер: http://localhost:8080
# ─────────────────────────────────────────────────────────

FROM python:3.11-slim

# Системные зависимости
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Рабочая директория
WORKDIR /app

# Копируем только requirements сначала — используем кеш слоёв Docker
COPY requirements.txt .

# Устанавливаем Python-зависимости
# TensorFlow опционален для сервиса — устанавливаем только нужные пакеты
RUN pip install --no-cache-dir \
        torch==2.2.2 \
        numpy==1.26.4 \
        pandas==2.2.2 \
        scikit-learn==1.4.2 \
        kagglehub==0.3.13 \
        gradio==4.31.5 \
        fastapi==0.111.0 \
        uvicorn[standard]==0.29.0 \
        pydantic==2.7.1

# Копируем исходный код проекта
COPY src/  ./src/
COPY api/  ./api/

# Порт Gradio-приложения
EXPOSE 8080

# Точка входа — Gradio-демо
CMD ["python", "api/gradio_app.py"]
