# Hepatitis C — CHOL Predictor

**Практическая работа №1** по курсу «Продвинутое компьютерное зрение с применением TensorFlow»

Авторы:
- **Голиженко Алексей Андреевич**, гр. **АДИИ-2**
- **Дрокин Валентин Олегович**, гр. **АДИИ-2**

---

## Описание проекта

Задача — предсказание уровня общего холестерина (CHOL, ммоль/л) по лабораторным показателям крови пациента. Используется датасет [Hepatitis C](https://www.kaggle.com/datasets/fedesoriano/hepatitis-c-dataset) с Kaggle (615 пациентов, 13 признаков).

### Архитектура модели

```
FNN_Small: Input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1)
```

Оптимизатор: **Adam**, Loss: **MSE**, Метрики: MAE, R², FPS.

---

## Структура проекта

```
hepatitis_chol_predictor/
├── src/
│   ├── __init__.py       # Пакет: экспорт модулей
│   ├── model.py          # Архитектуры FNN_Large и FNN_Small (PyTorch)
│   ├── dataset.py        # Загрузка, предобработка, RegressionDataset
│   └── utils.py          # Обучение, метрики, инференс
├── api/
│   ├── gradio_app.py     # Gradio-демо (порт 8080)
│   └── app.py            # FastAPI REST API (порт 8081)
├── notebooks/
│   └── PR1_Golizhenco_ADII2.ipynb  # Исследовательский ноутбук
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

---

## Быстрый старт — Docker

> Требования: [Docker](https://www.docker.com/get-started) установлен и запущен.

### 1. Сборка образа

```bash
docker build -t hepatitis-chol .
```

### 2. Запуск Gradio-интерфейса

```bash
docker run -p 8080:8080 hepatitis-chol
```

Открыть в браузере: **http://localhost:8080**

При первом запуске модель обучается автоматически (~1–2 минуты). Веса сохраняются в контейнере.

---

## Локальный запуск (без Docker)

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Gradio-демо

```bash
python api/gradio_app.py
```

Открыть: http://localhost:8080

### FastAPI REST API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8081 --reload
```

Swagger документация: http://localhost:8081/docs

#### Пример запроса к API

```bash
curl -X POST http://localhost:8081/predict \
  -H "Content-Type: application/json" \
  -d '{
    "category": "0=Blood Donor",
    "age_group": "25-40",
    "sex": "m",
    "ALB": 42.0, "ALP": 65.0, "ALT": 20.0, "AST": 25.0,
    "BIL": 8.0,  "CHE": 8.5,  "CREA": 85.0,
    "GGT": 25.0, "PROT": 72.0
  }'
```

Ответ:

```json
{
  "chol_predicted": 4.823,
  "model_name": "FNN_Small",
  "device": "cpu"
}
```

---

## API эндпоинты (FastAPI)

| Метод | Путь | Описание |
|-------|------|----------|
| `GET`  | `/`         | Health check |
| `POST` | `/predict`  | Предсказать CHOL по лабораторным данным |
| `GET`  | `/metrics`  | MSE, MAE, R², FPS модели на val-выборке |

---

## Зависимости

Основные версии зафиксированы в `requirements.txt`:

| Пакет | Версия |
|-------|--------|
| torch | 2.2.2 |
| gradio | 4.31.5 |
| fastapi | 0.111.0 |
| scikit-learn | 1.4.2 |
| pandas | 2.2.2 |

---

## Ноутбук

Исследовательский ноутбук с полным EDA, предобработкой, обучением 4 моделей (PyTorch + TensorFlow) и сравнением метрик находится в `notebooks/PR1_Golizhenco_ADII2.ipynb`.

Запустить на Google Colab или Kaggle Notebooks (GPU рекомендуется).
