"""
app.py — FastAPI-сервис для предсказания уровня холестерина (CHOL).

Запуск локально:
    uvicorn api.app:app --host 0.0.0.0 --port 8081 --reload

OpenAPI документация доступна по адресу:
    http://localhost:8081/docs
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model import FNN_Small
from src.dataset import load_and_preprocess, CONT_COLS, AGE_BINS, AGE_LABELS, CAT_COLS
from src.utils import predict_single, evaluate_metrics
from src.dataset import RegressionDataset

# ────────────────────────────────────────────────────────────
# Инициализация приложения
# ────────────────────────────────────────────────────────────

app = FastAPI(
    title="Hepatitis C — CHOL Predictor",
    description=(
        "REST API для предсказания уровня общего холестерина (CHOL) "
        "по лабораторным показателям крови. "
        "Практическая работа №1 | Голиженко А.А., Дрокин В.О. | АДИИ-2"
    ),
    version="1.0.0",
)

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "model_weights.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Глобальные объекты (загружаются при старте сервера)
MODEL: FNN_Small | None = None
SCALER = None
FEATURE_ORDER: list[str] = []
VAL_DATA: tuple | None = None


@app.on_event("startup")
async def startup_event():
    """Загрузка / обучение модели при старте сервера."""
    global MODEL, SCALER, FEATURE_ORDER, VAL_DATA

    X_train, X_val, y_train, y_val, scaler = load_and_preprocess()
    SCALER = scaler
    VAL_DATA = (X_val, y_val)

    # Порядок признаков (нужен для выравнивания OHE при инференсе)
    FEATURE_ORDER.extend(_get_feature_order())

    if os.path.exists(WEIGHTS_PATH):
        checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
        MODEL = FNN_Small(checkpoint["input_dim"]).to(DEVICE)
        MODEL.load_state_dict(checkpoint["model_state"])
        print("Веса загружены из файла.")
    else:
        from torch.utils.data import DataLoader
        from src.utils import fit

        print("Обучаем модель с нуля...")
        MODEL = FNN_Small(X_train.shape[1]).to(DEVICE)
        train_loader = DataLoader(RegressionDataset(X_train, y_train), batch_size=32, shuffle=True)
        val_loader   = DataLoader(RegressionDataset(X_val,   y_val),   batch_size=32, shuffle=False)
        torch.manual_seed(42)
        fit(MODEL, train_loader, val_loader, epochs=100, lr=1e-3,
            optimizer_name="Adam", device=DEVICE, verbose_every=50)
        torch.save({"model_state": MODEL.state_dict(),
                    "input_dim": X_train.shape[1],
                    "scaler": SCALER}, WEIGHTS_PATH)

    MODEL.eval()
    print(f"Модель готова к работе на {DEVICE}.")


def _get_feature_order() -> list[str]:
    import kagglehub
    path = kagglehub.dataset_download("fedesoriano/hepatitis-c-dataset")
    df = pd.read_csv(path + "/HepatitisCdata.csv")
    df = df.drop(columns=["Unnamed: 0", "CHOL"], errors="ignore")
    cols_na = [c for c in df.columns if df[c].isna().sum() > 0]
    for col in cols_na:
        df[col] = df.groupby("Category")[col].transform(lambda x: x.fillna(x.median()))
    df["Age"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    df = pd.get_dummies(df, columns=CAT_COLS, drop_first=False)
    bool_c = df.select_dtypes(include="bool").columns
    df[bool_c] = df[bool_c].astype(int)
    return list(df.columns)


# ────────────────────────────────────────────────────────────
# Схемы запроса / ответа
# ────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Входные лабораторные данные пациента."""
    category: str = Field("0=Blood Donor", description="Диагностическая категория",
                          examples=["0=Blood Donor", "1=Hepatitis", "3=Cirrhosis"])
    age_group: str = Field("25-40", description="Возрастная группа",
                           examples=["<18", "18-25", "25-40", "40-60", "60+"])
    sex: str = Field("m", description="Пол: 'm' или 'f'")
    ALB:  float = Field(42.0,  description="Альбумин (г/л)")
    ALP:  float = Field(65.0,  description="Щелочная фосфатаза (МЕ/л)")
    ALT:  float = Field(20.0,  description="Аланинаминотрансфераза (МЕ/л)")
    AST:  float = Field(25.0,  description="Аспартатаминотрансфераза (МЕ/л)")
    BIL:  float = Field(8.0,   description="Билирубин (мкмоль/л)")
    CHE:  float = Field(8.5,   description="Холинэстераза (кМЕ/л)")
    CREA: float = Field(85.0,  description="Креатинин (мкмоль/л)")
    GGT:  float = Field(25.0,  description="Гамма-глутамилтрансфераза (МЕ/л)")
    PROT: float = Field(72.0,  description="Общий белок (г/л)")


class PredictResponse(BaseModel):
    """Результат предсказания."""
    chol_predicted: float = Field(..., description="Предсказанный уровень CHOL (ммоль/л)")
    model_name: str       = Field("FNN_Small", description="Использованная модель")
    device: str           = Field(..., description="Вычислитель")


class MetricsResponse(BaseModel):
    """Метрики качества модели на валидационной выборке."""
    MSE: float
    MAE: float
    R2:  float
    FPS: float


# ────────────────────────────────────────────────────────────
# Эндпоинты
# ────────────────────────────────────────────────────────────

@app.get("/", summary="Health check")
async def root():
    return {"status": "ok", "message": "CHOL Predictor API is running"}


@app.post("/predict", response_model=PredictResponse, summary="Предсказать уровень CHOL")
async def predict(req: PredictRequest):
    """
    Принимает лабораторные показатели пациента и возвращает
    предсказанный уровень общего холестерина (ммоль/л).
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")

    try:
        row = {
            "Category": req.category,
            "Age": req.age_group,
            "Sex": req.sex,
            "ALB": req.ALB, "ALP": req.ALP, "ALT": req.ALT, "AST": req.AST,
            "BIL": req.BIL, "CHE": req.CHE, "CREA": req.CREA,
            "GGT": req.GGT, "PROT": req.PROT,
        }
        df_row = pd.DataFrame([row])
        df_row = pd.get_dummies(df_row, columns=CAT_COLS, drop_first=False)
        bool_c = df_row.select_dtypes(include="bool").columns
        df_row[bool_c] = df_row[bool_c].astype(int)
        for col in FEATURE_ORDER:
            if col not in df_row.columns:
                df_row[col] = 0
        df_row = df_row[FEATURE_ORDER]

        x = df_row.values.astype(np.float32)
        n = len(CONT_COLS)
        x[:, :n] = SCALER.transform(x[:, :n])

        chol = predict_single(MODEL, x[0], device=DEVICE)
        return PredictResponse(chol_predicted=round(chol, 4),
                               model_name="FNN_Small",
                               device=DEVICE)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", response_model=MetricsResponse,
         summary="Метрики модели на валидационной выборке")
async def metrics():
    """Возвращает MSE, MAE, R² и FPS (скорость инференса) модели."""
    if MODEL is None or VAL_DATA is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")
    X_val, y_val = VAL_DATA
    m = evaluate_metrics(MODEL, X_val, y_val, device=DEVICE)
    return MetricsResponse(**m)
