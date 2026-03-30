"""
gradio_app.py — Демонстрационный Gradio-интерфейс для предсказания уровня холестерина.

Запуск локально:
    python api/gradio_app.py

Через Docker:
    docker build -t hepatitis-chol .
    docker run -p 8080:8080 hepatitis-chol
"""

from __future__ import annotations

import os
import sys

# Позволяет запускать как модуль из корня проекта
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import gradio as gr

from src.model import FNN_Small
from src.dataset import load_and_preprocess, CONT_COLS, AGE_BINS, AGE_LABELS, CAT_COLS
from src.utils import predict_single

# ────────────────────────────────────────────────────────────
# Загрузка модели (обучаем при старте, если нет сохранённых весов)
# ────────────────────────────────────────────────────────────

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "model_weights.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _train_and_save() -> tuple[FNN_Small, np.ndarray, np.ndarray, object]:
    """Обучает модель B и сохраняет веса."""
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.dataset import RegressionDataset
    from src.utils import fit

    X_train, X_val, y_train, y_val, scaler = load_and_preprocess()
    input_dim = X_train.shape[1]

    model = FNN_Small(input_dim).to(DEVICE)
    train_loader = DataLoader(RegressionDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader   = DataLoader(RegressionDataset(X_val,   y_val),   batch_size=32, shuffle=False)

    torch.manual_seed(42)
    fit(model, train_loader, val_loader, epochs=100, lr=1e-3,
        optimizer_name="Adam", device=DEVICE, verbose_every=50)

    torch.save({"model_state": model.state_dict(),
                "input_dim": input_dim,
                "scaler": scaler}, WEIGHTS_PATH)
    print(f"Веса сохранены: {WEIGHTS_PATH}")
    return model, X_val, y_val, scaler


def _load_model() -> tuple[FNN_Small, object]:
    """Загружает сохранённые веса или обучает с нуля."""
    if os.path.exists(WEIGHTS_PATH):
        checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
        model = FNN_Small(checkpoint["input_dim"]).to(DEVICE)
        model.load_state_dict(checkpoint["model_state"])
        scaler = checkpoint["scaler"]
        print("Веса загружены из файла.")
    else:
        print("Сохранённых весов нет — обучаем модель...")
        model, _, _, scaler = _train_and_save()
    model.eval()
    return model, scaler


print("Инициализация модели...")
MODEL, SCALER = _load_model()

# Порядок признаков после One-Hot (должен совпадать с dataset.py)
# Определяем динамически через прогон предобработки
_, _, _, _, _ = load_and_preprocess()  # чтобы узнать размерность

import pandas as pd
from sklearn.preprocessing import StandardScaler as _SS

def _get_feature_order() -> list[str]:
    """Возвращает список признаков в правильном порядке после OHE."""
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

FEATURE_ORDER = _get_feature_order()
print(f"Порядок признаков: {FEATURE_ORDER}")


# ────────────────────────────────────────────────────────────
# Функция предсказания
# ────────────────────────────────────────────────────────────

def predict_chol(
    category: str,
    age: str,
    sex: str,
    alb: float,
    alp: float,
    alt: float,
    ast: float,
    bil: float,
    che: float,
    crea: float,
    ggt: float,
    prot: float,
) -> str:
    """Предсказывает уровень CHOL по введённым данным."""
    try:
        # Формируем строку DataFrame с теми же преобразованиями, что в dataset.py
        row = {
            "Category": category,
            "Age": age,
            "Sex": sex,
            "ALB": alb, "ALP": alp, "ALT": alt, "AST": ast,
            "BIL": bil, "CHE": che, "CREA": crea, "GGT": ggt, "PROT": prot,
        }
        df_row = pd.DataFrame([row])

        # OHE
        df_row = pd.get_dummies(df_row, columns=CAT_COLS, drop_first=False)
        bool_c = df_row.select_dtypes(include="bool").columns
        df_row[bool_c] = df_row[bool_c].astype(int)

        # Добавляем недостающие OHE-столбцы (которые не появились из одного сэмпла)
        for col in FEATURE_ORDER:
            if col not in df_row.columns:
                df_row[col] = 0
        df_row = df_row[FEATURE_ORDER]  # выравниваем порядок

        # Масштабирование непрерывных признаков
        x = df_row.values.astype(np.float32)
        n = len(CONT_COLS)
        x[:, :n] = SCALER.transform(x[:, :n])

        result = predict_single(MODEL, x[0], device=DEVICE)
        return f"📊 Предсказанный уровень CHOL: **{result:.3f} ммоль/л**"
    except Exception as e:
        return f"⚠️ Ошибка: {e}"


# ────────────────────────────────────────────────────────────
# Gradio UI
# ────────────────────────────────────────────────────────────

CATEGORY_CHOICES = [
    "0=Blood Donor",
    "0s=suspect Blood Donor",
    "1=Hepatitis",
    "2=Fibrosis",
    "3=Cirrhosis",
]
AGE_CHOICES = ["<18", "18-25", "25-40", "40-60", "60+"]
SEX_CHOICES = ["m", "f"]

with gr.Blocks(title="Hepatitis C — Предсказание CHOL", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🩺 Предсказание уровня холестерина (CHOL)
        ### Практическая работа №1 | Голиженко А.А., Дрокин В.О. | АДИИ-2
        Введите лабораторные показатели пациента и нажмите **Предсказать**.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("#### Категориальные признаки")
            inp_category = gr.Dropdown(CATEGORY_CHOICES, label="Категория (Category)", value="0=Blood Donor")
            inp_age      = gr.Dropdown(AGE_CHOICES,      label="Возрастная группа (Age)", value="25-40")
            inp_sex      = gr.Dropdown(SEX_CHOICES,      label="Пол (Sex)", value="m")

        with gr.Column(scale=2):
            gr.Markdown("#### Биохимические показатели крови")
            with gr.Row():
                inp_alb  = gr.Number(label="ALB (альбумин)",         value=42.0)
                inp_alp  = gr.Number(label="ALP (щелочная фосфатаза)", value=65.0)
                inp_alt  = gr.Number(label="ALT (аланинаминотрансфераза)", value=20.0)
            with gr.Row():
                inp_ast  = gr.Number(label="AST (аспартатаминотрансфераза)", value=25.0)
                inp_bil  = gr.Number(label="BIL (билирубин)",         value=8.0)
                inp_che  = gr.Number(label="CHE (холинэстераза)",     value=8.5)
            with gr.Row():
                inp_crea = gr.Number(label="CREA (креатинин)",        value=85.0)
                inp_ggt  = gr.Number(label="GGT (гамма-глутамилтрансфераза)", value=25.0)
                inp_prot = gr.Number(label="PROT (белок общий)",      value=72.0)

    btn = gr.Button("🔬 Предсказать уровень CHOL", variant="primary")
    output = gr.Markdown(label="Результат")

    btn.click(
        fn=predict_chol,
        inputs=[inp_category, inp_age, inp_sex,
                inp_alb, inp_alp, inp_alt, inp_ast,
                inp_bil, inp_che, inp_crea, inp_ggt, inp_prot],
        outputs=output,
    )

    gr.Markdown(
        """
        ---
        **Модель:** FNN_Small (64 → 32 → 1, ReLU, Adam) | **Датасет:** Hepatitis C (Kaggle)
        """
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8080, share=False)
