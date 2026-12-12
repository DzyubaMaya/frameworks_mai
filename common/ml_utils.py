"""Общие функции для всех лабораторных работ.

Здесь собрано то, что должно быть одинаковым во всех пяти лабораторных, чтобы
результаты разных алгоритмов были сопоставимы:
  * загрузка и очистка датасетов;
  * фиксированное разбиение на train / test (один и тот же random_state);
  * базовые (минимальные) и улучшенные (feature engineering) наборы признаков;
  * расчёт метрик качества;
  * журнал результатов, который сохраняется в results/*.csv и потом
    читается итоговым ноутбуком comparison.ipynb.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_recall_curve, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


# Классификация: Telco Customer Churn
TELCO_TARGET = "Churn"
TELCO_SERVICES = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
TELCO_CAT = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
TELCO_NUM = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
TELCO_NEW_NUM = [
    "n_services", "avg_monthly_charge", "charge_growth", "log_tenure",
    "is_new_client", "month_to_month", "fiber_no_support",
]


def load_telco() -> pd.DataFrame:
    """Читает CSV, приводит TotalCharges к числу и кодирует целевую переменную 0/1."""
    df = pd.read_csv(DATA_DIR / "Telco-Customer-Churn.csv")
    # у 11 новых клиентов (tenure = 0) TotalCharges записан пробелом -> NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TELCO_TARGET] = (df[TELCO_TARGET] == "Yes").astype(int)
    return df


def split_telco(df: pd.DataFrame):
    """Стратифицированное разбиение 80/20: доля ушедших клиентов одинакова в train и test."""
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TELCO_TARGET], random_state=RANDOM_STATE
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def telco_baseline_features(train: pd.DataFrame, test: pd.DataFrame):
    """Минимальная подготовка для бейзлайна: заполнение пропусков нулём + one-hot (get_dummies)."""
    def prep(d):
        X = d.drop(columns=["customerID", TELCO_TARGET]).copy()
        X["TotalCharges"] = X["TotalCharges"].fillna(0)
        return X

    X_train = pd.get_dummies(prep(train), drop_first=True, dtype=float)
    X_test = pd.get_dummies(prep(test), drop_first=True, dtype=float)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train, train[TELCO_TARGET].values, X_test, test[TELCO_TARGET].values


def telco_engineer(d: pd.DataFrame) -> pd.DataFrame:
    """Новые признаки для задачи оттока (гипотеза о feature engineering)."""
    X = d.drop(columns=["customerID", TELCO_TARGET], errors="ignore").copy()
    X["TotalCharges"] = X["TotalCharges"].fillna(X["MonthlyCharges"] * X["tenure"])
    # сколько услуг подключено у клиента: чем больше, тем сильнее «привязка» к оператору
    X["n_services"] = (X[TELCO_SERVICES] == "Yes").sum(axis=1) + (X["InternetService"] != "No")
    # средний фактический платёж за месяц и его отличие от текущего тарифа (рост цены)
    X["avg_monthly_charge"] = np.where(
        X["tenure"] > 0, X["TotalCharges"] / X["tenure"].clip(lower=1), X["MonthlyCharges"]
    )
    X["charge_growth"] = X["MonthlyCharges"] - X["avg_monthly_charge"]
    # срок жизни клиента: логарифм и флаг «новый клиент» (первые полгода — самый высокий отток)
    X["log_tenure"] = np.log1p(X["tenure"])
    X["is_new_client"] = (X["tenure"] <= 6).astype(int)
    X["month_to_month"] = (X["Contract"] == "Month-to-month").astype(int)
    # оптоволокно без техподдержки — известный «болевой» сегмент
    X["fiber_no_support"] = (
        (X["InternetService"] == "Fiber optic") & (X["TechSupport"] != "Yes")
    ).astype(int)
    return X


def telco_improved_features(train: pd.DataFrame, test: pd.DataFrame):
    """Сырые датафреймы с новыми признаками; кодирование делает ColumnTransformer."""
    return (
        telco_engineer(train), train[TELCO_TARGET].values,
        telco_engineer(test), test[TELCO_TARGET].values,
    )



# Регрессия: New York City Airbnb Open Data
AIRBNB_TARGET = "price"
AIRBNB_MAX_PRICE = 1000
AIRBNB_BASE_NUM = [
    "latitude", "longitude", "minimum_nights", "number_of_reviews", "reviews_per_month",
    "calculated_host_listings_count", "availability_365",
]
AIRBNB_CAT = ["neighbourhood_group", "room_type"]
AIRBNB_TE = ["neighbourhood"]
AIRBNB_KEYWORDS = ["luxury", "studio", "loft", "penthouse", "cozy", "spacious", "shared", "townhouse"]
AIRBNB_NUM = [
    "latitude", "longitude", "log_min_nights", "log_reviews", "reviews_per_month",
    "log_host_listings", "availability_365", "has_reviews", "days_since_review",
    "dist_center_km", "not_available", "name_len",
] + [f"kw_{k}" for k in AIRBNB_KEYWORDS]

# дата выгрузки датасета: последний отзыв в данных датирован 2019-07-08
AIRBNB_SNAPSHOT_DATE = pd.Timestamp("2019-07-09")
TIMES_SQUARE = (40.7580, -73.9855)


def load_airbnb() -> pd.DataFrame:
    """Читает CSV и убирает некорректные цены (0$) и экстремальные выбросы (> 1000$ за ночь, ~0.5%)."""
    df = pd.read_csv(DATA_DIR / "AB_NYC_2019.csv")
    df = df[(df[AIRBNB_TARGET] > 0) & (df[AIRBNB_TARGET] <= AIRBNB_MAX_PRICE)]
    return df.reset_index(drop=True)


def split_airbnb(df: pd.DataFrame):
    """Случайное разбиение 80/20 с тем же random_state, что и для классификации."""
    train, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def airbnb_baseline_features(train: pd.DataFrame, test: pd.DataFrame):
    """Бейзлайн: числовые признаки как есть, пропуски reviews_per_month = 0, one-hot для района и типа жилья."""
    def prep(d):
        X = d[AIRBNB_BASE_NUM + AIRBNB_CAT].copy()
        X["reviews_per_month"] = X["reviews_per_month"].fillna(0)
        return X

    X_train = pd.get_dummies(prep(train), drop_first=True, dtype=float)
    X_test = pd.get_dummies(prep(test), drop_first=True, dtype=float)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train, train[AIRBNB_TARGET].values, X_test, test[AIRBNB_TARGET].values


def haversine_km(lat1, lon1, lat2, lon2):
    """Расстояние по поверхности Земли между двумя точками (в км)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def airbnb_engineer(d: pd.DataFrame) -> pd.DataFrame:
    """Новые признаки для задачи предсказания цены (гипотеза о feature engineering)."""
    X = d.copy()
    X["reviews_per_month"] = X["reviews_per_month"].fillna(0)
    X["has_reviews"] = (X["number_of_reviews"] > 0).astype(int)
    last = pd.to_datetime(X["last_review"])
    # объявления без отзывов считаем «очень давно без отзывов» (10 лет)
    X["days_since_review"] = (AIRBNB_SNAPSHOT_DATE - last).dt.days.fillna(3650)
    X["dist_center_km"] = haversine_km(X["latitude"], X["longitude"], *TIMES_SQUARE)
    # логарифм убирает длинные хвосты (minimum_nights доходит до 1250)
    X["log_min_nights"] = np.log1p(X["minimum_nights"].clip(upper=365))
    X["log_reviews"] = np.log1p(X["number_of_reviews"])
    X["log_host_listings"] = np.log1p(X["calculated_host_listings_count"])
    X["not_available"] = (X["availability_365"] == 0).astype(int)
    # простые текстовые признаки из названия объявления
    name = X["name"].fillna("").str.lower()
    X["name_len"] = name.str.len()
    for kw in AIRBNB_KEYWORDS:
        X[f"kw_{kw}"] = name.str.contains(kw).astype(int)
    return X[AIRBNB_NUM + AIRBNB_CAT + AIRBNB_TE]


def expm1_clipped(z):
    """Обратное к log1p с ограничением диапазона цены [0, AIRBNB_MAX_PRICE].

    Линейные модели умеют экстраполировать: на редких объектах прогноз логарифма может уйти
    далеко за пределы данных, а после exp такая ошибка становится огромной.
    """
    return np.expm1(np.clip(z, 0, np.log1p(AIRBNB_MAX_PRICE)))


def airbnb_improved_features(train: pd.DataFrame, test: pd.DataFrame):
    return (
        airbnb_engineer(train), train[AIRBNB_TARGET].values,
        airbnb_engineer(test), test[AIRBNB_TARGET].values,
    )



# Препроцессинг
def make_preprocessor(num_cols, cat_cols, te_cols=(), scale=True):
    """ColumnTransformer: масштабирование числовых, one-hot для категорий,
    target encoding для категорий с большим числом значений (район Нью-Йорка, 221 значение)."""
    transformers = [
        ("num", StandardScaler() if scale else "passthrough", list(num_cols)),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), list(cat_cols)),
    ]
    if te_cols:
        te = Pipeline([
            # target_type задан явно: иначе целочисленная цена распознаётся как многоклассовая цель
            ("te", TargetEncoder(target_type="continuous", random_state=RANDOM_STATE)),
            ("scale", StandardScaler() if scale else "passthrough"),
        ])
        transformers.append(("te", te, list(te_cols)))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def telco_preprocessor(scale=True):
    return make_preprocessor(TELCO_NUM + TELCO_NEW_NUM, TELCO_CAT, scale=scale)


def airbnb_preprocessor(scale=True):
    return make_preprocessor(AIRBNB_NUM, AIRBNB_CAT, AIRBNB_TE, scale=scale)



# Метрики
def clf_metrics(y_true, proba, threshold=0.5) -> dict:
    """ROC-AUC считается по вероятностям, остальные метрики — по меткам при заданном пороге."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "F1": f1_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "Accuracy": accuracy_score(y_true, pred),
    }


def reg_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Порог вероятности, максимизирующий F1 (подбирается только на train / OOF-предсказаниях)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def cv_clf(model, X, y, n_jobs=-1) -> dict:
    """5-fold стратифицированная кросс-валидация на train: ROC-AUC, F1 при пороге 0.5 и при лучшем пороге."""
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
    thr = best_f1_threshold(y, proba)
    return {
        "ROC-AUC": roc_auc_score(y, proba),
        "F1@0.5": f1_score(y, proba >= 0.5),
        "F1@best": f1_score(y, proba >= thr),
        "threshold": thr,
    }


def cv_reg(model, X, y, n_jobs=-1) -> dict:
    """5-fold кросс-валидация на train для регрессии."""
    cv = KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    pred = cross_val_predict(model, X, y, cv=cv, n_jobs=n_jobs)
    return reg_metrics(y, pred)


def oof_threshold(model, X, y, n_jobs=-1) -> float:
    """Порог для F1 по out-of-fold вероятностям на train."""
    return cv_clf(model, X, y, n_jobs=n_jobs)["threshold"]


def fmt_params(params: dict) -> str:
    """{'model__n_neighbors': 50} -> 'n_neighbors=50' (для подписей моделей в таблицах)."""
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items())


# Журнал результатов
STAGES = {
    "baseline": "2. Бейзлайн (sklearn)",
    "improved": "3. Улучшенный бейзлайн (sklearn)",
    "custom": "4. Своя реализация",
    "custom_improved": "4. Своя реализация + улучшения",
}


class ResultsLog:
    """Накапливает метрики всех моделей лабораторной и сохраняет их в results/<lab>.csv."""

    def __init__(self, lab: str, algorithm: str):
        self.lab, self.algorithm, self.records = lab, algorithm, []

    def add(self, task: str, stage: str, model: str, metrics: dict):
        self.records = [r for r in self.records if not (r["task"] == task and r["stage"] == stage)]
        self.records.append({
            "lab": self.lab, "algorithm": self.algorithm, "task": task,
            "stage": stage, "model": model,
            **{k: float(v) for k, v in metrics.items()},
        })

    def table(self, task: str) -> pd.DataFrame:
        df = pd.DataFrame([r for r in self.records if r["task"] == task])
        df["stage"] = df["stage"].map(STAGES)
        cols = ["ROC-AUC", "F1", "Precision", "Recall", "Accuracy"] if task == "classification" else ["MAE", "RMSE", "R2"]
        return df.set_index("stage")[["model"] + cols].round(4)

    def save(self):
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{self.lab}.csv"
        pd.DataFrame(self.records).to_csv(path, index=False)
        return path


def load_all_results() -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in sorted(RESULTS_DIR.glob("lab_*.csv"))], ignore_index=True)
