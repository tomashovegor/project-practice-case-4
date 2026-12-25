"""Общие функции выбранной модели прогноза опозданий.

Модуль вынесен отдельно, чтобы обученный пайплайн можно было сохранить в
бинарный файл и загрузить в другом процессе. Шаг обработки признаков хранится
в пайплайне как ссылка на :func:`add_features`, поэтому функция должна быть
импортируемой, иначе pickle не восстановит модель.

Логика повторяет Stage_2_preparation.ipynb и Stage_3_classification.ipynb:
те же признаки, параметры CatBoost и порог по стоимости ошибок.
"""
from __future__ import annotations

import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

RANDOM_STATE = 42

# Пороги из гипотез H1 и H2 в Stage_1.
LONG_DISTANCE_KM = 10
LONG_PREP_MIN = 15

FE_FEATURES = ['is_long_distance', 'is_long_prep', 'distance_x_prep', 'is_bad_weather']

# Параметры CatBoost, выбранные в Stage_3 (GridSearchCV + дополнительные признаки).
BEST_CATBOOST_PARAMS = {'depth': 4, 'iterations': 400, 'learning_rate': 0.2}

# Порог по стоимости ошибок FN : FP = 2 : 1, посчитанный в Stage_3 на валидации.
FALLBACK_THRESHOLD = 0.319

COST_FP = 1.0
COST_FN = 2.0

# Столбцы исходного CSV, которые не входят в признаки модели (как в Stage_2).
RAW_DROP_COLUMNS = [
    'order_id', 'customer_id', 'restaurant_id', 'driver_id',
    'actual_delivery_time_minutes', 'customer_rating', 'tip_amount',
    'cancellation_reason', 'order_status', 'city', 'order_timestamp',
    'subtotal', 'tax_amount', 'service_fee', 'order_total', 'items_count',
]

# Признаки того, что DataFrame пришел в формате исходного CSV, а не в виде
# уже подготовленных признаков.
RAW_MARKERS = {'order_id', 'order_timestamp', 'order_status'}


def add_features(df, long_distance_km=LONG_DISTANCE_KM, long_prep_min=LONG_PREP_MIN):
    """Добавляет четыре признака из Stage_3 и не меняет исходный DataFrame."""
    df = df.copy()
    df['is_long_distance'] = (df['distance_km'] > long_distance_km).astype(int)
    df['is_long_prep'] = (df['restaurant_preparation_time_minutes'] >= long_prep_min).astype(int)
    df['distance_x_prep'] = df['distance_km'] * df['restaurant_preparation_time_minutes']
    df['is_bad_weather'] = df['weather'].isin(['Rain', 'Storm']).astype(int)
    return df


def build_catboost_pipeline(cat_features, params=None, random_state=RANDOM_STATE):
    """Собирает выбранный пайплайн: дополнительные признаки → CatBoost.

    ``cat_features`` передаются именами столбцов, чтобы CatBoost обрабатывал их
    как категориальные. По умолчанию используются лучшие параметры из Stage_3.
    """
    from catboost import CatBoostClassifier

    params = {**BEST_CATBOOST_PARAMS, **(params or {})}
    return Pipeline([
        ('fe', FunctionTransformer(add_features)),
        ('model', CatBoostClassifier(
            random_state=random_state,
            verbose=0,
            cat_features=tuple(cat_features),
            allow_writing_files=False,
            **params,
        )),
    ])


def error_cost(y_true, proba, threshold, cost_fn=COST_FN, cost_fp=COST_FP):
    """Стоимость ошибок на один заказ при заданном пороге предупреждения."""
    warn = np.asarray(proba) >= threshold
    y_true = np.asarray(y_true)
    false_alarms = (warn & (y_true == 0)).sum()
    missed = (~warn & (y_true == 1)).sum()
    return (cost_fp * false_alarms + cost_fn * missed) / len(y_true)


def cost_threshold(y_true, proba, cost_fn=COST_FN, cost_fp=COST_FP,
                   thresholds=np.linspace(0.01, 0.99, 981)):
    """Порог, минимизирующий стоимость ошибок на переданной выборке."""
    costs = [error_cost(y_true, proba, t, cost_fn, cost_fp) for t in thresholds]
    return float(thresholds[int(np.argmin(costs))])


def warning_summary(y_true, proba, threshold, cost_fn=COST_FN, cost_fp=COST_FP):
    """Сводка предупреждений при заданном пороге."""
    y_true = np.asarray(y_true)
    warn = np.asarray(proba) >= threshold
    return {
        'порог': threshold,
        'предупреждаем, %': warn.mean() * 100,
        'precision, %': precision_score(y_true, warn, zero_division=0) * 100,
        'recall, %': recall_score(y_true, warn, zero_division=0) * 100,
        'ложные': int((warn & (y_true == 0)).sum()),
        'пропуски': int((~warn & (y_true == 1)).sum()),
        'стоимость': error_cost(y_true, proba, threshold, cost_fn, cost_fp),
    }


def load_split(data_dir, split):
    """Читает выборку, которую записывает Stage_2, и возвращает X и y."""
    data_dir = Path(data_dir)
    X = pd.read_csv(data_dir / f'X_{split}.csv')
    y = pd.read_csv(data_dir / f'y_{split}.csv')['late_delivery']
    return X, y


def read_csv_url(url, timeout=120, **read_csv_kwargs):
    """Скачивает CSV по http(s)-ссылке и возвращает DataFrame.

    Подходит для данных из интернета: raw-ссылок на GitHub, S3, собственных
    API и т.п. Локальные пути не принимаются намеренно.
    """
    if not str(url).lower().startswith(('http://', 'https://')):
        raise ValueError('Ожидается http(s)-ссылка на CSV-файл')
    with urlopen(url, timeout=timeout) as response:
        data = response.read()
    return pd.read_csv(io.BytesIO(data), **read_csv_kwargs)


def to_model_features(df, feature_names):
    """Приводит данные к входу модели.

    Понимает два формата:

    * исходный CSV заказов (37 столбцов, как ``food_delivery_orders_dataset.csv``) –
      отбрасывает отмены, служебные и «утечные» столбцы, как в Stage_2;
    * уже подготовленные признаки – оставляет только ``feature_names``.

    Возвращает DataFrame с колонками строго в порядке ``feature_names``.
    """
    df = df.copy()
    if RAW_MARKERS & set(df.columns):
        if 'order_status' in df.columns:
            # Отмененные заказы не доставляются – их не прогнозируем.
            df = df[~df['order_status'].eq('Cancelled')]
        df = df.drop(columns=RAW_DROP_COLUMNS + ['late_delivery', 'order_date'], errors='ignore')

    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(
            'В данных нет признаков модели: ' + ', '.join(missing)
        )
    return df[list(feature_names)].copy()


class LateDeliveryModel:
    """Сохраненная в бинарник модель с удобным применением к новым данным.

    Хранит обученный пайплайн, список входных признаков и рабочий порог.
    Умеет предсказывать по DataFrame, локальному CSV и по ссылке из интернета.
    """

    def __init__(self, pipeline, feature_names, cat_features=None,
                 threshold=FALLBACK_THRESHOLD, metadata=None):
        self.pipeline = pipeline
        self.feature_names = list(feature_names)
        self.cat_features = list(cat_features) if cat_features is not None else []
        self.threshold = float(threshold)
        self.metadata = dict(metadata or {})

    def _prepare(self, df):
        return to_model_features(df, self.feature_names)

    def predict_proba(self, df):
        """Вероятность опоздания для каждой строки DataFrame (0…1)."""
        prepared = self._prepare(df)
        return self.pipeline.predict_proba(prepared)[:, 1]

    def predict(self, df):
        """Таблица с вероятностью и флагом предупреждения."""
        prepared = self._prepare(df)
        proba = self.pipeline.predict_proba(prepared)[:, 1]
        return pd.DataFrame({
            'late_delivery_proba': proba,
            'warn': proba >= self.threshold,
        }, index=prepared.index)

    def predict_csv(self, path, **read_csv_kwargs):
        """Предсказание по локальному CSV-файлу."""
        return self.predict(pd.read_csv(path, **read_csv_kwargs))

    def predict_url(self, url, timeout=120, **read_csv_kwargs):
        """Предсказание по CSV-файлу из интернета (http/https)."""
        return self.predict(read_csv_url(url, timeout=timeout, **read_csv_kwargs))

    def save(self, path):
        import joblib
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        import joblib
        return joblib.load(path)
