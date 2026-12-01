"""Нейросетевой метод: ансамбль из пяти небольших сетей на сводных признаках.

Каждая сеть - два скрытых слоя (32 и 16 нейронов). Вход - прогнозы всех моделей плюс
их среднее, минимум, максимум и разброс: разброс показывает, насколько модели не согласны
между собой, и это сильный признак неуверенного прогноза.
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SERVICES, VARS


def add_features(data):
    """Добавляет к прогнозам сводные признаки по моделям и сезон года."""
    out = data.copy()
    day = out["issued_at"].dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * day / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day / 365.25)
    for name in VARS:
        columns = [f"{name}_{s}" for s in SERVICES]
        out[f"{name}_mean"] = out[columns].mean(axis=1)
        out[f"{name}_min"] = out[columns].min(axis=1)
        out[f"{name}_max"] = out[columns].max(axis=1)
        out[f"{name}_spread"] = out[f"{name}_max"] - out[f"{name}_min"]
    return out


class NeuralVerdict:
    """Вердикт нейросетью: 0 - лететь можно, 1 - нельзя."""

    name = "Нейросеть"
    key = "nn"

    BASE = ([f"{name}_{s}" for name in VARS for s in SERVICES] +
            ["wind_now", "temp_now", "precip_now", "hour_sin", "hour_cos", "horizon",
             "doy_sin", "doy_cos"])
    EXTRA = [f"{name}_{k}" for name in VARS for k in ("mean", "min", "max", "spread")]
    FEATURES = BASE + EXTRA

    def __init__(self, target_recall=0.95, n_models=5):
        self.target_recall = target_recall
        self.n_models = n_models

    def _prepare(self, train):
        """Признаки и правильные ответы для обучения."""
        train = add_features(train.sort_values("issued_at")).reset_index(drop=True)
        return self._matrix(train), train["no_fly"].values

    def _matrix(self, data):
        """Признаки для сети: пустые значения закрываем средним по столбцу."""
        matrix = data[self.FEATURES].apply(pd.to_numeric, errors="coerce")
        return matrix.fillna(matrix.mean()).fillna(0.0)

    def _train(self, X, y, n_models=None):
        models = []
        for seed in range(n_models or self.n_models):
            model = make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, alpha=1e-3,
                              early_stopping=True, random_state=seed))
            models.append(model.fit(X, y))
        return models

    def _proba(self, models, X):
        return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

    def fit(self, train):
        X, y = self._prepare(train)
        self.threshold = self._threshold(X, y)
        self.models = self._train(X, y)
        return self

    def _threshold(self, X, y):
        """Порог, при котором ловится нужная доля опасных часов (по пяти блокам подряд)."""
        blocks = np.array_split(np.arange(len(X)), 5)
        probs, truth = [], []
        for k in range(1, 5):
            past = np.concatenate(blocks[:k])
            models = self._train(X.iloc[past], y[past], n_models=2)
            probs.append(self._proba(models, X.iloc[blocks[k]]))
            truth.append(y[blocks[k]])
        probs, truth = np.concatenate(probs), np.concatenate(truth)
        if truth.sum() == 0:
            return 0.5
        return float(np.clip(np.quantile(probs[truth == 1], 1 - self.target_recall), 0.005, 0.5))

    def predict_proba(self, data):
        return self._proba(self.models, self._matrix(add_features(data)))

    def predict(self, data):
        return (self.predict_proba(data) >= self.threshold).astype(int)

    def params(self):
        return self.models
