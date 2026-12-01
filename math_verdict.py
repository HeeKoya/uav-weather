"""Математический метод: веса моделей по их точности и вероятность нарушить лимит.

Идея: у каждой модели свой вес (чем меньше её ошибка, тем больше вес). Взвешенный прогноз
сравнивается с ограничением БПЛА, а вероятность нарушения считается по нормальному закону,
где разброс - это ошибка сводного прогноза на обучающих данных.
"""

import numpy as np
from scipy.special import ndtr

from common import LIMITS, SERVICES, VARS


def model_matrix(data, name):
    """Прогнозы всех моделей по одному параметру без пустых значений.

    Если у модели параметра нет (у meteofrance временами нет ветра), пропуск закрывается
    средним по остальным моделям в этой же строке.
    """
    matrix = data[[f"{name}_{s}" for s in SERVICES]].astype(float)
    row_mean = matrix.mean(axis=1)
    for column in matrix.columns:
        matrix[column] = matrix[column].fillna(row_mean)
    return matrix.fillna(matrix.mean()).fillna(0.0)


def fuse(data, weights):
    """Сводный прогноз: взвешенное среднее прогнозов моделей."""
    return {name: model_matrix(data, name).values @ weights[name] for name in VARS}


class MathVerdict:
    """Вердикт по правилам, но с учётом того, что прогноз ошибается."""

    name = "Математика"
    key = "math"

    def __init__(self, target_recall=0.95):
        self.target_recall = target_recall

    def _estimate(self, train):
        """Веса моделей и разброс сводного прогноза."""
        weights, sigma = {}, {}
        for name in VARS:
            matrix = model_matrix(train, name)
            error = np.array([np.abs(matrix[s] - train[f"fact_{name}"]).mean()
                              for s in matrix.columns])
            weight = 1 / error
            weights[name] = weight / weight.sum()
        fused = fuse(train, weights)
        for name in VARS:
            sigma[name] = float(np.sqrt(np.mean((train[f"fact_{name}"].values - fused[name]) ** 2)))
        return weights, sigma

    def _probability(self, data, weights, sigma):
        """Вероятность, что хотя бы один лимит будет нарушен."""
        fused = fuse(data, weights)
        above = lambda x, limit, s: 1 - ndtr((limit - x) / s)
        below = lambda x, limit, s: ndtr((limit - x) / s)
        risks = [above(fused["wind"], LIMITS["max_wind"], sigma["wind"]),
                 above(fused["gust"], LIMITS["max_gust"], sigma["gust"]),
                 above(fused["precip"], LIMITS["max_precip"], sigma["precip"]),
                 below(fused["temp"], LIMITS["min_temp"], sigma["temp"]),
                 above(fused["temp"], LIMITS["max_temp"], sigma["temp"])]
        return 1 - np.prod([1 - risk for risk in risks], axis=0)

    def _threshold(self, train):
        """Порог вероятности, при котором ловится нужная доля опасных часов.

        Считается по пяти блокам подряд: учимся на прошлом, проверяем на следующем,
        потом все проверки объединяются.
        """
        blocks = np.array_split(np.arange(len(train)), 5)
        probs, truth = [], []
        for k in range(1, 5):
            past = train.iloc[np.concatenate(blocks[:k])]
            weights, sigma = self._estimate(past)
            part = train.iloc[blocks[k]]
            probs.append(self._probability(part, weights, sigma))
            truth.append(part["no_fly"].values)
        probs, truth = np.concatenate(probs), np.concatenate(truth)
        if truth.sum() == 0:
            return 0.5
        return float(np.clip(np.quantile(probs[truth == 1], 1 - self.target_recall), 0.001, 0.5))

    def fit(self, train):
        train = train.sort_values("issued_at").reset_index(drop=True)
        self.threshold = self._threshold(train)
        self.weights, self.sigma = self._estimate(train)
        return self

    def predict_proba(self, data):
        """Вероятность, что лететь нельзя (для вывода «риск 73%»)."""
        return self._probability(data, self.weights, self.sigma)

    def predict(self, data):
        return (self.predict_proba(data) >= self.threshold).astype(int)

    def params(self):
        return dict(weights=self.weights, sigma=self.sigma, threshold=self.threshold)
