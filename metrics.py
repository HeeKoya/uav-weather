"""Метрики качества и измерение затрат (время, память)."""

import time
import tracemalloc

import numpy as np


def verdict_metrics(y_true, y_pred):
    """Качество вердикта. Главное - не пропустить опасную погоду."""
    y, p = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y == 1) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    return {
        "Точность": round((tp + tn) / len(y), 3),
        "Опасное поймано": round(tp / (tp + fn), 3) if tp + fn else None,
        "Лишних запретов": round(fp / (fp + tn), 3) if fp + tn else None,
        "Пропущено опасных": fn,
    }


def threshold_for_recall(y_true, score, recall):
    """Порог, при котором ловится заданная доля опасных часов."""
    y, s = np.asarray(y_true), np.asarray(score)
    return float(np.quantile(s[y == 1], 1 - recall))


def false_alarms_at_recall(y_true, score, recall=0.9):
    """Сколько нормальных часов запрещаем зря, если ловим заданную долю опасных."""
    y, s = np.asarray(y_true), np.asarray(score)
    threshold = threshold_for_recall(y, s, recall)
    return round(float((s[y == 0] >= threshold).mean()), 3)


def measure(function):
    """Возвращает результат функции, время работы и пик памяти Python."""
    tracemalloc.start()
    started = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, seconds, peak / 1e6
