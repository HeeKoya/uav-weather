"""Сравнение двух методов: обучаем оба, проверяем на свежих данных и печатаем таблицы.

Что считается:
  1. качество при одной и той же доле пойманных опасных часов, а также время, память, размер;
  2. качество по причинам запрета и по регионам;
  3. проверка на точках, которых не было в обучении.

Запуск:
    python compare.py                 # сравнение на реальных данных (data/cities)
    python compare.py --days 1        # только горизонт +1 сутки
    python compare.py --synthetic     # проверка кода без скачивания данных
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import LIMITS, make_synthetic, split_by_time
from math_verdict import MathVerdict
from metrics import (false_alarms_at_recall, measure, threshold_for_recall,
                     verdict_metrics)
from nn_verdict import NeuralVerdict

MODEL_DIR = "models"
RECALL = 0.95          # какую долю опасных часов хотим ловить
COMPARE_RECALL = 0.90  # при какой доле сравниваем по причинам и регионам


def get_model(method, train):
    """Готовая модель из кэша или обучение. Ключ учитывает число строк и целевой охват."""
    path = os.path.join(MODEL_DIR, f"{method.key}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as file:
            saved = pickle.load(file)
        if saved["rows"] == len(train) and saved["recall"] == RECALL:
            print(f"{method.name}: загружена готовая модель ({path})")
            return saved["model"], saved["time"], saved["memory"]
    print(f"{method.name}: обучаю...")
    _, seconds, memory = measure(lambda: method.fit(train))
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump({"model": method, "rows": len(train), "recall": RECALL,
                     "time": seconds, "memory": memory}, file)
    return method, seconds, memory


def quality(y_true, score, threshold):
    """Одна строка таблицы качества."""
    prediction = (score >= threshold).astype(int)
    metrics = verdict_metrics(y_true, prediction)
    row = {"Опасное поймано": f"{metrics['Опасное поймано']:.0%}",
           "Лишних запретов": f"{metrics['Лишних запретов']:.0%}",
           "Пропущено": metrics["Пропущено опасных"],
           "AUC": round(roc_auc_score(y_true, score), 3)}
    for recall in (0.8, 0.9, 0.95):
        row[f"Лишних при {recall:.0%}"] = f"{false_alarms_at_recall(y_true, score, recall):.1%}"
    return row


def main(data=None):
    """Сценарий эксперимента: обучение на прошлом, проверка на свежем и на новых точках."""
    if data is None:
        from data_loader import load_all
        data = load_all()
    work = data[~data["holdout"]]
    train, test = split_by_time(work)
    hold = data[data["holdout"] & (data["issued_at"] >= test["issued_at"].min())]
    train, test, hold = [part.reset_index(drop=True) for part in (train, test, hold)]
    print(f"\nСтрок: {len(data)} | обучение: {len(train)}, проверка: {len(test)} "
          f"(в проверке 'нельзя': {test['no_fly'].mean():.0%}) | новые точки: {len(hold)}")
    print(f"Горизонты: {sorted(data['horizon'].unique())} ч")

    models, scores, rows = {}, {}, []
    for method in (MathVerdict(RECALL), NeuralVerdict(RECALL)):
        model, seconds, memory = get_model(method, train)
        score, predict_seconds, _ = measure(lambda: model.predict_proba(test))
        models[model.name] = model
        scores[model.name] = score
        row = {"Метод": model.name}
        row.update(quality(test["no_fly"], score, model.threshold))
        row["Обучение, с"] = round(seconds, 1)
        row["Вердикт на 1 строку, мс"] = round(predict_seconds * 1000 / len(test), 4)
        row["Память, МБ"] = round(max(memory, 0), 1)
        row["Размер, КБ"] = round(len(pickle.dumps(model.params())) / 1024, 1)
        rows.append(row)

    print(f"\nПроверка на свежих данных (цель - ловить {RECALL:.0%} опасных часов):")
    print(pd.DataFrame(rows).set_index("Метод").T.to_string())

    print_causes(test, scores)
    if test["horizon"].nunique() > 1:
        print_horizons(test, scores)
    print_regions(test, scores)
    print_points(hold, models)


def print_causes(test, scores):
    """Какие причины запрета ловятся - это объясняет разницу между методами."""
    y = test["no_fly"].values
    thresholds = {name: threshold_for_recall(y, s, COMPARE_RECALL) for name, s in scores.items()}
    causes = {"ветер": test["fact_wind"] > LIMITS["max_wind"],
              "порывы": test["fact_gust"] > LIMITS["max_gust"],
              "осадки": test["fact_precip"] > LIMITS["max_precip"],
              "холод": test["fact_temp"] < LIMITS["min_temp"],
              "жара": test["fact_temp"] > LIMITS["max_temp"]}
    rows = []
    for cause, mask in causes.items():
        if mask.sum() == 0:
            continue
        row = {"Причина": cause, "Опасных часов": int(mask.sum())}
        for name, score in scores.items():
            row[name] = f"{(score[mask.values] >= thresholds[name]).mean():.0%}"
        rows.append(row)
    print(f"\nКакие причины ловятся (оба метода ловят {COMPARE_RECALL:.0%} опасных часов):")
    print(pd.DataFrame(rows).set_index("Причина").to_string())


def print_horizons(test, scores):
    """Как качество зависит от того, насколько заранее сделан прогноз."""
    rows = []
    for horizon, part in test.groupby("horizon"):
        row = {"Горизонт, ч": horizon, "Часов": len(part),
               "Опасных": f"{part['no_fly'].mean():.0%}"}
        for name, score in scores.items():
            values = pd.Series(score, index=test.index)[part.index].values
            row[name] = f"{false_alarms_at_recall(part['no_fly'].values, values, COMPARE_RECALL):.1%}"
        rows.append(row)
    print(f"\nЛишних запретов при {COMPARE_RECALL:.0%} пойманных, по горизонтам:")
    print(pd.DataFrame(rows).set_index("Горизонт, ч").to_string())


def print_regions(test, scores):
    """Качество по регионам: видно, где прогнозы хуже."""
    y = test["no_fly"].values
    thresholds = {name: threshold_for_recall(y, s, COMPARE_RECALL) for name, s in scores.items()}
    rows = []
    for region, part in test.groupby("region"):
        bad = part["no_fly"].values == 1
        row = {"Регион": region, "Часов": len(part), "Опасных": f"{bad.mean():.0%}"}
        for name, score in scores.items():
            predicted = pd.Series(score, index=test.index)[part.index].values >= thresholds[name]
            row[name] = f"{predicted[bad].mean():.0%} / {predicted[~bad].mean():.0%}"
        rows.append(row)
    print(f"\nПо регионам, поймано опасных / лишних запретов (при {COMPARE_RECALL:.0%}):")
    print(pd.DataFrame(rows).set_index("Регион").to_string())


def print_points(hold, models):
    """Проверка на точках, которых не было в обучении."""
    if len(hold) == 0:
        print("\nНовых точек в данных нет - проверку на незнакомых местах пропускаю.")
        return
    hold_scores = {name: model.predict_proba(hold) for name, model in models.items()}
    rows = []
    for name, model in models.items():
        row = {"Метод": name}
        row.update(quality(hold["no_fly"], hold_scores[name], model.threshold))
        rows.append(row)
    print("\nНа новых точках, где модели не учились:",
          ", ".join(sorted(hold["city"].unique())))
    print(pd.DataFrame(rows).set_index("Метод").T.to_string())

    y = hold["no_fly"].values
    thresholds = {name: threshold_for_recall(y, s, COMPARE_RECALL) for name, s in hold_scores.items()}
    rows = []
    for city, part in hold.groupby("city"):
        bad = part["no_fly"].values == 1
        row = {"Точка": city, "Часов": len(part), "Опасных": f"{bad.mean():.0%}"}
        for name, score in hold_scores.items():
            predicted = pd.Series(score, index=hold.index)[part.index].values >= thresholds[name]
            row[name] = f"{predicted[bad].mean():.0%} / {predicted[~bad].mean():.0%}"
        rows.append(row)
    print(f"\nПо новым точкам, поймано опасных / лишних запретов (при {COMPARE_RECALL:.0%}):")
    print(pd.DataFrame(rows).set_index("Точка").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнение математического и нейросетевого методов")
    parser.add_argument("--days", default=None, help="горизонты через запятую: 1 или 1,3")
    parser.add_argument("--synthetic", action="store_true", help="проверка кода без скачивания данных")
    args = parser.parse_args()

    if args.synthetic:
        MODEL_DIR = "models_test"      # чтобы не путать тестовые модели с настоящими
        main(make_synthetic())
    else:
        from data_loader import load_all, OPTIONS
        days = [int(x) for x in args.days.split(",")] if args.days else None
        main(load_all(days=days))
