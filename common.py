"""Общие данные проекта: погодные модели, точки, ограничения БПЛА и правила вердикта."""

import numpy as np
import pandas as pd

# Погодные модели Open-Meteo (регистрация и ключи не нужны)
MODELS = {
    "svc1": "ecmwf_ifs025",
    "svc2": "gfs_seamless",
    "svc3": "icon_seamless",
    "svc4": "meteofrance_seamless",
    "svc5": "gem_seamless",
    "svc6": "jma_seamless",
}
SERVICES = list(MODELS)

# Порывы отдают только эти модели, остальные три столбца остаются пустыми
GUST_SERVICES = ["svc2", "svc3", "svc5"]

# Точки России: разные климатические зоны. Название: (широта, долгота, регион)
CITIES = {
    "Москва": (55.75, 37.62, "Центр"), "Рыбинск": (58.04, 38.84, "Центр"),
    "Санкт-Петербург": (59.94, 30.31, "Северо-Запад"), "Архангельск": (64.54, 40.54, "Север"),
    "Мурманск": (68.97, 33.07, "Север"), "Краснодар": (45.04, 38.98, "Юг"),
    "Сочи": (43.60, 39.73, "Юг"), "Ростов-на-Дону": (47.24, 39.71, "Юг"),
    "Астрахань": (46.35, 48.04, "Юг"), "Казань": (55.79, 49.12, "Поволжье"),
    "Самара": (53.20, 50.15, "Поволжье"), "Екатеринбург": (56.84, 60.60, "Урал"),
    "Челябинск": (55.16, 61.40, "Урал"), "Новосибирск": (55.03, 82.92, "Сибирь"),
    "Красноярск": (56.01, 92.85, "Сибирь"), "Иркутск": (52.29, 104.30, "Сибирь"),
    "Норильск": (69.35, 88.20, "Север"), "Якутск": (62.03, 129.73, "Дальний Восток"),
    "Хабаровск": (48.48, 135.08, "Дальний Восток"), "Владивосток": (43.12, 131.89, "Дальний Восток"),
    "Петропавловск-Камчатский": (53.04, 158.65, "Дальний Восток"),
    "Калининград": (54.71, 20.51, "Северо-Запад"), "Воронеж": (51.67, 39.18, "Центр"),
    "Нижний Новгород": (56.33, 44.00, "Поволжье"), "Уфа": (54.74, 55.97, "Урал"),
    "Пермь": (58.01, 56.25, "Урал"), "Тюмень": (57.15, 65.53, "Урал"),
    "Омск": (54.99, 73.37, "Сибирь"), "Горно-Алтайск": (51.96, 85.96, "Сибирь"),
    "Улан-Удэ": (51.83, 107.58, "Сибирь"), "Чита": (52.03, 113.50, "Сибирь"),
    "Ставрополь": (45.04, 41.97, "Юг"), "Махачкала": (42.98, 47.50, "Юг"),
    "Элиста": (46.31, 44.27, "Юг"), "Красная Поляна": (43.68, 40.20, "Юг"),
    "Салехард": (66.53, 66.60, "Север"), "Воркута": (67.50, 64.04, "Север"),
    "Магадан": (59.56, 150.80, "Дальний Восток"), "Южно-Сахалинск": (46.96, 142.74, "Дальний Восток"),
    "Анадырь": (64.73, 177.51, "Дальний Восток"), "Тикси": (71.64, 128.87, "Север"),
}

# Точки, на которых модели не учатся: проверка там, где данных не видели
HOLDOUT = {"Воронеж", "Пермь", "Чита", "Красная Поляна", "Салехард", "Южно-Сахалинск"}

# Что считаем вердиктом: параметры и ограничения БПЛА
VARS = ["wind", "gust", "temp", "precip"]
LIMITS = dict(max_wind=10.0, max_gust=14.0, min_temp=-10.0, max_temp=40.0, max_precip=0.2)


def verdict_by_rules(wind, gust, temp, precip, limits=LIMITS):
    """Правильный ответ по факту: 1 - лететь нельзя, 0 - можно."""
    wind, gust, temp, precip = map(np.asarray, (wind, gust, temp, precip))
    bad = ((wind > limits["max_wind"]) | (gust > limits["max_gust"]) |
           (temp < limits["min_temp"]) | (temp > limits["max_temp"]) |
           (precip > limits["max_precip"]))
    return bad.astype(int)


def split_by_time(data, test_share=0.25):
    """Старые данные - для обучения, свежие - для проверки."""
    cut = data["issued_at"].quantile(1 - test_share)
    return data[data["issued_at"] < cut], data[data["issued_at"] >= cut]


def make_synthetic(hours=6000, seed=0):
    """Тестовые данные того же формата, что у загрузчика: можно запускать без интернета."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=hours, freq="h")
    step = np.arange(hours)

    def smooth(rho, sd):
        x = np.zeros(hours)
        for i in range(1, hours):
            x[i] = rho * x[i - 1] + rng.normal(0, sd)
        return x

    wind = np.clip(5.5 + 1.5 * np.sin(2 * np.pi * t.hour / 24) + smooth(0.95, 0.9), 0, None)
    gust = wind * 1.35 + np.abs(rng.normal(0, 1.0, hours))
    temp = 4 + 12 * np.sin(2 * np.pi * step / (24 * 365)) + smooth(0.97, 0.6)
    precip = np.clip(smooth(0.96, 0.5) - 0.8, 0, None) * 2

    parts = []
    for city, region, noise in (("Москва", "Центр", 1.0), ("Казань", "Поволжье", 1.2),
                                ("Воронеж", "Центр", 1.1)):
        for day in (1, 3):
            fact = {"wind": np.roll(wind, -24 * day), "gust": np.roll(gust, -24 * day),
                    "temp": np.roll(temp, -24 * day), "precip": np.roll(precip, -24 * day)}
            df = pd.DataFrame({"issued_at": t, "horizon": 24 * day, "city": city, "region": region})
            for v in VARS:
                df[f"fact_{v}"] = fact[v]
                for s in SERVICES:
                    df[f"{v}_{s}"] = np.clip(fact[v] + rng.normal(0, noise, hours), 0, None)
            df["wind_now"], df["temp_now"], df["precip_now"] = wind, temp, precip
            parts.append(df)

    data = pd.concat(parts).dropna().sort_values("issued_at").reset_index(drop=True)
    data["gust_mean"] = data[[f"gust_{s}" for s in GUST_SERVICES]].mean(axis=1)
    data["hour_sin"] = np.sin(2 * np.pi * data["issued_at"].dt.hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["issued_at"].dt.hour / 24)
    data["no_fly"] = verdict_by_rules(data["fact_wind"], data["fact_gust"],
                                      data["fact_temp"], data["fact_precip"])
    data["holdout"] = data["city"].isin(HOLDOUT)
    return data
