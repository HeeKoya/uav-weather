"""Проверка, какие параметры и на какие горизонты реально отдают модели Open-Meteo.

Запуск:  python check_vars.py"""
import requests

from common import MODELS
from data_loader import ARCH_URL, PREV_URL, _request

POINT = dict(latitude=55.75, longitude=37.62, timezone="UTC", wind_speed_unit="ms",
             start_date="2025-06-01", end_date="2025-06-02")
VARS = ["wind_speed_10m", "wind_gusts_10m", "temperature_2m", "precipitation",
        "relative_humidity_2m", "cloud_cover", "pressure_msl", "dew_point_2m", "snowfall"]


def counts(payload):
    """Сколько непустых значений пришло по каждому параметру."""
    hourly = payload.get("hourly", {})
    return {name: sum(v is not None for v in values) for name, values in hourly.items()}


def main():
    print("Фактическая погода (archive-api):")
    answer = _request(ARCH_URL, {**POINT, "hourly": ",".join(VARS)}, units=1)
    filled = counts(answer)
    for name in VARS:
        print(f"  {name:<24} {filled.get(name, 0):>3} из 48 часов")

    print("\nПрогнозы моделей на разное время вперёд:")
    for service, model in MODELS.items():
        line = [f"  {service} ({model:<20})"]
        for day in (1, 3, 7):
            params = {**POINT, "models": model,
                      "hourly": ",".join(f"{v}_previous_day{day}" for v in VARS)}
            try:
                answer = _request(PREV_URL, params, units=1)
            except requests.exceptions.HTTPError:
                line.append(f"+{day}: отказ")
                continue
            filled = counts(answer)
            gust = filled.get(f"wind_gusts_10m_previous_day{day}", 0)
            total = sum(filled.get(f"{v}_previous_day{day}", 0) for v in VARS)
            line.append(f"+{day}: {total:>3} знач., порывы {gust:>2}")
        print(" | ".join(line))

    print("\nЕсли порывов ноль - модель их не отдаёт, такой столбец останется пустым.")


if __name__ == "__main__":
    main()
