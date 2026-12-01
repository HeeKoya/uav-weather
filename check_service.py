"""Быстрая проверка, что Open-Meteo отвечает и сколько квоты осталось.

Запуск:  python check_service.py"""
import datetime as dt
import glob
import os
import time

import requests

import data_loader as dl


def main():
    cities = ["Москва", "Краснодар", "Рыбинск"]
    params = dict(
        latitude=",".join(f"{dl.CITIES[c][0]}" for c in cities),
        longitude=",".join(f"{dl.CITIES[c][1]}" for c in cities),
        start_date="2025-06-01", end_date="2025-06-03",
        hourly="temperature_2m_previous_day1", models="ecmwf_ifs025", timezone="UTC")

    print(f"Проверяю {dl.PREV_URL} (прогнозы на {len(cities)} точки)...")
    started = time.time()
    try:
        response = requests.get(dl.PREV_URL, params=params, timeout=60)
    except Exception as error:
        print(f"СЕТЬ: запрос не прошёл ({type(error).__name__}: {error})")
        return

    print(f"статус {response.status_code}, ответ за {time.time() - started:.1f} с")
    headers = response.headers
    print(f"стоимость запроса: {headers.get('X-RateLimit-Cost', '?')} ед. "
          f"({len(cities)} точки -> {len(cities)} ед.)")
    print(f"осталось в минуте: {headers.get('X-RateLimit-Remaining', '?')} "
          f"из {headers.get('X-RateLimit-Limit', '?')} "
          f"(окно {headers.get('X-RateLimit-Window', '?')} с)")
    if response.status_code == 429:
        print("ОТКАЗ 429:", dl.reason(response))
        print(f"сервис просит подождать {dl.seconds_to_wait(response):.0f} с")
    elif response.status_code == 200:
        print("сервис работает, данные приходят")
    else:
        print("ответ:", dl.reason(response))

    chunks = glob.glob(os.path.join(dl.RAW_DIR, "*", "*.csv"))
    if chunks:
        size = sum(os.path.getsize(path) for path in chunks) / 1e6
        print(f"\nскачано кусков: {len(chunks)} файлов, {size:.1f} МБ в {dl.RAW_DIR}")
    else:
        print("\nскачанных кусков пока нет")

    end = dt.date.today() - dt.timedelta(days=7)
    total_days = (end - dl.START_DATE).days + 1
    per_batch = dl.cost_estimate(dl.BATCH, total_days, len(dl.MODELS), len(dl.API_VARS))
    batches = -(-len(dl.CITIES) // dl.BATCH)
    print(f"\nполная перекачка {len(dl.CITIES)} точек за {total_days} дн. "
          f"и горизонты {dl.HORIZON_DAYS}: ~{batches * (per_batch + per_batch / len(dl.MODELS)):.0f} ед.")
    print("бесплатный лимит сервиса - 10 000 единиц в сутки")


if __name__ == "__main__":
    main()
