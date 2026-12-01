"""Загрузка данных из Open-Meteo: фактическая погода и прогнозы шести моделей.

Запросы идут пачками по нескольку точек (в одном ответе сразу все города), а каждый
скачанный кусок сохраняется в data/cities/_raw. Поэтому загрузку можно прерывать
и продолжать: уже скачанное повторно не запрашивается.

Запуск:
    python data_loader.py                 # докачать всё недостающее
    python data_loader.py --days 1        # только горизонт +1 сутки
    python data_loader.py --base-only     # без пяти дополнительных параметров (вдвое дешевле)
"""

import argparse
import datetime as dt
import glob
import os
import time

import numpy as np
import pandas as pd
import requests

from common import CITIES, GUST_SERVICES, HOLDOUT, MODELS, verdict_by_rules

START_DATE = dt.date(2025, 5, 1)     # один и тот же период для всех горизонтов
END_DATE = None                      # None - сегодня минус 7 дней (позже прогнозов ещё нет)
HORIZON_DAYS = [1, 3]                # за сколько суток сделан прогноз

BATCH = 6                            # сколько точек в одном запросе
CHUNK_DAYS, CHUNK_MIN, CHUNK_MAX = 30, 10, 45   # размер куска по времени и его пределы
BUDGET_MINUTE, BUDGET_HOUR, BUDGET_DAY = 240, 4800, 10000   # свои лимиты квоты
REQUEST_TIMEOUT = 120
MAX_WAIT = 1200                      # дольше 20 минут ответа сервиса не ждём

BASE_API = {"wind": "wind_speed_10m", "gust": "wind_gusts_10m",
            "temp": "temperature_2m", "precip": "precipitation"}
EXTRA_API = {"rh": "relative_humidity_2m", "cloud": "cloud_cover", "press": "pressure_msl",
             "dew": "dew_point_2m", "snow": "snowfall"}
API_VARS = {**BASE_API, **EXTRA_API}

CITY_DIR = "data/cities"
RAW_DIR = os.path.join(CITY_DIR, "_raw")

ARCH_URL = "https://archive-api.open-meteo.com/v1/archive"                    # факт
PREV_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"             # прошлые прогнозы

BASE_ONLY = False                    # True - качать только четыре базовых параметра
OPTIONS = dict(batch=BATCH, chunk=CHUNK_DAYS, base_only=BASE_ONLY)   # меняется из main()


class QuotaExceeded(RuntimeError):
    """Суточный лимит сервиса исчерпан: ждать бессмысленно, надо продолжить завтра."""


class ServiceBlocked(RuntimeError):
    """Сервис не отвечает дольше, чем мы готовы ждать."""


# ------------------------------------------------------------------ квота
_spent = {"minute": 0.0, "hour": 0.0, "day": 0.0}
_started = {"minute": time.time(), "hour": time.time(), "day": time.time()}
_total = 0.0
_limits = {}

WINDOWS = (("minute", 60, BUDGET_MINUTE), ("hour", 3600, BUDGET_HOUR), ("day", 86400, BUDGET_DAY))


def cost_estimate(locations, days, models, variables):
    """Цена запроса в единицах квоты: замерено на сервисе, ошибка меньше процента."""
    return locations * max(1.0, days * models * variables / 140.0)


def _note(resp, units):
    """Запоминает потраченное и заголовки лимитов из ответа сервиса."""
    global _total
    spent = float(resp.headers.get("X-RateLimit-Cost", units) or units)
    _total += spent
    for name, window, _ in WINDOWS:
        if time.time() - _started[name] >= window:
            _started[name], _spent[name] = time.time(), 0.0
        _spent[name] += spent
    for key in ("X-RateLimit-Remaining", "X-RateLimit-Limit"):
        if resp.headers.get(key) is not None:
            _limits[key] = resp.headers[key]


def quota_state():
    """Сколько единиц осталось по минутному, часовому и суточному лимиту."""
    for name, window, _ in WINDOWS:
        if time.time() - _started[name] >= window:
            _started[name], _spent[name] = time.time(), 0.0
    state = {name: limit - _spent[name] for name, _, limit in WINDOWS}
    state["spent"] = _total
    return state


def _wait_for_quota(units):
    """Придерживает запрос, если он не влезает в собственный лимит."""
    while True:
        state = quota_state()
        free = {k: v for k, v in state.items() if k != "spent"}
        if all(v >= units for v in free.values()):
            return
        name = min(free, key=free.get)
        if name == "day":
            left = (86400 - (time.time() - _started["day"])) / 3600
            raise QuotaExceeded(f"суточный лимит исчерпан, продолжить через {left:.1f} ч")
        pause = max(5.0, min((60 if name == "minute" else 3600) -
                             (time.time() - _started[name]), 1800.0))
        print(f"    пауза {pause:.0f} с: лимит на {name} почти исчерпан "
              f"(осталось {free[name]:.0f} ед, запрос стоит {units:.0f})", flush=True)
        time.sleep(pause + 1)


# ------------------------------------------------------------------ запросы
def reason(resp):
    """Причина отказа в понятном виде (у Open-Meteo это поле reason в JSON)."""
    try:
        data = resp.json()
        if isinstance(data, dict):
            return str(data.get("reason") or data)[:200]
    except ValueError:
        pass
    return (resp.text or "")[:200]


def seconds_to_wait(resp):
    """Сколько сервис просит подождать."""
    for key in ("Retry-After", "X-RateLimit-Reset"):
        value = resp.headers.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        return number if key == "Retry-After" else max(1.0, number - time.time())
    return 60.0


def _request(url, params, units):
    """Один запрос с учётом квоты и повторами при сбоях сети."""
    _wait_for_quota(units)
    for attempt in range(4):
        try:
            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            _note(resp, units)
            if resp.status_code == 429:
                text = reason(resp)
                wait = seconds_to_wait(resp)
                if "daily" in text.lower() or wait > MAX_WAIT:
                    raise QuotaExceeded(f"лимит сервиса исчерпан: {text}")
                print(f"    сервис просит подождать {wait:.0f} с: {text}", flush=True)
                time.sleep(wait + 1)
                continue
            if resp.status_code >= 500:
                raise requests.exceptions.RetryError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp.json()
        except (QuotaExceeded, requests.exceptions.HTTPError):
            raise                       # 400 - модель не поддерживает точку, повторять бессмысленно
        except Exception as error:
            if attempt == 3:
                raise ServiceBlocked(f"{type(error).__name__}: {error}")
            time.sleep(10 * (attempt + 1))
    raise ServiceBlocked("сервис не ответил после нескольких попыток")


def _to_frame(payload, names):
    """Ответ сервиса (один объект или список) -> таблица с нашими названиями столбцов."""
    frame = pd.DataFrame(payload["hourly"])
    frame["time"] = pd.to_datetime(frame["time"])
    frame = frame.set_index("time").apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame(index=frame.index)
    for ours, api in names.items():
        column = next((c for c in frame.columns if c.startswith(api)), None)
        out[ours] = frame[column] if column is not None else np.nan
    return out


def _fetch_chunk(group, start, end, day):
    """Один кусок по времени для группы точек: {точка: таблица}."""
    query = dict(timezone="UTC", wind_speed_unit="ms",
                 start_date=str(start), end_date=str(end),
                 latitude=",".join(f"{CITIES[c][0]}" for c in group),
                 longitude=",".join(f"{CITIES[c][1]}" for c in group))
    names = dict(BASE_API) if OPTIONS["base_only"] else dict(API_VARS)
    days = (end - start).days + 1
    units = cost_estimate(len(group), days, len(MODELS), len(names))

    answer = _request(ARCH_URL, {**query, "hourly": ",".join(names.values())}, units)
    answer = answer if isinstance(answer, list) else [answer]
    frames = {}
    for city, item in zip(group, answer):
        fact = _to_frame(item, BASE_API)
        fact.columns = [f"fact_{c}" for c in fact.columns]
        fact.attrs["services"] = []
        frames[city] = fact

    suffix = f"_previous_day{day}"
    for service, model in MODELS.items():
        try:
            answer = _request(PREV_URL, {**query, "models": model,
                                         "hourly": ",".join(v + suffix for v in names.values())}, units)
        except requests.exceptions.HTTPError as error:
            if error.response is not None and error.response.status_code == 400:
                print(f"    {model}: сервис отказал ({reason(error.response)}), пропускаю модель")
                continue
            raise
        answer = answer if isinstance(answer, list) else [answer]
        for city, item in zip(group, answer):
            part = _to_frame(item, names)
            for column in part.columns:
                frames[city][f"{column}_{service}"] = part[column]
            frames[city].attrs["services"].append(service)
        time.sleep(0.3)
    return frames


# ------------------------------------------------------------------ кэш кусков
def _tag():
    return "base" if OPTIONS["base_only"] else "full"


def raw_dir(city, day):
    return os.path.join(RAW_DIR, f"{city}_d{day}_{_tag()}")


def chunk_path(city, day, start, end):
    return os.path.join(raw_dir(city, day), f"{start}_{end}.csv")


def _save_raw(city, day, start, end, frame):
    """Один кусок - один файл, поэтому файлы не портятся при обрыве."""
    part = frame.copy()
    if len(part) == 0:
        return
    if (part.index.min() > pd.Timestamp(start) or
            part.index.max() < pd.Timestamp(end) - pd.Timedelta(days=1)):
        return                      # сервис отдал не весь кусок - не выдаём его за полный
    os.makedirs(raw_dir(city, day), exist_ok=True)
    part["services"] = ",".join(frame.attrs.get("services", []))
    part.index.name = "time"
    part.to_csv(chunk_path(city, day, start, end))


def _chunk_done(city, day, start, end):
    return os.path.exists(chunk_path(city, day, start, end))


def _load_raw(city, day):
    """Склеивает все куски точки; куски с другим набором столбцов (старый запуск) пропускает."""
    files = sorted(glob.glob(os.path.join(raw_dir(city, day), "*.csv")))
    parts, services, columns = [], set(), None
    for path in files:
        try:
            part = pd.read_csv(path, index_col=0, parse_dates=True)
        except Exception as error:
            print(f"    не читается кусок {os.path.basename(path)} ({error}), пропускаю")
            continue
        if columns is None:
            columns = list(part.columns)
        elif list(part.columns) != columns:
            print(f"    у куска {os.path.basename(path)} другой набор столбцов, пропускаю")
            continue
        if "services" in part.columns:
            services |= {s for v in part["services"].dropna().unique()
                         for s in str(v).split(",") if s}
            part = part.drop(columns=["services"])
        parts.append(part)
    if not parts:
        return None
    data = pd.concat(parts)
    data = data[~data.index.duplicated()].sort_index()
    data.attrs["services"] = sorted(services)
    return data


# ------------------------------------------------------------------ сборка
def _fill_from_others(data, variables):
    """Пустое значение модели закрываем средним по остальным моделям в этой же строке."""
    for name in variables:
        columns = [f"{name}_{s}" for s in MODELS]
        for column in columns:
            if column not in data.columns:
                data[column] = np.nan
        if name == "gust":          # по порывам среднее считаем отдельно, по трём моделям
            continue
        mean = data[columns].mean(axis=1)
        for column in columns:
            data[column] = data[column].fillna(mean)
    return data


def _assemble(raw, day):
    """Сырые часы -> строки в формате проекта."""
    data = raw.copy()
    present = [name for name in API_VARS if any(f"{name}_{s}" in data.columns for s in MODELS)]
    data = _fill_from_others(data, present)

    gust = [f"gust_{s}" for s in GUST_SERVICES if f"gust_{s}" in data.columns
            and data[f"gust_{s}"].notna().any()]
    data["gust_mean"] = data[gust].mean(axis=1) if gust else np.nan
    data["gust_spread"] = data[gust].max(axis=1) - data[gust].min(axis=1) if gust else np.nan
    data["gust_models"] = len(gust)

    data["horizon"] = 24 * day
    for name in ("wind", "temp", "precip"):
        data[f"{name}_now"] = data[f"fact_{name}"].shift(24 * day)   # погода на момент прогноза
    data = data.dropna(subset=[f"fact_{name}" for name in BASE_API] +
                       ["wind_now", "temp_now", "precip_now"])

    data["issued_at"] = data.index - pd.Timedelta(days=day)
    data["hour_sin"] = np.sin(2 * np.pi * data["issued_at"].dt.hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["issued_at"].dt.hour / 24)
    data["no_fly"] = verdict_by_rules(data["fact_wind"], data["fact_gust"],
                                      data["fact_temp"], data["fact_precip"])
    return data.reset_index().rename(columns={"index": "time"})


def _keep_full_period(raw):
    """Оставляет непрерывный участок, где есть обязательные данные.

    Обязательные - это факт и те столбцы моделей, что заполнены почти всегда (95%).
    Бывает, что у модели параметра нет месяцами (meteofrance и ветер): такие столбцы
    сюда не попадают, а редкие пропуски закрываются средним по остальным моделям.
    """
    core = [c for c in raw.columns if c.startswith("fact_")]
    reliable = [c for c in raw.columns
                if c.split("_")[0] in BASE_API and not c.startswith("fact_")
                and raw[c].notna().mean() >= 0.95]
    full = raw[core + reliable].notna().all(axis=1)
    if not full.any():
        return None
    return raw.loc[full.idxmax():full[::-1].idxmax()].copy()


def cities_path(city, day):
    return os.path.join(CITY_DIR, f"{city}_d{day}.csv")


def _chunk_ranges(start, end, size):
    ranges, day = [], start
    while day <= end:
        last = min(day + dt.timedelta(days=size - 1), end)
        ranges.append((day, last))
        day = last + dt.timedelta(days=1)
    return ranges


def load_all(cities=None, days=None, start=None, end=None):
    """Скачивает недостающее и возвращает готовый общий датасет."""
    cities = list(cities or CITIES)
    days = days or HORIZON_DAYS
    start = start or START_DATE
    end = end or (dt.date.today() - dt.timedelta(days=7))
    os.makedirs(CITY_DIR, exist_ok=True)

    for day in days:
        todo = [c for c in cities if not os.path.exists(cities_path(c, day))]
        if not todo:
            print(f"+{day} сут.: всё уже собрано ({len(cities)} точек)")
            continue
        _download(todo, day, start, end)
        _build(todo, day)

    parts = [pd.read_csv(cities_path(c, d), parse_dates=["issued_at"])
             for c in cities for d in days if os.path.exists(cities_path(c, d))]
    missing = [c for c in cities if not any(os.path.exists(cities_path(c, d)) for d in days)]
    if missing:
        raise RuntimeError("Не собраны точки: " + ", ".join(missing) +
                           ". Запустите загрузчик ещё раз - он докачает только недостающее.")
    data = pd.concat(parts).sort_values("issued_at").reset_index(drop=True)
    data["holdout"] = data["city"].isin(HOLDOUT)
    print(f"\nИтого: {len(data)} строк, точек {data['city'].nunique()} "
          f"(для проверки {data.loc[data['holdout'], 'city'].nunique()}), "
          f"период {data['issued_at'].min():%d.%m.%Y} - {data['issued_at'].max():%d.%m.%Y}, "
          f"доля 'нельзя' {data['no_fly'].mean():.0%}")
    return data


def _download(todo, day, start, end):
    """Качает отсутствующие куски пачками; размер куска подстраивается под ответы сервиса."""
    total_days = (end - start).days + 1
    names = BASE_API if OPTIONS["base_only"] else API_VARS
    cost = sum(cost_estimate(min(OPTIONS["batch"], len(todo) - i), total_days, len(MODELS), len(names))
               + cost_estimate(min(OPTIONS["batch"], len(todo) - i), total_days, 1, len(names))
               for i in range(0, len(todo), OPTIONS["batch"]))
    print(f"+{day} сут.: не хватает {len(todo)} точек, период {start} - {end}", flush=True)
    print(f"  оценка стоимости: ~{cost:,.0f} единиц квоты (лимит сервиса - 10 000 в сутки)."
          .replace(",", " "), flush=True)
    if cost > BUDGET_DAY:
        print("  ВНИМАНИЕ: за сутки столько не пройдёт. Скачанное сохраняется, "
              "второй запуск докачает остаток.", flush=True)

    batch = OPTIONS["batch"]
    for i in range(0, len(todo), batch):
        group = todo[i:i + batch]
        print(f"  группа {i // batch + 1}/{(len(todo) + batch - 1) // batch}: {', '.join(group)}",
              flush=True)
        size, moment = OPTIONS["chunk"], start
        while moment <= end:
            last = min(moment + dt.timedelta(days=size - 1), end)
            if all(_chunk_done(c, day, moment, last) for c in group):
                moment = last + dt.timedelta(days=1)
                size = min(CHUNK_MAX, int(size * 1.5))     # растём так же, как при скачивании,
                continue                                   # иначе границы кусков съедут
            try:
                frames = _fetch_chunk(group, moment, last, day)
            except QuotaExceeded:
                raise SystemExit(f"ОСТАНОВЛЕНО: лимит сервиса исчерпан. Скачанное в {RAW_DIR}, "
                                 f"запустите загрузчик снова позже.")
            except Exception as error:
                if size <= CHUNK_MIN:
                    print(f"  {moment} - {last}: не вышло и мелким куском ({type(error).__name__}), "
                          f"пропускаю", flush=True)
                    moment = last + dt.timedelta(days=1)
                    continue
                size = max(CHUNK_MIN, size // 2)
                print(f"  {moment}: сбой ({type(error).__name__}), уменьшаю кусок до {size} дн.",
                      flush=True)
                continue
            for city, frame in frames.items():
                _save_raw(city, day, moment, last, frame)
            moment = last + dt.timedelta(days=1)
            size = min(CHUNK_MAX, int(size * 1.5))
            state = quota_state()
            print(f"    {moment - dt.timedelta(days=1)} готово, кусок {size} дн. | "
                  f"израсходовано {state['spent']:.0f} ед, осталось "
                  f"мин {state['minute']:.0f}, час {state['hour']:.0f}, сутки {state['day']:.0f}"
                  f" | сервис: {_limits.get('X-RateLimit-Remaining', '?')} из "
                  f"{_limits.get('X-RateLimit-Limit', '?')}", flush=True)


def _build(todo, day):
    """Собирает готовые файлы точек из скачанных кусков."""
    for city in todo:
        raw = _load_raw(city, day)
        if raw is None or raw.empty:
            print(f"{city}: ничего не скачалось, докачается при следующем запуске")
            continue
        raw = _keep_full_period(raw)
        if raw is None or len(raw) == 0:
            print(f"{city}: после очистки нет строк, пропускаю")
            continue
        out = _assemble(raw, day)
        if len(out) == 0:
            print(f"{city}: после очистки нет строк, пропускаю")
            continue
        out["city"], out["region"] = city, CITIES[city][2]
        out["lat"], out["lon"] = CITIES[city][0], CITIES[city][1]
        out.to_csv(cities_path(city, day), index=False)
        print(f"{city} (+{day} сут.): {len(out)} строк, 'нельзя' {out['no_fly'].mean():.0%}, "
              f"моделей {len(raw.attrs.get('services') or [])}", flush=True)


def rebuild(days=None):
    """Пересобирает файлы точек из кусков, не обращаясь к сервису (квота не тратится)."""
    print(f"Пересборка из {RAW_DIR}, запросов к сервису не будет")
    for day in days or HORIZON_DAYS:
        _build([c for c in CITIES if os.path.isdir(raw_dir(c, day))], day)


def main():
    parser = argparse.ArgumentParser(description="Загрузка погоды и прогнозов Open-Meteo")
    parser.add_argument("--start", default=None, help="с какой даты (2025-05-01)")
    parser.add_argument("--end", default=None, help="по какую дату (по умолчанию сегодня - 7 дней)")
    parser.add_argument("--days", default=None, help="горизонты через запятую: 1 или 1,3")
    parser.add_argument("--batch", type=int, default=BATCH, help="точек в одном запросе")
    parser.add_argument("--base-only", action="store_true", help="только четыре базовых параметра")
    parser.add_argument("--rebuild", action="store_true", help="только пересобрать файлы из кусков")
    args = parser.parse_args()

    OPTIONS["batch"] = args.batch
    OPTIONS["base_only"] = args.base_only
    days = [int(x) for x in args.days.split(",")] if args.days else HORIZON_DAYS
    if args.rebuild:
        return rebuild(days)
    load_all(days=days,
             start=dt.date.fromisoformat(args.start) if args.start else None,
             end=dt.date.fromisoformat(args.end) if args.end else None)


if __name__ == "__main__":
    main()
