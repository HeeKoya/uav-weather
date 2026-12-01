"""Проверка, что все точки скачаны полностью.

Запуск:
    python check_download.py                # горизонты из data_loader
    python check_download.py --days 1,3

Для каждой точки показывает: сколько строк, за какой период, все ли дни на месте,
сколько пропущенных часов и долю «нельзя». В конце - список найденных проблем.

Столбцы gust_svc1, gust_svc4, gust_svc6 пусты: у этих моделей порывов нет,
поэтому проблемой они не считаются.
"""

import argparse
import datetime as dt
import glob
import os

import pandas as pd

from common import CITIES, GUST_SERVICES, HOLDOUT, MODELS

EXPECTED_EMPTY = {f"gust_{s}" for s in MODELS if s not in GUST_SERVICES}
START_DATE = dt.date(2025, 5, 1)


def human(megabytes):
    return f"{megabytes:.1f} МБ" if megabytes >= 1 else f"{megabytes * 1024:.0f} КБ"


def describe(city, path):
    """Одна строка таблицы по файлу точки."""
    data = pd.read_csv(path, parse_dates=["issued_at"])
    first, last = data["issued_at"].min(), data["issued_at"].max()
    days = (last.normalize() - first.normalize()).days + 1
    broken = [c for c in data.columns
              if c.split("_")[0] in ("wind", "gust", "temp", "precip")
              and not c.endswith("_now") and c not in EXPECTED_EMPTY
              and data[c].isna().mean() > 0.5]
    return {
        "Точка": city,
        "Строк": len(data),
        "С": f"{first:%d.%m.%y}",
        "По": f"{last:%d.%m.%y}",
        "Дней": days,
        "Дыр, ч": days * 24 - len(data),
        "нельзя": f"{data['no_fly'].mean():.0%}",
        "порывы": f"{data['gust_mean'].notna().mean():.0%}" if "gust_mean" in data else "-",
        "Размер": human(os.path.getsize(path) / 1e6),
        "битых*": len(broken),
        "holdout": "да" if city in HOLDOUT else "",
    }, broken, first


def main():
    parser = argparse.ArgumentParser(description="Проверка скачанных данных")
    parser.add_argument("--dir", default="data/cities")
    parser.add_argument("--days", default=None, help="горизонты через запятую")
    parser.add_argument("--start", default=str(START_DATE))
    args = parser.parse_args()

    from data_loader import HORIZON_DAYS
    days = [int(x) for x in args.days.split(",")] if args.days else HORIZON_DAYS
    end = dt.date.today() - dt.timedelta(days=7)
    expected = (end - dt.date.fromisoformat(args.start)).days * 24   # первый день не считается
    print(f"Ожидаю примерно {expected} часов на точку и горизонт "
          f"(период {args.start} - {end})\n")

    problems = []
    for day in days:
        files = glob.glob(os.path.join(args.dir, f"*_d{day}.csv"))
        if not files:
            problems.append(f"+{day} сут.: файлов нет")
            continue
        rows = []
        for path in sorted(files):
            city = os.path.basename(path).split("_d")[0]
            row, broken, first = describe(city, path)
            rows.append(row)
            if broken:
                problems.append(f"+{day} {city}: пустые столбцы {', '.join(broken[:4])}")
            if row["Дней"] * 24 < expected * 0.95:
                problems.append(f"+{day} {city}: только {row['Дней']} дн. (не хватает данных)")
            if row["Дыр, ч"] > 48:
                problems.append(f"+{day} {city}: {row['Дыр, ч']} пропущенных часов")

        table = pd.DataFrame(rows).set_index("Точка")
        print(f"=== Горизонт +{day} суток: файлов {len(files)} ===")
        print(table.to_string())
        missing = [c for c in CITIES if c not in table.index]
        if missing:
            print(f"\nНЕ СКАЧАНЫ ({len(missing)}): {', '.join(missing)}")
            problems.append(f"+{day} сут.: не скачаны {len(missing)} точек: {', '.join(missing)}")
        total = table["Строк"].sum()
        megabytes = sum(os.path.getsize(p) for p in files) / 1e6
        print(f"\nвсего строк: {total:,} | всего данных: {human(megabytes)}\n".replace(",", " "))

    print(f"Ожидаемо пустые столбцы (это норма): {', '.join(sorted(EXPECTED_EMPTY))}")
    gaps = check_gaps(args.dir, days)
    print("Разрывов внутри периода нет." if not gaps else "\n".join(gaps))

    print("=" * 70)
    if not problems:
        print("ПРОБЛЕМ НЕТ: все точки и горизонты на месте.")
    else:
        print(f"НАЙДЕНО ПРОБЛЕМ: {len(problems)}")
        for problem in problems[:40]:
            print("  -", problem)
        if len(problems) > 40:
            print(f"  ... и ещё {len(problems) - 40}")
        print("\nЧто делать: запустить python data_loader.py с теми же параметрами - "
              "он докачает только недостающие куски.")


def check_gaps(directory, days):
    """Ищет пропуски больше трёх часов внутри периода (обычно это стыки кусков)."""
    found = []
    for day in days:
        for path in sorted(glob.glob(os.path.join(directory, f"*_d{day}.csv"))):
            data = pd.read_csv(path, parse_dates=["issued_at"])
            steps = data["issued_at"].diff().dt.total_seconds().div(3600)
            big = steps[steps > 3]
            if len(big):
                city = os.path.basename(path).split("_d")[0]
                found.append(f"  +{day} {city}: {len(big)} разрывов, самый большой "
                             f"{big.max():.0f} ч (первый на {data.loc[big.index[0], 'issued_at']:%d.%m.%Y})")
    return found


if __name__ == "__main__":
    main()
