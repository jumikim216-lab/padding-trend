"""Fetch only missing single-keyword weekly Google Trends windows."""
import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from pytrends.request import TrendReq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/google"
CACHE = RAW / "extension"
CITIES = {"서울": "KR-11", "부산": "KR-26", "대구": "KR-27",
          "인천": "KR-28", "광주": "KR-29", "대전": "KR-30"}
REGIONAL = [
    ("2016-12-01", "2021-11-30"),
    ("2020-12-01", "2022-11-30"),
    ("2021-12-01", "2026-11-30"),
]
NATIONAL = [
    ("2004-01-01", "2008-12-31"),
    ("2008-01-01", "2012-12-31"),
    ("2012-01-01", "2016-12-31"),
    ("2016-01-01", "2020-12-31"),
    ("2019-01-01", "2023-12-31"),
    ("2021-12-01", "2026-11-30"),
]


def cache_path(geo, keyword, start, end):
    filename = f"{start}_{end}.csv"
    existing = RAW / "weekly_single" / keyword / filename
    if geo == "KR" and existing.is_file():
        return existing
    return CACHE / geo / keyword / filename


def record(path, **details):
    with (CACHE / "requests_log.jsonl").open("a", encoding="utf-8") as stream:
        details.update(file=str(path.relative_to(ROOT)), retrieved_at=datetime.now(timezone.utc).isoformat())
        stream.write(json.dumps(details, ensure_ascii=False) + "\n")


def fetch(attempts, scope):
    regional = [(geo, "패딩", *window) for geo in CITIES.values() for window in REGIONAL]
    national = [("KR", keyword, *window) for keyword in ("패딩", "코트") for window in NATIONAL]
    queries = {"all": national + regional, "national": national, "regional": regional}[scope]
    pending = [(args, cache_path(*args)) for args in queries if not cache_path(*args).exists()]
    if not pending:
        return 0
    CACHE.mkdir(parents=True, exist_ok=True)
    for (geo, keyword, start, end), path in pending:
        for attempt in range(attempts):
            try:
                client = TrendReq(hl="ko", tz=-540, timeout=(10, 30))
                client.build_payload([keyword], timeframe=f"{start} {end}", geo=geo)
                frame = client.interest_over_time()
                if frame.empty:
                    frame = frame.reindex(columns=[keyword, "isPartial"])
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                frame.to_csv(temporary, index_label="date")
                temporary.replace(path)
                record(path, geo=geo, keyword=keyword, rows=len(frame), status="ok")
                print(f"{geo} {keyword} {start} {end}: {len(frame)}", flush=True)
            except Exception as error:
                record(path, geo=geo, keyword=keyword, status="error", error=str(error))
                print(f"{geo} {keyword} {start} {end}: {error}", flush=True)
                if attempt + 1 == attempts:
                    return 1
                time.sleep(60 * 2**attempt)
            else:
                time.sleep(random.uniform(4, 8))
                break
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--scope", choices=["all", "national", "regional"], default="all")
    args = parser.parse_args()
    raise SystemExit(fetch(args.attempts, args.scope))
