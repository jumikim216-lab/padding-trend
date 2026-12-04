"""서울과 6도시 인구가중 일평균기온으로 검색 시작·급증 기온을 비교한다.

기본 실행은 동봉 ASOS 관측값을 사용한다. --source openmeteo는 이전 재분석 비교를 재현한다.
실행: .venv/bin/python -I src/robust/national_temp.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import common as C            # noqa: E402
from src.analysis import onset as O             # noqa: E402
from src.analysis import threshold as T         # noqa: E402

OUT = ROOT / "results" / "robust"
RAW = OUT / "raw"
BUNDLED = OUT / "openmeteo_6city_daily.csv"
URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2016-01-01", "2026-11-30"

# 도시 중심(시청 부근) 좌표. 서울은 기존 fetch_temperature.py 와 같은 ASOS 108 좌표.
CITIES = {
    "서울": (37.5714, 126.9658),
    "부산": (35.1796, 129.0756),
    "인천": (37.4563, 126.7052),
    "대구": (35.8714, 128.6014),
    "대전": (36.3504, 127.3845),
    "광주": (35.1595, 126.8526),
}
# 가중치: 2020년 12월 말 주민등록인구(행정안전부), 만 명 단위로 반올림한 값.
# (이 세션에서 원문 재확인은 못 했으므로 '근사'로 표기하고, 동일가중 버전도 함께 계산해
#  가중치 선택이 결론에 영향이 없는지 본다.)
POP_2020_10K = {"서울": 967, "부산": 339, "인천": 294, "대구": 242, "대전": 146, "광주": 145}


def fetch_city(name, lat, lon, bundled):
    f = RAW / f"openmeteo_{name}.csv"
    if f.exists():
        return pd.read_csv(f, parse_dates=["date"]).set_index("date")["tavg"]
    if name in bundled:
        return bundled[name].rename("tavg")
    params = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
              "daily": "temperature_2m_mean", "timezone": "Asia/Seoul"}
    for k in range(4):
        r = requests.get(URL, params=params, timeout=90)
        if r.status_code == 200:
            break
        time.sleep(5 * (k + 1))
    r.raise_for_status()
    js = r.json()
    s = pd.Series(js["daily"]["temperature_2m_mean"], index=pd.to_datetime(js["daily"]["time"]),
                  name="tavg", dtype=float)
    s.index.name = "date"
    s.to_frame().to_csv(f)
    meta = RAW / "provenance.json"
    prov = json.loads(meta.read_text()) if meta.exists() else {}
    prov[name] = {"request_url": r.url, "grid": {k: js.get(k) for k in ("latitude", "longitude", "elevation")},
                  "retrieved_at": pd.Timestamp.now().isoformat(timespec="seconds"), "rows": len(s)}
    meta.write_text(json.dumps(prov, ensure_ascii=False, indent=2))
    time.sleep(1)
    return s


def results_with(df_base, tavg: pd.Series, label: str):
    """기온 열만 바꿔 끼우고 본 분석과 같은 함수로 시작·급증 기온을 계산."""
    df = df_base.copy()
    df["tavg"] = tavg.reindex(df.index).values
    st = C.build_season_table(df)
    on = O.onset_table(st)
    full = on[on.season.isin(C.SEASONS)]
    rows = []
    for item in C.ITEMS:
        g = full[full.item == item]
        d = T.rising_data(st, item)
        surge = T.lowess_summaries(*T.lowess_curve(d["t7"].values, d["level"].values))[1]
        if label.startswith("ASOS"):
            # The LOWESS grid has 0.1 °C resolution. Treat identical grid points as ties.
            surge = round(surge, 1)
        rows.append({"item": item, f"onset_t7_median_{label}": float(g.onset30_t7.median()),
                     f"surge_t_{label}": surge})
    # 시즌별로 '시작 기온이 높은 품목 = 먼저'로 순위를 매겨 Kendall W (기온 기준 순서의 일관성)
    piv = full.pivot(index="season", columns="item", values="onset30_t7")[C.ITEMS].dropna()
    W = O.kendall_w((-piv).rank(axis=1, method="average").values)["W"]
    return pd.DataFrame(rows).set_index("item"), on, W


def asos_cities(base):
    """서울 108은 본 분석과 같은 관측값, 나머지는 동봉 5개 지점 관측값."""
    path = ROOT / "data/raw/kma/kma_asos_daily_temperature.csv"
    station_city = {159: "부산", 112: "인천", 143: "대구", 133: "대전", 156: "광주"}
    records = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["일시"])
    records = records[records["지점"].isin(station_city) & records["일시"].isin(base.index)]
    cities = records.pivot(index="일시", columns="지점", values="평균기온(°C)").rename(columns=station_city)
    cities = cities.reindex(index=base.index).assign(서울=base["tavg"])
    cities = cities.reindex(columns=CITIES)
    if cities.isna().any().any():
        raise ValueError("분석 기간의 6도시 ASOS 일평균기온에 결측값이 있습니다.")
    return cities


def openmeteo_cities():
    RAW.mkdir(parents=True, exist_ok=True)
    bundled = (pd.read_csv(BUNDLED, parse_dates=["date"]).set_index("date")
               if BUNDLED.is_file() else pd.DataFrame())
    return pd.DataFrame({name: fetch_city(name, lat, lon, bundled)
                         for name, (lat, lon) in CITIES.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["asos", "openmeteo"], default="asos")
    source = parser.parse_args().source
    base = C.load_daily()
    if source == "asos":
        temps = asos_cities(base)
        prefix, file_prefix = "ASOS", "asos_"
    else:
        temps = openmeteo_cities()
        prefix, file_prefix = "OM", ""
    w = pd.Series(POP_2020_10K, dtype=float)
    w = w / w.sum()
    temps["전국_인구가중"] = (temps[list(CITIES)] * w).sum(axis=1, min_count=len(CITIES))
    temps["전국_동일가중"] = temps[list(CITIES)].mean(axis=1, skipna=False)
    if source == "openmeteo":
        temps.round(3).to_csv(BUNDLED, encoding="utf-8-sig")

    seoul, weighted, equal = (f"{prefix}{label}" for label in ("서울", "전국가중", "전국동일"))
    variants = {seoul: temps["서울"], weighted: temps["전국_인구가중"], equal: temps["전국_동일가중"]}
    if source == "openmeteo":
        variants = {"KMA서울": base["tavg"], **variants}
    res, ons, Ws = {}, {}, {}
    for k, s in variants.items():
        res[k], ons[k], Ws[k] = results_with(base, s, k)
    tab = pd.concat(res.values(), axis=1)
    # 시작 '날짜'가 기온 자료와 무관한지 확인
    same_dates = all(ons[seoul]["onset30_dos"].equals(ons[k]["onset30_dos"]) for k in ons)

    for kind in ["onset_t7_median", "surge_t"]:
        tab[f"{kind}_diff_national_minus_seoul"] = tab[f"{kind}_{weighted}"] - tab[f"{kind}_{seoul}"]
        tab[f"{kind}_diff_equalw_minus_seoul"] = tab[f"{kind}_{equal}"] - tab[f"{kind}_{seoul}"]
        for k in variants:
            tab[f"{kind}_rank_{k}"] = tab[f"{kind}_{k}"].rank(ascending=False, method="min").astype(int)
    tab = tab.loc[tab[f"onset_t7_median_rank_{seoul}"].sort_values().index]
    tab.round(2).to_csv(OUT / f"{file_prefix}national_vs_seoul_by_item.csv", encoding="utf-8-sig")

    summ = {"onset_dates_identical_across_temperature_sources": bool(same_dates),
            "weights_pop2020_10k": POP_2020_10K,
            "weights_normalised": w.round(4).to_dict()}
    if source == "openmeteo":
        chk = (temps["서울"].reindex(base.index) - base["tavg_openmeteo"]).abs().max()
        summ["openmeteo_seoul_matches_existing_tavg_openmeteo_maxabs"] = float(chk)
    for kind in ["onset_t7_median", "surge_t"]:
        d = tab[f"{kind}_diff_national_minus_seoul"]
        rho, _ = stats.spearmanr(tab[f"{kind}_{seoul}"], tab[f"{kind}_{weighted}"])
        rho_eq, _ = stats.spearmanr(tab[f"{kind}_{seoul}"], tab[f"{kind}_{equal}"])
        summ[kind] = {
            "diff_mean": float(d.mean()), "diff_min": float(d.min()), "diff_max": float(d.max()),
            "spearman_seoul_vs_national": float(rho), "spearman_seoul_vs_equalweight": float(rho_eq),
            f"order_{seoul}": list(tab[f"{kind}_{seoul}"].sort_values(ascending=False).index),
            f"order_{weighted}": list(tab[f"{kind}_{weighted}"].sort_values(ascending=False).index),
            "order_identical": tab[f"{kind}_rank_{seoul}"].equals(tab[f"{kind}_rank_{weighted}"]),
        }
    summ["kendall_W_onset_temperature_ranks"] = {k: round(v, 4) for k, v in Ws.items()}
    # 날짜 기준 Kendall W 는 기온과 무관 → 본 분석 값 그대로
    (OUT / f"{file_prefix}national_vs_seoul_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(tab.round(2).to_string()); print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
