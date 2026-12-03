"""
한계 2 점검: 서울 한 지점 기온 대신 '전국(6대 도시 인구가중) 기온'을 쓰면 결론이 바뀌는가?
==========================================================================
- 저장된 6개 도시의 일평균기온(2016-01-01~2026-11-30)을 우선 사용한다.
- 자료가 없는 도시만 Open-Meteo 과거 기상 API(재분석 자료, 키 없음)에서 받는다.
- Open-Meteo는 관측소(KMA ASOS)와 차이가 있으므로, '관측소 vs 재분석'이 아니라
  같은 Open-Meteo 안에서 (i) 서울 vs (ii) 전국 가중평균을 비교한다(상대 비교).
- 검색 시작 기온(onset30_t7 중앙값)과 급증 기온(LOWESS 기울기 최대)을 src/analysis 의 같은 함수로 다시 계산.
- 검색 시작 '날짜'는 검색 자료만으로 정해지므로 기온 자료를 바꿔도 변하지 않는다(코드로 확인).
실행: .venv/bin/python -I src/robust/national_temp.py   (프로젝트 최상위에서)
도시별 캐시(results/robust/raw/) 또는 동봉 openmeteo_6city_daily.csv에서 읽으면 오프라인으로 실행된다.
"""
from __future__ import annotations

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
        rows.append({"item": item, f"onset_t7_median_{label}": float(g.onset30_t7.median()),
                     f"surge_t_{label}": surge})
    # 시즌별로 '시작 기온이 높은 품목 = 먼저'로 순위를 매겨 Kendall W (기온 기준 순서의 일관성)
    piv = full.pivot(index="season", columns="item", values="onset30_t7")[C.ITEMS].dropna()
    W = O.kendall_w((-piv).rank(axis=1, method="average").values)["W"]
    return pd.DataFrame(rows).set_index("item"), on, W


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    bundled = (pd.read_csv(BUNDLED, parse_dates=["date"]).set_index("date")
               if BUNDLED.is_file() else pd.DataFrame())
    temps = pd.DataFrame({name: fetch_city(name, lat, lon, bundled)
                          for name, (lat, lon) in CITIES.items()})
    w = pd.Series(POP_2020_10K, dtype=float); w = w / w.sum()
    temps["전국_인구가중"] = (temps[list(CITIES)] * w).sum(axis=1)
    temps["전국_동일가중"] = temps[list(CITIES)].mean(axis=1)
    temps.round(3).to_csv(BUNDLED, encoding="utf-8-sig")

    base = C.load_daily()
    # 점검: 우리가 받은 Open-Meteo 서울이 기존 merged_naver.csv 의 tavg_openmeteo 와 같은가
    chk = (temps["서울"].reindex(base.index) - base["tavg_openmeteo"]).abs().max()

    variants = {"KMA서울": base["tavg"], "OM서울": temps["서울"],
                "OM전국가중": temps["전국_인구가중"], "OM전국동일": temps["전국_동일가중"]}
    res, ons, Ws = {}, {}, {}
    for k, s in variants.items():
        res[k], ons[k], Ws[k] = results_with(base, s, k)
    tab = pd.concat(res.values(), axis=1)
    # 시작 '날짜'가 기온 자료와 무관한지 확인
    same_dates = all(ons["OM서울"]["onset30_dos"].equals(ons[k]["onset30_dos"]) for k in ons)

    for kind in ["onset_t7_median", "surge_t"]:
        tab[f"{kind}_diff_national_minus_seoul"] = tab[f"{kind}_OM전국가중"] - tab[f"{kind}_OM서울"]
        tab[f"{kind}_diff_equalw_minus_seoul"] = tab[f"{kind}_OM전국동일"] - tab[f"{kind}_OM서울"]
        for k in variants:
            tab[f"{kind}_rank_{k}"] = tab[f"{kind}_{k}"].rank(ascending=False, method="min").astype(int)
    tab = tab.loc[tab["onset_t7_median_rank_OM서울"].sort_values().index]
    tab.round(2).to_csv(OUT / "national_vs_seoul_by_item.csv", encoding="utf-8-sig")

    summ = {"openmeteo_seoul_matches_existing_tavg_openmeteo_maxabs": float(chk),
            "onset_dates_identical_across_temperature_sources": bool(same_dates),
            "weights_pop2020_10k": POP_2020_10K,
            "weights_normalised": w.round(4).to_dict()}
    for kind in ["onset_t7_median", "surge_t"]:
        d = tab[f"{kind}_diff_national_minus_seoul"]
        rho, _ = stats.spearmanr(tab[f"{kind}_OM서울"], tab[f"{kind}_OM전국가중"])
        rho_eq, _ = stats.spearmanr(tab[f"{kind}_OM서울"], tab[f"{kind}_OM전국동일"])
        summ[kind] = {
            "diff_mean": float(d.mean()), "diff_min": float(d.min()), "diff_max": float(d.max()),
            "spearman_seoul_vs_national": float(rho), "spearman_seoul_vs_equalweight": float(rho_eq),
            "order_OM서울": list(tab[f"{kind}_OM서울"].sort_values(ascending=False).index),
            "order_OM전국가중": list(tab[f"{kind}_OM전국가중"].sort_values(ascending=False).index),
            "order_identical": bool(list(tab[f"{kind}_OM서울"].sort_values(ascending=False).index)
                                    == list(tab[f"{kind}_OM전국가중"].sort_values(ascending=False).index)),
        }
    summ["kendall_W_onset_temperature_ranks"] = {k: round(v, 4) for k, v in Ws.items()}
    # 날짜 기준 Kendall W 는 기온과 무관 → 본 분석 값 그대로
    (OUT / "national_vs_seoul_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(tab.round(2).to_string()); print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
