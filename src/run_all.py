"""
전체 분석 재현 스크립트
=====================
실행:  .venv/bin/python -I src/run_all.py      (프로젝트 폴더에서, 약 2~3분)

입력  : data/processed/merged_naver.csv (+ 교차검증용 merged_google_weekly.csv, 온도 출처 비교용 data/raw)
출력  : results/summary.json, results/headline_numbers.md, results/tables/*.csv, figures/fig_*.png

순서
  0) 자동 점검(날짜 변환 등)  1) 온도 출처 비교  2) H1 검색 시작일·순서  3) H2 검색 급증 기온
  4) H3 선행/지연  5) 검증(holdout)  6) H4 충격 대 수준  7) MD 캘린더  8) 그림  9) 결과 점검·저장
각 단계의 자세한 설명은 src/analysis/ 안의 파일 맨 위 주석에 있다.
※ results/ANALYSIS_NOTES.md 와 results/REVIEW.md 는 사람이 쓰는 해설 문서라 이 스크립트가 덮어쓰지 않는다.
   거기에 인용하는 숫자는 모두 summary.json / tables 에서 가져온 것이다.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)                      # style.save 가 'figures/' 상대경로로 저장하므로 위치 고정
warnings.filterwarnings("ignore", category=FutureWarning)

import style  # noqa: E402
from analysis import common as C, checks, onset, threshold, leadlag, holdout, shock, mdcal, figures  # noqa: E402


def temperature_source() -> dict:
    """KMA ASOS 108(현재 사용) vs 이전 계열(Meteostat 관측 + 보정 Open-Meteo) 비교를 원자료에서 직접 계산."""
    kma = pd.concat([pd.read_csv(p, encoding="cp949", parse_dates=["일시"])
                     for p in sorted((ROOT / "data/raw/kma").glob("OBS_ASOS_DD_*.csv"))], ignore_index=True)
    kma = kma.rename(columns={"일시": "date", "평균기온(°C)": "kma"})[["date", "kma"]].drop_duplicates("date")
    met = pd.read_csv(ROOT / "data/raw/meteostat/47108_daily.csv.gz", header=None, parse_dates=[0],
                      names=["date", "tavg", "tmin", "tmax", "prcp", "snow", "wdir", "wspd", "wpgt", "pres", "tsun"])
    om = pd.read_csv(ROOT / "data/raw/temperature/openmeteo_seoul_daily.csv", parse_dates=["date"])
    c = kma.merge(met[["date", "tavg"]], on="date", how="left").merge(
        om[["date", "tavg"]], on="date", how="left", suffixes=("_station", "_om"))
    c = c[(c.date >= "2016-01-01") & (c.date <= "2026-11-30")]
    miss = c.tavg_station.isna()
    ov = c[~miss].dropna(subset=["tavg_om"])
    b, a = np.polyfit(ov.tavg_om, ov.tavg_station, 1)          # station = a + b × OpenMeteo
    prev = c.tavg_station.where(~miss, a + b * c.tavg_om)
    return {"current": "KMA ASOS 108 (전 기간)",
            "kma_vs_previous_station_days_mae_c": float((c.kma - prev)[~miss].abs().mean()),
            "kma_vs_previous_calibrated_days_mae_c": float((c.kma - prev)[miss].abs().mean()),
            "raw_openmeteo_bias_c": float((c.tavg_om - c.kma).mean()),
            "station_day_n": int((~miss).sum()), "calibrated_day_n": int(miss.sum())}


def verdicts(R: dict, ctx: dict) -> dict:
    """가설 판정. 규칙을 코드로 적어 두어 숫자가 바뀌면 판정도 자동으로 따라 바뀐다."""
    h1 = R["H1"]["onset30_dos"]
    v1 = ("채택" if h1["p_perm"] < 0.05 and h1["spearman_medianrank_vs_expected"] >= 0.8 else
          "부분채택" if h1["p_perm"] < 0.05 else "기각")
    h2 = R["H2"]
    # H2: (1) 꺾인선이 직선보다 나음(재표집 F, Holm) (2) 품목 간 급증 기온 차이(CI 안 겹치는 쌍이 절반 이상)
    v2 = ("채택" if h2["n_items_null_bootstrap_p_holm_lt_0_05"] >= 7 and h2["n_item_pairs_surge_ci_nonoverlap"] >= h2["n_item_pairs"] / 2
          else "부분채택" if h2["n_items_null_bootstrap_p_holm_lt_0_05"] >= 1 else "기각")
    pk = pd.DataFrame(R["H3"]["ccf_peaks"])
    lead = int((pk.strongest_negative_lag_days > 0).sum()); same = int((pk.strongest_negative_lag_days == 0).sum())
    lag_ = int((pk.strongest_negative_lag_days < 0).sum())
    pre_sig = sum(1 for r in R["H3"]["event_pre_post"] if r["pre_ci"][0] > 0)
    v3 = ("채택(선행)" if lead >= 5 else "기각(동시·후행 반응)" if lead == 0 and pre_sig == 0 else "부분채택")
    h4 = R["H4"]
    # H4: 주 근거 = 시기·직전 수준까지 보정한 '첫 한파 효과'(합동, 시즌 군집 CI) + 회귀의 충격항
    adj = h4["pooled_first_snap_adj_timing_prelevel"]["ci"][0] > 0
    pos = h4["n_items_cool3_positive_holm_lt_0_05"] + h4["n_items_first7_positive_holm_lt_0_05"]
    v4 = ("채택" if adj and pos >= 5 else "부분채택" if adj or pos >= 1 else "기각")
    return {"H1": v1, "H2": v2, "H3": v3, "H4": v4,
            "H3_counts": {"strongest_lag_search_first": lead, "same_day": same, "search_after": lag_,
                          "n_items_pre_event_rise_ci_above_0": pre_sig}}


def headline_md(R: dict, ctx: dict) -> str:
    md = ctx["md"]
    L = ["# 핵심 숫자 (run_all.py 자동 생성 — 손으로 고치지 말 것)", ""]
    L.append("## 품목별 2단계: 검색 시작 기온 → 검색 급증 기온")
    L.append("| 품목 | 검색 시작 기온 ℃ (중앙값, IQR) | 시작 날짜 (중앙값, 범위) | 검색 급증 기온 ℃ (95% CI) | 급증 날짜 (중앙값, 범위) |")
    L.append("|---|---|---|---|---|")
    for r in md.itertuples():
        L.append(f"| {r.품목} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
    h = R["holdout"]
    L += ["", "## 검색 시작일 예측 오차 (MAE, 일)", "| 규칙 | LOSO 10시즌 | 2024 | 2025 | 2024-25 |", "|---|---|---|---|---|"]
    for m, ko in holdout.MODEL_KO.items():
        L.append(f"| {ko} | {h['LOSO_MAE_days'][m]:.2f} | {h['test_by_season_MAE_days'][2024][m]:.2f} | "
                 f"{h['test_by_season_MAE_days'][2025][m]:.2f} | {h['test_2024_2025_MAE_days'][m]:.2f} |")
    for k, v in h["LOSO_pairwise_diff"].items():
        L.append(f"- LOSO MAE 차이 {k}: {v['mae_diff_days']:+.2f}일 (시즌 부트스트랩 95% CI {v['ci95_season_bootstrap'][0]:+.2f} ~ {v['ci95_season_bootstrap'][1]:+.2f})")
    a = h["anomaly_tests"]
    L.append(f"- 따뜻한 해 지연: 실제−달력 = {a['actual_minus_calendar_vs_anomaly']['slope_days_per_c']:.2f}일/℃ "
             f"(95% CI {a['actual_minus_calendar_vs_anomaly']['slope_ci_season_cluster'][0]:.2f}~{a['actual_minus_calendar_vs_anomaly']['slope_ci_season_cluster'][1]:.2f}, "
             f"n={a['actual_minus_calendar_vs_anomaly']['n']})")
    L.append(f"- 기온 규칙 이점 vs |편차|: 기울기 {a['temp_advantage_vs_abs_anomaly']['slope_days_per_c']:.2f}일/℃ "
             f"(95% CI {a['temp_advantage_vs_abs_anomaly']['slope_ci_season_cluster'][0]:.2f}~{a['temp_advantage_vs_abs_anomaly']['slope_ci_season_cluster'][1]:.2f})")
    rules = R["md_calendar"]["recommended_rule_by_item"]
    combined = ", ".join(item for item in md["품목"] if rules[item] == "combined")
    calendar = ", ".join(item for item in md["품목"] if rules[item] == "calendar")
    L.append(f"- MD 캘린더 권장 규칙 — 결합: {combined} / 달력 우선: {calendar}")
    L += ["", "## 가설 판정", *[f"- {k}: {v}" for k, v in R["verdicts"].items() if k.startswith("H") and "_" not in k]]
    return "\n".join(L) + "\n"


def main():
    t0 = time.time()
    checks.run_pre()
    style.setup()
    df = C.load_daily()
    ctx = {"df": df, "st": C.build_season_table(df, drop_spike=True),
           "st_spike": C.build_season_table(df, drop_spike=False)}
    R = {"meta": {"seed": C.SEED, "n_boot": C.N_BOOT, "seasons": C.SEASONS, "partial_season": C.HOLDOUT_PARTIAL,
                  "window": f"{C.WINDOW_START_MMDD}~{C.SEASON_END_MMDD}", "focus": f"{C.FOCUS_START_MMDD}~{C.SEASON_END_MMDD}",
                  "normalisation": "level = (가운데 7일 평균 − 여름 바닥)/(9/1 이후 시즌 최고 − 여름 바닥), 스파이크 날 제외",
                  "names": {"onset": C.NAME_ONSET, "surge": C.NAME_BREAK, "hinge_breakpoint": C.NAME_TAKEOFF}}}
    R["temperature_source"] = temperature_source(); print("온도 출처 비교 완료")
    R["H1"] = onset.run(ctx); print("H1 완료")
    R["H2"] = threshold.run(ctx); print("H2 완료")
    R["H3"] = leadlag.run(ctx); print("H3 완료")
    R["holdout"] = holdout.run(ctx); print("검증 완료")
    R["H4"] = shock.run(ctx); print("H4 완료")
    R["md_calendar"] = mdcal.run(ctx, R["holdout"]); print("MD 캘린더 완료")
    R["climate_variability"] = ctx["variability"].to_dict(orient="records")
    R["verdicts"] = verdicts(R, ctx)
    checks.run_post(ctx)
    figures.run(ctx, R); print("그림 완료")
    C.save_json(R, "summary.json")
    (C.RESULTS / "headline_numbers.md").write_text(headline_md(R, ctx), encoding="utf-8")
    print(f"끝 ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
