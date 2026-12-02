"""
MD 캘린더 — 상품기획(MD) 담당자가 바로 쓸 수 있는 품목별 출시·판촉 표
=====================================================================
품목마다 두 단계를 함께 보여 준다 (이 프로젝트의 핵심 통찰: '2단계 검색 반응')
  1단계  검색 시작 기온 (H1) : 여름 바닥에서 검색이 30% 올라오는 시점의 기온 → '관심이 생김'
  2단계  검색 급증 기온 (H2) : 1℃ 추워질 때 검색이 가장 빠르게 느는 기온 → '수요가 가장 빠르게 붙음'
  급증 날짜 = 각 시즌에서 시작일 이후 가운데 7일 평균기온이 처음 '급증 기온' 이하가 된 날.

권장 규칙은 검증(holdout) 결과로 자동으로 정한다(숫자를 손으로 넣지 않는다).
  - LOSO MAE 가 최저인 규칙과 1일 이내인 규칙들 = '사실상 동률'
  - 결합 규칙(달력 창 + 기온 신호)이 동률 안에 있고, 동시에
    '따뜻한 해에는 시작이 늦어진다'(실제−달력 vs 기온 편차, 시즌 군집 p<0.05)가 확인되면
    → 결합 규칙을 권장. 아니면 달력 규칙만 권장.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as C


def surge_dates(st: pd.DataFrame, on: pd.DataFrame, h2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in C.ITEMS:
        bp = float(h2.loc[item, "surge_t"])
        for y in C.SEASONS:
            o = on[(on.season == y) & (on.item == item)]
            if o.empty or not np.isfinite(o.onset30_dos.iloc[0]):
                continue
            g = st[(st.item == item) & (st.season == y) & (st.dos >= o.onset30_dos.iloc[0])]
            hit = g[g.t7 <= bp]
            rows.append({"item": item, "season": y,
                         "surge_dos": float(hit.dos.iloc[0]) if len(hit) else np.nan,
                         "onset_dos": float(o.onset30_dos.iloc[0])})
    return pd.DataFrame(rows)


def run(ctx: dict, hold_out: dict) -> dict:
    st, on, h2, summ = ctx["st"], ctx["onsets"], ctx["h2"], ctx["h1_summary"].set_index("item")
    cv = ctx["holdout_cv"]
    sd = surge_dates(st, on, h2)
    C.save_table(sd, "surge_dates_by_season")
    loso = hold_out["LOSO_MAE_by_item_days"]
    tied = hold_out["LOSO_tied_within_1day"]
    warm_delay = hold_out["anomaly_tests"]["actual_minus_calendar_vs_anomaly"]
    use_combined = ("combined" in tied) and warm_delay["p_season_cluster"] < 0.05
    rule = "combined" if use_combined else "calendar"
    rows = []
    for item in C.ITEMS:
        s = summ.loc[item]
        g = on[(on.item == item) & on.season.isin(C.SEASONS)].dropna(subset=["onset30_dos"])
        thr = float(g.onset30_t7_trail.median())        # 기온 신호 문턱 (전 10시즌, trailing)
        lo, hi = int(g.onset30_dos.min()), int(g.onset30_dos.max())
        z = sd[sd.item == item].surge_dos.dropna()
        b = h2.loc[item]
        stock = C.dos_to_mmdd(lo - 14)
        if use_combined:
            signal = (f"재고 입고 {stock}까지(가장 이른 시작일 2주 전) → 판촉 개시: 지난 7일 평균기온 ≤ {thr:.1f}℃ 가 3일 연속인 날 "
                      f"(단 {C.dos_to_mmdd(lo)}~{C.dos_to_mmdd(hi)} 안에서; 그 전에 오면 {C.dos_to_mmdd(lo)}, 끝까지 없으면 {C.dos_to_mmdd(hi)})")
        else:
            signal = f"재고 입고 {stock}까지 → 판촉 개시 {C.dos_to_mmdd(s.onset_dos_median)}(시작일 중앙값)"
        rows.append({
            "품목": item,
            "검색 시작 기온(중앙값, IQR) ℃": f"{s.onset_t7_median:.1f} ({s.onset_t7_q1:.1f}~{s.onset_t7_q3:.1f})",
            "시작 날짜(중앙값, 범위)": f"{s.onset_date_median} ({s.onset_date_min}~{s.onset_date_max})",
            "검색 급증 기온(95% CI) ℃": f"{b.surge_t:.1f} ({b.surge_ci_lo:.1f}~{b.surge_ci_hi:.1f})",
            "급증 날짜(중앙값, 범위)": (f"{C.dos_to_mmdd(z.median())} ({C.dos_to_mmdd(z.min())}~{C.dos_to_mmdd(z.max())})"
                                 if len(z) else "시즌 내 미도달"),
            "권장 출시 신호": signal,
            "권장 프로모션 구간": (f"기온 {s.onset_t7_median:.1f}℃ → {b.surge_t:.1f}℃ 구간 "
                             f"(대략 {s.onset_date_median} ~ {C.dos_to_mmdd(z.median()) if len(z) else '12-31'}), 급증 기온 이후 최고점 {s.peak_date_median}"),
            "근거": (f"LOSO 시작일 오차(일): 달력 {loso[item]['calendar']:.1f}, 기온 {loso[item]['temperature']:.1f}, "
                   f"결합 {loso[item]['combined']:.1f}; 시즌 {int(s.n_seasons)}개"),
            # 숫자 열 (그림·검증용)
            "onset_t7_median": s.onset_t7_median, "onset_t7_q1": s.onset_t7_q1, "onset_t7_q3": s.onset_t7_q3,
            "onset_dos_median": s.onset_dos_median, "onset_dos_min": s.onset_dos_min, "onset_dos_max": s.onset_dos_max,
            "surge_t": b.surge_t, "surge_ci_lo": b.surge_ci_lo, "surge_ci_hi": b.surge_ci_hi,
            "takeoff_bp": b.breakpoint, "takeoff_ci_lo": b.bp_ci_lo, "takeoff_ci_hi": b.bp_ci_hi,
            "surge_dos_median": float(z.median()) if len(z) else np.nan,
            "signal_threshold_trailing_c": thr,
        })
    md = pd.DataFrame(rows).sort_values("onset_dos_median").reset_index(drop=True)
    C.save_table(md.round(3), "md_calendar")
    # item_onset_table.csv : 보고서 본문 '아우터 사다리' 표
    C.save_table(md[["품목", "검색 시작 기온(중앙값, IQR) ℃", "시작 날짜(중앙값, 범위)",
                     "검색 급증 기온(95% CI) ℃", "급증 날짜(중앙값, 범위)"]], "item_onset_table")
    ctx["md"] = md
    return {"recommended_rule": rule, "reason": {"LOSO_tied_within_1day": tied,
                                                  "warm_autumn_delay_p_cluster": warm_delay["p_season_cluster"]},
            "n_items_onset_temp_above_surge_temp": int((md.onset_t7_median > md.surge_t).sum())}
