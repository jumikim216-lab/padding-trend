"""
MD 캘린더 — 상품기획(MD) 담당자가 바로 쓸 수 있는 품목별 출시·판촉 표
=====================================================================
품목마다 두 단계를 함께 보여 준다 (이 프로젝트의 핵심 통찰: '2단계 검색 반응')
  1단계  검색 시작 기온 (H1) : 여름 바닥에서 검색이 30% 올라오는 시점의 기온 → '관심이 생김'
  2단계  검색 급증 기온 (H2) : 1℃ 추워질 때 검색이 가장 빠르게 느는 기온 → '수요가 가장 빠르게 붙음'
  급증 날짜 = 각 시즌에서 시작일 이후 가운데 7일 평균기온이 처음 '급증 기온' 이하가 된 날.

품목별 LOSO에서 결합 규칙이 달력보다 정확할 때 기온 출시 신호를 권장한다.
기온 신호는 훈련 시즌의 평활 평균기온이 가장 높은 날 이후부터 확인한다.
지난 7일 평균기온이 표의 문턱 이하인 날이 3일 연속이면 셋째 날을 쓰고,
신호를 과거 시작일 범위 안으로 제한한다. 신호가 없으면 범위의 마지막 날을 쓴다.
근거 등급에는 오차 개선 폭과 급증 기온 신뢰구간 폭을 함께 반영한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as C, holdout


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


def recommended_rule(calendar_mae: float, combined_mae: float) -> str:
    return "combined" if combined_mae < calendar_mae else "calendar"


def selection_eval(df: pd.DataFrame, on: pd.DataFrame, outer_cv: pd.DataFrame) -> pd.DataFrame:
    """외부 시험 시즌을 제외하고 내부 LOSO로만 품목별 규칙을 선택한다."""
    temps = {year: holdout._season_temp(df, year) for year in C.SEASONS}
    folds = []
    for test in C.SEASONS:
        train = [year for year in C.SEASONS if year != test]
        inner_rows = []
        for validation in train:
            inner_train = [year for year in train if year != validation]
            inner_rows.extend(holdout.predict_fold(on, temps, inner_train, validation))
        inner = holdout.mae_table(pd.DataFrame(inner_rows)).drop(index="전체(평균)")
        inner["selected_rule"] = [recommended_rule(row.calendar, row.combined) for row in inner.itertuples()]
        inner = inner.rename(columns={"calendar": "inner_calendar_mae_days",
                                     "combined": "inner_combined_mae_days"})
        chosen = outer_cv[outer_cv.test_season == test].merge(
            inner[["selected_rule", "inner_calendar_mae_days", "inner_combined_mae_days"]].reset_index(),
            left_on=["item", "model"], right_on=["item", "selected_rule"],
        )
        folds.append(chosen)
    return pd.concat(folds, ignore_index=True)[[
        "test_season", "item", "selected_rule", "inner_calendar_mae_days",
        "inner_combined_mae_days", "predicted_date", "actual_date", "error_days", "abs_error_days",
    ]]


def run(ctx: dict, hold_out: dict) -> dict:
    st, on, h2, summ = ctx["st"], ctx["onsets"], ctx["h2"], ctx["h1_summary"].set_index("item")
    sd = surge_dates(st, on, h2)
    C.save_table(sd, "surge_dates_by_season")
    loso = hold_out["LOSO_MAE_by_item_days"]
    rules = {item: recommended_rule(m["calendar"], m["combined"]) for item, m in loso.items()}
    rows = []
    for item in C.ITEMS:
        s = summ.loc[item]
        g = on[(on.item == item) & on.season.isin(C.SEASONS)].dropna(subset=["onset30_dos"])
        thr = float(g.onset30_t7_trail.median())        # 기온 신호 문턱 (전 10시즌, trailing)
        lo, hi = int(g.onset30_dos.min()), int(g.onset30_dos.max())
        z = sd[sd.item == item].surge_dos.dropna()
        b = h2.loc[item]
        stock = C.dos_to_mmdd(lo - 14)
        if rules[item] == "combined":
            signal = f"{thr:.1f}℃ ({C.dos_to_mmdd(lo)}~{C.dos_to_mmdd(hi)})"
        else:
            signal = f"{s.onset_date_median} (달력 우선)"

        if b.surge_t >= s.onset_t7_median:
            promotion = f"시작과 구분 어려움: 약 {s.onset_t7_median:.0f}℃ ({s.onset_date_median} 전후)"
        else:
            promotion = f"{s.onset_t7_median:.1f} → {b.surge_t:.1f}℃"
            if len(z):
                promotion += f" ({s.onset_date_median}~{C.dos_to_mmdd(z.median())})"

        gain = loso[item]["calendar"] - loso[item]["combined"]
        ci_width = round(b.surge_ci_hi, 4) - round(b.surge_ci_lo, 4)
        if gain < 0 or ci_width > 8:
            strength = "약"
        elif gain >= 1 and ci_width <= 5:
            strength = "강"
        else:
            strength = "중"
        rows.append({
            "품목": item,
            "검색 시작 기온(중앙값, IQR) ℃": f"{s.onset_t7_median:.1f} ({s.onset_t7_q1:.1f}~{s.onset_t7_q3:.1f})",
            "시작 날짜(중앙값, 범위)": f"{s.onset_date_median} ({s.onset_date_min}~{s.onset_date_max})",
            "검색 급증 기온(95% CI) ℃": f"{b.surge_t:.1f} ({b.surge_ci_lo:.1f}~{b.surge_ci_hi:.1f})",
            "급증 날짜(중앙값, 범위)": (f"{C.dos_to_mmdd(z.median())} ({C.dos_to_mmdd(z.min())}~{C.dos_to_mmdd(z.max())})"
                                 if len(z) else "시즌 내 미도달"),
            "재고 입고 완료": stock,
            "권장 출시 신호": signal,
            "권장 프로모션 구간": promotion,
            "근거": strength,
            "LOSO 오차": (f"달력 {loso[item]['calendar']:.1f}, 기온 {loso[item]['temperature']:.1f}, "
                         f"결합 {loso[item]['combined']:.1f} (일); 시즌 {int(s.n_seasons)}개"),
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
    evaluation = selection_eval(ctx["df"], on, ctx["holdout_cv"])
    C.save_table(evaluation.round(4), "md_calendar_selection_eval")
    return {"recommended_rule": "per_item", "recommended_rule_by_item": rules,
            "n_items_onset_temp_above_surge_temp": int((md.onset_t7_median > md.surge_t).sum())}
