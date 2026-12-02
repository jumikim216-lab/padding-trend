"""
한계 5 (코트 동음이의어) 와 한계 4 (시즌 10개) 점검.
실행: .venv/bin/python -I src/robust/coat_and_loso.py   (프로젝트 최상위에서)

[코트] 본 분석의 스파이크 규칙(이동 중앙값의 10배)은 2021년 6월처럼 며칠 이어지는 폭증을 다 잡지 못한다.
  그래서 더 넓은 규칙으로 '튀는 날'을 다시 센다:
    그날 코트 지수 > 같은 해·같은 달 코트 지수 중앙값 × 3
  → 3~8월(비시즌)과 9~2월(시즌)로 나눠 개수를 세고,
  → 튀는 날을 모두 빈칸으로 지운 뒤 코트의 시즌별 시작일·시작 기온·급증 기온을 같은 함수로 다시 계산해 비교.
[LOSO] 10개 시즌 중 하나씩 빼고 9개 시즌으로 품목별 검색 시작 기온(중앙값)과 급증 기온(LOWESS)을 다시 계산
  → 10번 결과의 최소~최대 범위.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import common as C            # noqa: E402
from src.analysis import onset as O             # noqa: E402
from src.analysis import threshold as T         # noqa: E402

OUT = ROOT / "results" / "robust"
FACTOR = 3.0


def surge_of(st, item, seasons=None):
    d = T.rising_data(st, item, seasons)
    return T.lowess_summaries(*T.lowess_curve(d["t7"].values, d["level"].values))[1]


def coat_check(df, st, on):
    s = df["코트_idx"].astype(float)
    ym = s.index.to_period("M")
    month_med = s.groupby(ym).transform("median")
    odd = (s > FACTOR * month_med)
    off = odd & s.index.month.isin([3, 4, 5, 6, 7, 8])
    ins = odd & ~s.index.month.isin([3, 4, 5, 6, 7, 8])
    days = pd.DataFrame({"date": s.index[odd], "코트_idx": s[odd].round(2).values,
                         "month_median": month_med[odd].round(2).values,
                         "off_season_3to8": off[odd].values,
                         "flagged_by_main_rule": df.loc[odd, "코트_spike"].values})
    days.to_csv(OUT / "coat_odd_days.csv", index=False, encoding="utf-8-sig")

    df2 = df.copy()
    df2.loc[odd, "코트_idx"] = np.nan
    df2.loc[odd, "코트_spike"] = True        # item_series 가 빈칸 처리
    st2 = C.build_season_table(df2)
    on2 = O.onset_table(st2)
    a = on[(on.item == "코트") & on.season.isin(C.SEASONS)].set_index("season")
    b = on2[(on2.item == "코트") & on2.season.isin(C.SEASONS)].set_index("season")
    comp = pd.DataFrame({"onset_date_base": a.onset30_date, "onset_date_masked": b.onset30_date,
                         "onset_t7_base": a.onset30_t7.round(2), "onset_t7_masked": b.onset30_t7.round(2)})
    comp["date_changed"] = comp.onset_date_base != comp.onset_date_masked
    comp.to_csv(OUT / "coat_onset_masked_vs_base.csv", encoding="utf-8-sig")
    return {
        "rule": f"코트_idx > 같은 해·같은 달 중앙값 × {FACTOR}",
        "n_odd_days_total": int(odd.sum()),
        "n_odd_days_months_3to8": int(off.sum()),
        "n_odd_days_months_9to2": int(ins.sum()),
        "n_odd_days_in_season_window_7to12": int((odd & s.index.month.isin([7, 8, 9, 10, 11, 12])).sum()),
        "n_odd_days_in_focus_9to12": int((odd & s.index.month.isin([9, 10, 11, 12])).sum()),
        "n_main_rule_spike_days": int(df["코트_spike"].sum()),
        "odd_months": sorted({str(p) for p in ym[odd]}),
        "n_seasons_onset_date_changed": int(comp.date_changed.sum()),
        "onset_t7_median_base": float(a.onset30_t7.median()),
        "onset_t7_median_masked": float(b.onset30_t7.median()),
        "surge_t_base": surge_of(st, "코트"), "surge_t_masked": surge_of(st2, "코트"),
    }


def loso(st, on):
    full = on[on.season.isin(C.SEASONS)]
    rows = []
    for item in C.ITEMS:
        g = full[full.item == item]
        base_on, base_sg = float(g.onset30_t7.median()), surge_of(st, item)
        for drop in C.SEASONS:
            keep = [s for s in C.SEASONS if s != drop]
            rows.append({"item": item, "dropped_season": drop,
                         "onset_t7_median": float(g[g.season != drop].onset30_t7.median()),
                         "surge_t": surge_of(st, item, keep),
                         "onset_base": base_on, "surge_base": base_sg})
    r = pd.DataFrame(rows)
    r.round(2).to_csv(OUT / "loso_by_item_season.csv", index=False, encoding="utf-8-sig")
    s = r.groupby("item").agg(onset_base=("onset_base", "first"), onset_min=("onset_t7_median", "min"),
                              onset_max=("onset_t7_median", "max"), surge_base=("surge_base", "first"),
                              surge_min=("surge_t", "min"), surge_max=("surge_t", "max")).loc[C.ITEMS]
    s["onset_range"] = s.onset_max - s.onset_min
    s["surge_range"] = s.surge_max - s.surge_min
    # 매번 품목 순서(시작 기온 높은 순)가 유지되는가
    orders = {d: tuple(r[r.dropped_season == d].set_index("item").onset_t7_median
                       .sort_values(ascending=False).index) for d in C.SEASONS}
    base_order = tuple(s.onset_base.sort_values(ascending=False).index)
    s.round(2).to_csv(OUT / "loso_range_by_item.csv", encoding="utf-8-sig")
    return s, {"n_drops_onset_order_same_as_base": sum(o == base_order for o in orders.values()),
               "base_onset_order": list(base_order)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = C.load_daily()
    st = C.build_season_table(df)
    on = O.onset_table(st)
    coat = coat_check(df, st, on)
    s, order = loso(st, on)
    out = {"coat": coat, "loso": {"by_item": s.round(2).to_dict(orient="index"), **order}}
    (OUT / "coat_and_loso_summary.json").write_text(
        json.dumps(C._jsonable(out), ensure_ascii=False, indent=2))
    print(json.dumps(C._jsonable(coat), ensure_ascii=False, indent=1))
    print(s.round(2).to_string()); print(order)


if __name__ == "__main__":
    main()
