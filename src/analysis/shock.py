"""
H4 (충격 대 수준) : '기온이 몇 도냐'보다 '갑자기 얼마나 떨어졌냐(첫 한파)'가 더 중요한가?
=====================================================================
(i) 회귀 (품목별, 여름 바닥 ~ 시즌 최고점 = 상승 구간, 2016~2025)
     level = a + 꺾인선(기온 수준; T* 는 H2 의 바닥 이탈 기온으로 고정)
               + c·(3일 냉각량) + d·(첫 하회 7일 표시)
       3일 냉각량  = (그 전 3일 평균기온) − (최근 3일 평균기온)   [℃, 클수록 급격한 냉각]
       첫 하회 7일 = 그 시즌 처음으로 '지난 7일 평균기온'이 그 품목의 검색 시작 기온(10시즌 중앙값)
                     이하가 된 날부터 7일간 = 1  ('처음으로 그만큼 추워졌다'는 충격)
     표준오차: Newey-West HAC (maxlags = 7). 하루하루 오차가 서로 붙어 있는(자기상관) 자료라
     보통 표준오차는 너무 작게 나온다 → HAC 로 보정.
     기온 수준만 넣은 모델과의 R² 차이(ΔR²)로 '충격'이 추가로 설명하는 몫을 본다.
(ii) 첫 한파 vs 같은 크기의 나중 한파
     H3 의 한파 사건마다 반응 = (0~+3일 평균 level_daily) − (−3~−1일 평균).
     반응 ~ 하강 폭 + 첫 한파 여부  (시즌 단위 군집 표준오차) → '같은 하강 폭이면 첫 한파가 더 큰가'.
     주의(교란): 첫 한파는 보통 9~10월(검색이 오르는 중), 나중 한파는 11~12월(간절기 품목은 이미
     정점 후 감소 중)에 온다. 그래서 '시기'(9/1 기준 일수)와 '사건 직전 검색 수준'을 함께 넣은
     보정 모델을 주 결과로 쓴다.
     품목별 + 전 품목 합동(품목 고정효과) 두 가지. 품목별 p 는 Holm 보정도 함께.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import common as C


def regression_frame(st: pd.DataFrame, df: pd.DataFrame, item: str, bp: float, t_first: float) -> pd.DataFrame:
    m3 = df["tavg"].rolling(3).mean()
    cool3 = (m3.shift(3) - m3)                             # +면 냉각
    parts = []
    for y in C.SEASONS:
        g = st[(st.item == item) & (st.season == y)].set_index("date").sort_index()
        below = (g["t7_trail"] <= t_first) & (g.index >= g["trough_date"].iloc[0])
        first = below.idxmax() if below.any() else None
        g["first7"] = 0
        if first is not None:
            g.loc[first:first + pd.Timedelta(days=6), "first7"] = 1
        g["cool3"] = cool3.reindex(g.index)
        g = g[g["rising"]]
        parts.append(g)
    z = pd.concat(parts).dropna(subset=["level", "t7", "cool3"])
    z["hinge"] = np.maximum(0, bp - z["t7"])
    return z


def run(ctx: dict) -> dict:
    st, df, h2, ev = ctx["st"], ctx["df"], ctx["h2"], ctx["events"]
    reg, snaps = [], []
    for item in C.ITEMS:
        bp = float(h2.loc[item, "breakpoint"])
        t_first = float(ctx["h1_summary"].set_index("item").loc[item, "onset_t7_median"])
        z = regression_frame(st, df, item, bp, t_first)
        X0 = sm.add_constant(z[["t7", "hinge"]])
        X1 = sm.add_constant(z[["t7", "hinge", "cool3", "first7"]])
        f0 = sm.OLS(z["level"], X0).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
        f1 = sm.OLS(z["level"], X1).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
        ci = f1.conf_int()
        reg.append({"item": item, "n_days": int(len(z)), "takeoff_bp_fixed_c": bp, "first_cross_temp_c": t_first,
                    "r2_level_only": f0.rsquared, "r2_level_plus_shock": f1.rsquared,
                    "delta_r2": f1.rsquared - f0.rsquared,
                    "coef_cool3_per_c": f1.params["cool3"], "cool3_ci_lo": ci.loc["cool3", 0],
                    "cool3_ci_hi": ci.loc["cool3", 1], "cool3_p_hac": f1.pvalues["cool3"],
                    "coef_first7": f1.params["first7"], "first7_ci_lo": ci.loc["first7", 0],
                    "first7_ci_hi": ci.loc["first7", 1], "first7_p_hac": f1.pvalues["first7"]})
        # (ii) 사건 반응
        for e in ev.itertuples():
            g = st[(st.item == item) & (st.season == e.season)].set_index("date")["level_daily"]
            i = g.index.get_loc(e.date)
            post = np.nanmean(g.iloc[i:i + 4].values)
            prev = np.nanmean(g.iloc[i - 3:i].values)
            snaps.append({"item": item, "season": e.season, "date": e.date, "drop_c": e.drop_c,
                          "dos": C.date_to_dos(e.date), "pre_level": prev,
                          "first_snap": int(e.snap_no == 1), "response": post - prev})
    reg = pd.DataFrame(reg)
    reg["cool3_p_holm"] = C.holm(reg["cool3_p_hac"])
    reg["first7_p_holm"] = C.holm(reg["first7_p_hac"])
    snaps = pd.DataFrame(snaps).dropna()
    C.save_table(snaps.round({"drop_c": 3, "response": 4}), "h4_snap_responses")

    rows = []
    for item, g in snaps.groupby("item", sort=False):
        f = sm.OLS(g["response"], sm.add_constant(g[["drop_c", "first_snap"]])).fit(
            cov_type="cluster", cov_kwds={"groups": g["season"]})
        fa = sm.OLS(g["response"], sm.add_constant(g[["drop_c", "first_snap", "dos", "pre_level"]])).fit(
            cov_type="cluster", cov_kwds={"groups": g["season"]})
        ci = f.conf_int().loc["first_snap"]; cia = fa.conf_int().loc["first_snap"]
        rows.append({"item": item, "first_snap_effect": f.params["first_snap"], "first_ci_lo": ci[0],
                     "first_ci_hi": ci[1], "first_p_cluster": f.pvalues["first_snap"],
                     "first_effect_adj_timing": fa.params["first_snap"], "first_adj_ci_lo": cia[0],
                     "first_adj_ci_hi": cia[1], "first_adj_p_cluster": fa.pvalues["first_snap"],
                     "drop_coef_per_c": f.params["drop_c"], "n_events": int(len(g)),
                     "n_first": int(g.first_snap.sum())})
    fs = pd.DataFrame(rows)
    fs["first_p_holm"] = C.holm(fs["first_p_cluster"])
    fs["first_adj_p_holm"] = C.holm(fs["first_adj_p_cluster"])
    h4 = reg.merge(fs, on="item")
    C.save_table(h4.round(4), "shock_vs_level")
    # 합동 모델 (품목 고정효과)
    Xp = pd.get_dummies(snaps["item"], dtype=float)
    Xp["drop_c"] = snaps["drop_c"]; Xp["first_snap"] = snaps["first_snap"]
    fp = sm.OLS(snaps["response"], Xp).fit(cov_type="cluster", cov_kwds={"groups": snaps["season"]})
    # 시기·직전 수준 보정 (품목마다 시기 효과가 다르므로 품목×시기 상호작용)
    Xa = Xp.copy()
    for it in C.ITEMS:
        Xa[f"dos_{it}"] = Xp[it] * snaps["dos"]
        Xa[f"pre_{it}"] = Xp[it] * snaps["pre_level"]
    fa = sm.OLS(snaps["response"], Xa).fit(cov_type="cluster", cov_kwds={"groups": snaps["season"]})
    # 크기 맞춘 비교: 첫 한파와 하강 폭이 ±1℃ 이내인 나중 한파
    matched = []
    for item, g in snaps.groupby("item"):
        for r in g[g.first_snap == 1].itertuples():
            later = g[(g.first_snap == 0) & ((g.drop_c - r.drop_c).abs() <= 1)]
            if len(later):
                matched.append(r.response - later.response.mean())
    matched = np.array(matched)
    rng = np.random.default_rng(C.SEED)
    bm = [np.mean(matched[rng.integers(0, len(matched), len(matched))]) for _ in range(C.N_BOOT)]
    out = {
        "regression": "level ~ 기온 꺾인선(T* 고정) + 3일 냉각량 + 첫 하회 7일, HAC maxlags=7",
        # 가설 방향(급격한 냉각·첫 하회 → 검색 증가 = 양수)인 것만 '지지'로 센다
        "n_items_cool3_ci_excludes_0": int(((h4.cool3_ci_lo > 0) | (h4.cool3_ci_hi < 0)).sum()),
        "n_items_cool3_positive_holm_lt_0_05": int(((h4.cool3_p_holm < 0.05) & (h4.coef_cool3_per_c > 0)).sum()),
        "n_items_cool3_negative_holm_lt_0_05": int(((h4.cool3_p_holm < 0.05) & (h4.coef_cool3_per_c < 0)).sum()),
        "n_items_first7_positive_holm_lt_0_05": int(((h4.first7_p_holm < 0.05) & (h4.coef_first7 > 0)).sum()),
        "n_items_first7_negative_holm_lt_0_05": int(((h4.first7_p_holm < 0.05) & (h4.coef_first7 < 0)).sum()),
        "median_delta_r2": float(h4.delta_r2.median()),
        "median_r2_level_only": float(h4.r2_level_only.median()),
        "n_items_first_snap_positive_holm_lt_0_05": int(((h4.first_p_holm < 0.05) & (h4.first_snap_effect > 0)).sum()),
        "n_items_first_snap_adj_positive_holm_lt_0_05": int(((h4.first_adj_p_holm < 0.05) & (h4.first_effect_adj_timing > 0)).sum()),
        "pooled_first_snap_adj_timing_prelevel": {"effect": float(fa.params["first_snap"]),
                                                  "ci": [float(v) for v in fa.conf_int().loc["first_snap"]],
                                                  "p_cluster": float(fa.pvalues["first_snap"])},
        "pooled_first_snap": {"effect": float(fp.params["first_snap"]),
                              "ci": [float(v) for v in fp.conf_int().loc["first_snap"]],
                              "p_cluster": float(fp.pvalues["first_snap"]),
                              "drop_coef_per_c": float(fp.params["drop_c"]),
                              "n_responses": int(len(snaps)), "n_events": int(snaps[["season", "date"]].drop_duplicates().shape[0])},
        "matched_first_minus_later_pm1C": {"mean": float(matched.mean()),
                                           "ci": [float(v) for v in np.percentile(bm, [2.5, 97.5])],
                                           "n_pairs": int(len(matched))},
        "per_item": h4.to_dict(orient="records"),
    }
    ctx["h4"] = h4
    return out
