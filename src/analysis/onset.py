"""
H1 (검색 순서) : 추워질수록 품목들이 '일정한 순서'로 검색되기 시작하는가?
=====================================================================
방법
  1) 검색 시작일(onset) 정의 — 9개 품목 모두 같은 정의:
       level = (7일 평균 검색 − 여름 바닥) / (시즌 최고 − 여름 바닥)
       여름 바닥 날짜 이후, level 이 처음으로 30% 이상이 되고 그 뒤 7일 연속 30% 이상인 첫날.
     (50% 기준도 민감도로 함께 계산)
  2) 그날의 7일 평균 기온 = '검색 시작 기온'.
       가운데 7일 평균(t7)을 대표값으로, 지난 7일 평균(t7_trail)은 예측(holdout)용으로 따로 저장.
  3) 왼쪽 잘림(censoring) 점검: 창 첫날(7/1)에 이미 level ≥ 30% 이면
     '진짜 시작일은 창보다 앞'이므로 censored=True 로 표시하고 순위 분석에서 빼지 않되 따로 보고.
  4) 시즌마다 9개 품목의 시작일 순위를 매기고(1 = 가장 먼저),
     10개 시즌의 순위가 얼마나 일치하는지 Kendall의 W(동순위 보정)와 Friedman 검정으로 잰다.
       W = 0 : 해마다 순서가 제멋대로,  W = 1 : 해마다 순서가 완전히 같음.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import common as C


def find_onset(level: np.ndarray, start: int, thr: float, hold: int = C.ONSET_HOLD):
    """level 배열에서 start 위치 이후, thr 이상을 hold 일 연속 유지하는 구간의 첫 위치."""
    above = np.nan_to_num(level, nan=-1.0) >= thr
    for i in range(start, len(above) - hold + 1):
        if above[i:i + hold].all():
            return i
    return None


def onset_table(st: pd.DataFrame, thresholds=(C.ONSET_PCT, C.ONSET_PCT_ALT)) -> pd.DataFrame:
    """시즌 × 품목마다 검색 시작일·시작 기온·최고점 정보를 계산한 표."""
    rows = []
    for (season, item), g in st.groupby(["season", "item"]):
        g = g.sort_values("date").reset_index(drop=True)
        lv = g["level"].values
        i_trough = int(np.where(g["date"] == g["trough_date"].iloc[0])[0][0])
        ip = int(np.where(g["date"] == g["peak_date"].iloc[0])[0][0])
        first_valid = int(np.argmax(np.isfinite(lv)))
        r = {"season": season, "item": item,
             "trough_date": g.loc[i_trough, "date"].strftime("%Y-%m-%d"),
             "peak_date": g.loc[ip, "date"].strftime("%Y-%m-%d"), "peak_dos": int(g.loc[ip, "dos"]),
             "peak_t7": float(g.loc[ip, "t7"]),
             "trough_over_peak": float(g["trough_value"].iloc[0] / g["peak_value"].iloc[0]),
             "peak_confirmed": bool(g["peak_confirmed"].iloc[0])}
        for thr in thresholds:
            tag = f"{int(thr * 100)}"
            i = find_onset(lv, i_trough, thr)
            # 왼쪽 잘림 점검 두 가지: (1) 창 첫날부터 이미 기준 이상, (2) 시작일이 창 첫날부터 14일 이내
            censored = bool(lv[first_valid] >= thr) or (i is not None and i - first_valid < 14)
            if i is None:
                r.update({f"onset{tag}_date": None, f"onset{tag}_dos": np.nan,
                          f"onset{tag}_t7": np.nan, f"onset{tag}_t7_trail": np.nan})
            else:
                r.update({f"onset{tag}_date": g.loc[i, "date"].strftime("%Y-%m-%d"),
                          f"onset{tag}_dos": int(g.loc[i, "dos"]),
                          f"onset{tag}_t7": float(g.loc[i, "t7"]),
                          f"onset{tag}_t7_trail": float(g.loc[i, "t7_trail"])})
            r[f"onset{tag}_censored"] = censored
        rows.append(r)
    return pd.DataFrame(rows)


def kendall_w(rank_matrix: np.ndarray) -> dict:
    """Kendall의 일치도 계수 W (동순위 보정 포함).
    rank_matrix: 행 = 시즌(평가자 m명), 열 = 품목(대상 n개), 값 = 순위.
    p-값: 카이제곱 근사 χ² = m(n−1)W, 자유도 n−1 (= Friedman 검정과 같은 값).
    """
    R = np.asarray(rank_matrix, float)
    m, n = R.shape
    Rj = R.sum(0)
    S = ((Rj - Rj.mean()) ** 2).sum()
    Tsum = 0.0
    for row in R:                              # 같은 날 시작한 품목(동순위) 보정
        _, counts = np.unique(row, return_counts=True)
        Tsum += (counts ** 3 - counts).sum()
    W = 12 * S / (m ** 2 * (n ** 3 - n) - m * Tsum)
    chi2 = m * (n - 1) * W
    return {"W": float(W), "chi2": float(chi2), "df": n - 1, "p_chi2": float(stats.chi2.sf(chi2, n - 1)),
            "m_seasons": m, "n_items": n}


def kendall_w_perm(rank_matrix, n_perm=5000, seed=C.SEED) -> float:
    """순열 검정 p-값: 시즌마다 순위를 무작위로 섞었을 때 W 가 이만큼 클 확률.
    시즌 수(10)가 적어 카이제곱 근사가 부정확할 수 있어 함께 보고한다."""
    rng = np.random.default_rng(seed)
    R = np.asarray(rank_matrix, float)
    w0 = kendall_w(R)["W"]
    cnt = sum(kendall_w(np.array([rng.permutation(row) for row in R]))["W"] >= w0 - 1e-12
              for _ in range(n_perm))
    return (cnt + 1) / (n_perm + 1)


def order_analysis(on: pd.DataFrame, col: str) -> tuple[dict, pd.DataFrame]:
    """시작일(col)로 시즌별 순위를 매기고 W, Friedman, 중앙 순위, 예상 순서와의 상관을 계산."""
    piv = on[on.season.isin(C.SEASONS)].pivot(index="season", columns="item", values=col)[C.ITEMS]
    piv = piv.dropna(axis=0, how="any")        # 한 품목이라도 시작일이 없는 시즌은 제외
    ranks = piv.rank(axis=1, method="average")
    kw = kendall_w(ranks.values)
    fr = stats.friedmanchisquare(*[piv[i].values for i in C.ITEMS])
    kw["friedman_chi2_scipy"] = float(fr.statistic)
    kw["friedman_p_scipy"] = float(fr.pvalue)
    # 자체 계산 W 와 scipy Friedman 이 일치하는지 확인 (W = χ²/(m(n−1)))
    assert abs(kw["chi2"] - fr.statistic) < 1e-6, "Kendall W 와 Friedman 통계량이 불일치"
    kw["p_perm"] = kendall_w_perm(ranks.values)
    med_rank = ranks.median().sort_values()
    exp = pd.Series(C.EXPECTED_GROUP)[med_rank.index]
    rho, p_rho = stats.spearmanr(med_rank.values, exp.values)
    per_season = np.array([stats.spearmanr(row.values, pd.Series(C.EXPECTED_GROUP)[row.index].values)[0]
                           for _, row in ranks.iterrows()])
    kw.update({"median_rank": med_rank.to_dict(), "mean_rank": ranks.mean().to_dict(),
               "spearman_medianrank_vs_expected": float(rho), "p_spearman": float(p_rho),
               "per_season_rho_mean": float(per_season.mean()),
               "n_seasons_rho_positive": int((per_season > 0).sum()),
               "seasons_used": [int(s) for s in ranks.index]})
    return kw, ranks


def item_summary(on: pd.DataFrame) -> pd.DataFrame:
    """품목별 요약: 검색 시작 기온(중앙값·IQR), 시작 날짜(중앙값·범위). 날짜는 반드시 dos 로 계산."""
    full = on[on.season.isin(C.SEASONS)]
    rows = []
    for item in C.ITEMS:
        g = full[full.item == item]
        v = g["onset30_dos"].dropna()
        t = g["onset30_t7"].dropna()
        r = {"item": item, "n_seasons": int(len(v)),
             "onset_t7_median": float(t.median()), "onset_t7_q1": float(t.quantile(.25)),
             "onset_t7_q3": float(t.quantile(.75)), "onset_t7_sd": float(t.std(ddof=1)),
             "onset_t7_trail_median": float(g["onset30_t7_trail"].median()),
             "onset_dos_median": float(v.median()), "onset_dos_min": float(v.min()),
             "onset_dos_max": float(v.max()), "onset_dos_q1": float(v.quantile(.25)),
             "onset_dos_q3": float(v.quantile(.75)), "onset_dos_sd": float(v.std(ddof=1)),
             "onset50_t7_median": float(g["onset50_t7"].median()),
             "onset50_dos_median": float(g["onset50_dos"].median()),
             "peak_dos_median": float(g["peak_dos"].median()), "peak_t7_median": float(g["peak_t7"].median()),
             "n_censored_onset30": int(g["onset30_censored"].sum()),
             "trough_over_peak_median": float(g["trough_over_peak"].median())}
        for k in ["median", "min", "max", "q1", "q3"]:
            r[f"onset_date_{k}"] = C.dos_to_mmdd(r[f"onset_dos_{k}"])
        r["onset50_date_median"] = C.dos_to_mmdd(r["onset50_dos_median"])
        r["peak_date_median"] = C.dos_to_mmdd(r["peak_dos_median"])
        rows.append(r)
    return pd.DataFrame(rows).sort_values("onset_dos_median").reset_index(drop=True)


def run(ctx: dict) -> dict:
    st, st_spk = ctx["st"], ctx["st_spike"]
    on = onset_table(st)
    ctx["onsets"] = on
    C.save_table(on, "onsets_by_season")

    out = {"definition": ("검색 시작일 = 여름 바닥 이후, (7일 평균 − 여름 바닥)/(시즌 최고 − 여름 바닥) 이 "
                          "30% 이상을 7일 연속 유지하는 첫날. 창 7/1~12/31, 최고점은 9/1 이후 최대값."),
           "window": f"{C.WINDOW_START_MMDD} ~ {C.SEASON_END_MMDD}"}
    for col in ["onset30_dos", "onset50_dos", "peak_dos"]:
        res, ranks = order_analysis(on, col)
        out[col] = res
        ranks.to_csv(C.TABLES / f"h1_ranks_{col}.csv", encoding="utf-8-sig")

    # 이상치(스파이크) 포함 민감도
    on_spk = onset_table(st_spk)
    ctx["onsets_spike"] = on_spk
    res_spk, _ = order_analysis(on_spk, "onset30_dos")
    out["sensitivity_spike_included_onset30"] = {k: res_spk[k] for k in ["W", "p_chi2", "median_rank"]}
    a = on[(on.season == 2016) & (on.item == "패딩")].iloc[0]
    b = on_spk[(on_spk.season == 2016) & (on_spk.item == "패딩")].iloc[0]
    out["spike_sensitivity_2016_padding"] = {
        "spike_excluded": {"onset30": a.onset30_date, "onset30_t7": a.onset30_t7, "peak": a.peak_date},
        "spike_included": {"onset30": b.onset30_date, "onset30_t7": b.onset30_t7, "peak": b.peak_date}}

    summ = item_summary(on)
    ctx["h1_summary"] = summ
    C.save_table(summ.round(3), "h1_item_summary")
    out["item_order_by_median_onset30"] = list(summ["item"])
    out["censoring"] = {
        "n_censored_item_seasons_onset30": int(on[on.season.isin(C.SEASONS)]["onset30_censored"].sum()),
        "by_item": {r.item: int(r.n_censored_onset30) for r in summ.itertuples()},
        "n_onset_on_window_first_day": int((on["onset30_dos"] == C.date_to_dos("2021-" + C.WINDOW_START_MMDD)).sum()),
    }
    # 2026 부분 시즌 시작일 (최고점 확정 여부와 함께)
    out["season_2026_onsets"] = {r.item: {"onset30_date": r.onset30_date, "peak_confirmed": r.peak_confirmed}
                                 for r in on[on.season == C.HOLDOUT_PARTIAL].itertuples()}
    return out
