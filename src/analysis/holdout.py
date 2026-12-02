"""
검증(holdout) — '달력으로 계획할까, 기온으로 계획할까?'
=====================================================================
목표: 과거 시즌만 보고 새 시즌의 '검색 시작일'(H1 정의, 30%)을 맞힐 수 있는가?
비교하는 4가지 예측 규칙 (모두 '그날까지 알 수 있는 정보'만 사용 = 미래 정보 누출 없음)
  (1) 기온 규칙(temperature)
        문턱 = 훈련 시즌들의 '시작일 당일 지난 7일 평균기온(trailing)' 중앙값.
        예측 = 지난 7일 평균기온이 문턱 이하인 날이 3일 연속 이어진 '3일째 날'
               (3일째가 되어야 조건을 확인할 수 있으므로 그날을 예측일로 한다).
        단, 여름에는 기온이 아직 오르는 중이라 장마철 서늘한 날에 잘못 울릴 수 있다.
        그래서 훈련 시즌 평균으로 본 '가장 더운 날'(기후적 최고기온일) 이후부터만 본다.
  (2) 달력 규칙(calendar)
        예측 = 훈련 시즌 시작일(9/1 기준 일수)의 중앙값.
  (3) 회귀 혼합(hybrid)
        시작일 = 품목별 절편 + β × (초가을 기온 편차). β 는 훈련 시즌 전 품목을 모아 추정.
        기온 편차 창 = 그 품목의 '훈련 중 가장 이른 시작일' 직전 30일 → 예측 시점에 이미 알 수 있음.
  (4) 결합 규칙(combined: 달력 창 + 기온 신호)
        기온 규칙 날짜를 훈련 시즌의 [가장 이른 시작일, 가장 늦은 시작일] 창 안으로 자른다.
        (창 시작 전에 신호가 오면 창 시작일, 창 끝까지 신호가 없으면 창 끝날)
평가: 오차(일) = 예측 − 실제. MAE = |오차| 평균.
  - 고정 검증: 2016~2023 훈련 → 2024, 2025 시험 (+2026 부분 시즌: 최고점이 확정된 품목만)
  - 시즌 하나씩 빼기 교차검증(LOSO): 10개 시즌 각각을 시험으로, 나머지 9개로 훈련 (90개 예측)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import common as C

MODELS = ["temperature", "calendar", "hybrid", "combined"]
MODEL_KO = {"temperature": "기온 규칙", "calendar": "달력 규칙", "hybrid": "회귀 혼합", "combined": "결합(달력 창+기온 신호)"}
TIE_DAYS = 1.0     # MAE 차이가 1일 미만이면 '사실상 같다'고 본다
CONFIRM = 3        # 기온 조건 연속 일수


def _season_temp(df: pd.DataFrame, y: int) -> pd.DataFrame:
    """시즌 y 의 7/1~12/31 일별 기온표 (dos 포함)."""
    a, b = f"{y}-{C.WINDOW_START_MMDD}", f"{y}-{C.SEASON_END_MMDD}"
    t = pd.DataFrame({"tavg": df["tavg"].loc[a:b], "t7_trail": C.ma7_trail(df["tavg"]).loc[a:b]})
    t["dos"] = [C.date_to_dos(d) for d in t.index]
    return t


def clim_hottest_dos(temps: dict, train) -> int:
    """훈련 시즌 평균으로 본 가장 더운 날(dos). 15일 이동평균으로 매끈하게 한 뒤 최대값 위치."""
    m = pd.concat([temps[y].set_index("dos")["tavg"] for y in train], axis=1).mean(1)
    m = m.rolling(15, center=True, min_periods=8).mean()
    return int(m.idxmax())


def temp_trigger(t: pd.DataFrame, thr: float, start_dos: int):
    """start_dos 이후, 지난 7일 평균기온 ≤ thr 이 CONFIRM 일 연속인 '확인일'의 dos."""
    ok = (t["t7_trail"] <= thr) & (t["dos"] >= start_dos)
    run = ok.astype(int).groupby((~ok).cumsum()).cumsum()       # 연속 일수 세기
    hit = t.loc[run >= CONFIRM, "dos"]
    return int(hit.iloc[0]) if len(hit) else None


def anomaly(temps: dict, y: int, train, lo: int, hi: int) -> float:
    """시즌 y 의 dos [lo, hi] 평균기온 − 훈련 시즌들의 같은 창 평균기온."""
    f = lambda z: temps[z].loc[(temps[z].dos >= lo) & (temps[z].dos <= hi), "tavg"].mean()
    return float(f(y) - np.mean([f(z) for z in train]))


def predict_fold(on: pd.DataFrame, temps: dict, train, test: int) -> list[dict]:
    """훈련 시즌 train 으로 규칙을 만들고, 시즌 test 의 9개 품목 시작일을 예측."""
    tr = on[on.season.isin(train)].dropna(subset=["onset30_dos"])
    hot = clim_hottest_dos(temps, train)
    # --- 회귀 혼합: 품목 고정효과 + 공통 β ---
    win = {}
    for item, g in tr.groupby("item"):
        e = int(g.onset30_dos.min())
        win[item] = (e - 30, e - 1)                 # 가장 이른 시작일 직전 30일
    recs = [{"y": r.onset30_dos, "item": r.item, "anom": anomaly(temps, r.season, [z for z in train if z != r.season] or train, *win[r.item])}
            for r in tr.itertuples()]
    R = pd.DataFrame(recs)
    X = pd.get_dummies(R["item"], dtype=float)
    X["anom"] = R["anom"]
    hfit = sm.OLS(R["y"], X).fit()
    rows = []
    for item in C.ITEMS:
        g = tr[tr.item == item]
        if g.empty:
            continue
        thr = float(g.onset30_t7_trail.median())
        cal = float(g.onset30_dos.median())
        lo_w, hi_w = int(g.onset30_dos.min()), int(g.onset30_dos.max())
        p_temp = temp_trigger(temps[test], thr, hot)
        a_test = anomaly(temps, test, train, *win[item])
        p_hyb = float(hfit.params[item] + hfit.params["anom"] * a_test)
        p_hyb = max(p_hyb, win[item][1] + 1)        # 편차 창이 끝나기 전 날짜는 예측할 수 없음
        p_comb = hi_w if p_temp is None else min(max(p_temp, lo_w), hi_w)
        act = on[(on.season == test) & (on.item == item)]
        actual = float(act.onset30_dos.iloc[0]) if len(act) and np.isfinite(act.onset30_dos.iloc[0]) else np.nan
        confirmed = bool(act.peak_confirmed.iloc[0]) if len(act) else False
        for m, p in [("temperature", p_temp), ("calendar", cal), ("hybrid", p_hyb), ("combined", p_comb)]:
            p = np.nan if p is None else float(p)
            rows.append({"test_season": test, "item": item, "model": m, "predicted_dos": p,
                         "actual_dos": actual, "error_days": p - actual,
                         "abs_error_days": abs(p - actual) if np.isfinite(p) and np.isfinite(actual) else np.nan,
                         "temp_threshold_trailing_c": thr, "search_start_dos": hot,
                         "hybrid_beta_days_per_c": float(hfit.params["anom"]), "hybrid_anomaly_c": a_test,
                         "peak_confirmed": confirmed,
                         "predicted_date": C.dos_to_date(test, p).strftime("%Y-%m-%d") if np.isfinite(p) else "",
                         "actual_date": C.dos_to_date(test, actual).strftime("%Y-%m-%d") if np.isfinite(actual) else ""})
    return rows


def mae_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.abs_error_days.notna()]
    t = d.pivot_table(index="item", columns="model", values="abs_error_days", aggfunc="mean")[MODELS]
    t.loc["전체(평균)"] = d.groupby("model")["abs_error_days"].mean()[MODELS]
    t["n"] = d[d.model == "calendar"].groupby("item").size().reindex(t.index)
    t.loc["전체(평균)", "n"] = int((d.model == "calendar").sum())
    return t


def season_cluster_ci(df: pd.DataFrame, a: str, b: str, seed=C.SEED, n_boot=C.N_BOOT):
    """두 규칙의 MAE 차이(a − b)와 '시즌 단위' 부트스트랩 95% CI.
    같은 시즌의 9개 품목 오차는 같은 날씨를 공유해 서로 독립이 아니므로 시즌을 통째로 뽑는다."""
    rng = np.random.default_rng(seed)
    w = df.pivot_table(index=["test_season", "item"], columns="model", values="abs_error_days").dropna()
    diff = (w[a] - w[b]).groupby(level=0).agg(["sum", "count"])
    seasons = diff.index.values
    est = diff["sum"].sum() / diff["count"].sum()
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(seasons, len(seasons), replace=True)
        bs.append(diff.loc[pick, "sum"].sum() / diff.loc[pick, "count"].sum())
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def anomaly_tests(on: pd.DataFrame, cv: pd.DataFrame, temps: dict) -> tuple[dict, pd.DataFrame]:
    """'기온 규칙은 이상기온 해에 유리하다'는 주장을 직접 검정.
    각 (시즌, 품목)에 대해 '그 품목 시작 무렵의 기온 편차'를 계산:
      창 = 다른 9개 시즌의 시작일 중앙값 기준 앞 30일 ~ 당일, 편차 = 그 시즌 − 다른 시즌 평균.
      (이 편차는 '사후 설명용'이라 예측에는 쓰지 않는다.)"""
    rows = []
    for r in cv[cv.model == "calendar"].itertuples():
        others = [z for z in C.SEASONS if z != r.test_season]
        cal = int(round(r.predicted_dos))
        a = anomaly(temps, r.test_season, others, cal - 30, cal)
        e = cv[(cv.test_season == r.test_season) & (cv.item == r.item)].set_index("model")
        rows.append({"season": r.test_season, "item": r.item, "anomaly_c": a,
                     "calendar_err": e.loc["calendar", "error_days"], "temperature_err": e.loc["temperature", "error_days"],
                     "calendar_abs": e.loc["calendar", "abs_error_days"], "temperature_abs": e.loc["temperature", "abs_error_days"],
                     "combined_abs": e.loc["combined", "abs_error_days"]})
    A = pd.DataFrame(rows).dropna()
    A["advantage_temp_days"] = A.calendar_abs - A.temperature_abs        # +면 기온 규칙이 더 정확
    out = {}
    # (1) 따뜻한 해에 실제 시작이 달력보다 늦어지나? (실제 − 달력 = −calendar_err)
    late = -A.calendar_err
    rho, p = stats.spearmanr(A.anomaly_c, late)
    ols = sm.OLS(late, sm.add_constant(A.anomaly_c)).fit(cov_type="cluster", cov_kwds={"groups": A.season})
    out["actual_minus_calendar_vs_anomaly"] = {
        "spearman_rho": float(rho), "p_naive": float(p), "n": int(len(A)),
        "slope_days_per_c": float(ols.params["anomaly_c"]),
        "slope_ci_season_cluster": [float(v) for v in ols.conf_int().loc["anomaly_c"]],
        "p_season_cluster": float(ols.pvalues["anomaly_c"])}
    # (2) 기온 편차가 클수록(|편차|) 기온 규칙의 이점이 커지나?
    rho2, p2 = stats.spearmanr(A.anomaly_c.abs(), A.advantage_temp_days)
    ols2 = sm.OLS(A.advantage_temp_days, sm.add_constant(A.anomaly_c.abs())).fit(
        cov_type="cluster", cov_kwds={"groups": A.season})
    out["temp_advantage_vs_abs_anomaly"] = {
        "spearman_rho": float(rho2), "p_naive": float(p2),
        "slope_days_per_c": float(ols2.params["anomaly_c"]),
        "slope_ci_season_cluster": [float(v) for v in ols2.conf_int().loc["anomaly_c"]],
        "p_season_cluster": float(ols2.pvalues["anomaly_c"])}
    # (3) 편차 상위 1/3 (이상기온) vs 나머지에서 MAE 비교
    cut = A.anomaly_c.abs().quantile(2 / 3)
    big = A.anomaly_c.abs() >= cut
    out["mae_by_anomaly_group"] = {
        "abs_anomaly_cut_c": float(cut),
        "anomalous": {"n": int(big.sum()), "calendar": float(A.calendar_abs[big].mean()),
                      "temperature": float(A.temperature_abs[big].mean()), "combined": float(A.combined_abs[big].mean())},
        "normal": {"n": int((~big).sum()), "calendar": float(A.calendar_abs[~big].mean()),
                   "temperature": float(A.temperature_abs[~big].mean()), "combined": float(A.combined_abs[~big].mean())}}
    return out, A


def early_anomaly_onset_corr(on: pd.DataFrame, temps: dict) -> pd.DataFrame:
    """품목별 (n=10 시즌): 시작 무렵 기온 편차 ↔ 시작일 Spearman. 따뜻하면 늦게 시작하나?
    두 가지 창: (i) 고정 창 9/1~10/15, (ii) 품목별 창 = 10시즌 중앙 시작일 앞 30일 ~ 당일."""
    rows = []
    for item in C.ITEMS:
        g = on[(on.item == item) & on.season.isin(C.SEASONS)].dropna(subset=["onset30_dos"])
        med = int(round(g.onset30_dos.median()))
        for name, (lo, hi) in [("9/1~10/15", (0, 44)), ("품목별(중앙 시작일 앞 30일)", (med - 30, med))]:
            a = [anomaly(temps, s, [z for z in C.SEASONS if z != s], lo, hi) for s in g.season]
            rho, p = stats.spearmanr(a, g.onset30_dos)
            slope = stats.linregress(a, g.onset30_dos).slope
            rows.append({"item": item, "window": name, "spearman_rho": rho, "p_value": p,
                         "slope_days_per_c": slope, "n": len(g)})
    df = pd.DataFrame(rows)
    df["p_holm_within_window"] = df.groupby("window")["p_value"].transform(lambda v: C.holm(v.values))
    return df


def run(ctx: dict) -> dict:
    df, on = ctx["df"], ctx["onsets"]
    temps = {y: _season_temp(df, y) for y in C.SEASONS + [C.HOLDOUT_PARTIAL]}

    # 고정 검증: 2016~2023 → 2024, 2025, 2026(부분)
    train = list(range(2016, 2024))
    hold = pd.DataFrame(sum([predict_fold(on, temps, train, y) for y in (2024, 2025, 2026)], []))
    # 2026 은 최고점이 확정된 품목만 평가 (확정 안 되면 '30%' 기준 자체가 아직 정해지지 않음)
    hold.loc[(hold.test_season == 2026) & ~hold.peak_confirmed, ["abs_error_days", "error_days"]] = np.nan
    C.save_table(hold.round(3), "holdout")
    # LOSO
    cv = pd.DataFrame(sum([predict_fold(on, temps, [z for z in C.SEASONS if z != y], y) for y in C.SEASONS], []))
    C.save_table(cv.round(3), "holdout_loso_cv")
    ctx["holdout"], ctx["holdout_cv"] = hold, cv

    t_test = mae_table(hold[hold.test_season.isin([2024, 2025])])
    t_cv = mae_table(cv)
    t_2026 = hold[(hold.test_season == 2026) & hold.abs_error_days.notna()]
    summary_tab = pd.concat({"2024-25 시험": t_test, "LOSO 10시즌": t_cv}, axis=1)
    C.save_table(summary_tab.round(2), "holdout_mae_table", index=True)
    yi = hold.groupby(["test_season", "item", "model"])["abs_error_days"].mean().reset_index()
    C.save_table(yi.round(2), "holdout_mae_by_year_item")

    # 규칙 간 차이 + 시즌 부트스트랩 CI
    diffs = {}
    for a, b in [("temperature", "calendar"), ("combined", "calendar"), ("hybrid", "calendar"), ("combined", "temperature")]:
        e, lo, hi = season_cluster_ci(cv, a, b)
        diffs[f"{a}_minus_{b}"] = {"mae_diff_days": e, "ci95_season_bootstrap": [lo, hi]}
    overall_cv = t_cv.loc["전체(평균)", MODELS].to_dict()
    best = min(overall_cv, key=overall_cv.get)
    tied = [m for m in MODELS if overall_cv[m] - overall_cv[best] < TIE_DAYS]

    at, A = anomaly_tests(on, cv, temps)
    C.save_table(A.round(3), "holdout_error_vs_anomaly")
    corr = early_anomaly_onset_corr(on, temps)
    C.save_table(corr.round(4), "early_autumn_anomaly_onset")
    ctx["anomaly_tests"], ctx["anomaly_frame"], ctx["anomaly_corr"] = at, A, corr

    # 기후·변동성: 시작 '날짜'의 흔들림(일) vs 시작 '기온'의 흔들림(℃ → 일 환산)
    var = []
    clim = pd.concat([temps[y].set_index("dos")["tavg"] for y in C.SEASONS], axis=1).mean(1)
    clim = clim.rolling(15, center=True, min_periods=8).mean()
    for item in C.ITEMS:
        g = on[(on.item == item) & on.season.isin(C.SEASONS)].dropna(subset=["onset30_dos"])
        med = int(round(g.onset30_dos.median()))
        rate = float(-(clim.loc[med + 15] - clim.loc[med - 15]) / 30)      # 그 무렵 하루 평균 냉각 속도(℃/일)
        sd_t = float(g.onset30_t7.std(ddof=1))
        tr = stats.linregress(g.season, g.onset30_dos)
        var.append({"item": item, "onset_date_sd_days": float(g.onset30_dos.std(ddof=1)),
                    "onset_temp_sd_c": sd_t, "cooling_rate_c_per_day": rate,
                    "onset_temp_sd_in_days": sd_t / rate if rate > 0 else np.nan,
                    "date_trend_days_per_year": float(tr.slope), "date_trend_p": float(tr.pvalue),
                    "temp_trend_c_per_year": float(stats.linregress(g.season, g.onset30_t7).slope)})
    var = pd.DataFrame(var)
    var["date_trend_p_holm"] = C.holm(var["date_trend_p"])
    C.save_table(var.round(4), "onset_variability")
    ctx["variability"] = var

    out = {
        "onset_definition": "H1 의 30% 시작일 (여름 바닥~최고 정규화, 7일 유지)",
        "models": MODEL_KO, "confirm_days": CONFIRM,
        "test_2024_2025_MAE_days": t_test.loc["전체(평균)", MODELS].to_dict(),
        "test_by_season_MAE_days": {int(y): g.groupby("model")["abs_error_days"].mean()[MODELS].to_dict()
                                    for y, g in hold[hold.test_season.isin([2024, 2025])].groupby("test_season")},
        "test_2026_partial": {"items_evaluated": sorted(t_2026.item.unique().tolist()),
                              "MAE_days": t_2026.groupby("model")["abs_error_days"].mean().to_dict(),
                              "note": "2026 은 11/30 까지 자료. 최고점이 자료 끝 14일 전 이전에 확정된 품목만 평가"},
        "LOSO_MAE_days": overall_cv,
        "LOSO_MAE_by_item_days": t_cv.drop(index="전체(평균)")[MODELS].to_dict(orient="index"),
        "LOSO_pairwise_diff": diffs,
        "LOSO_best": best, "LOSO_tied_within_1day": tied,
        "anomaly_tests": at,
        "early_anomaly_onset_spearman": corr.to_dict(orient="records"),
    }
    return out
