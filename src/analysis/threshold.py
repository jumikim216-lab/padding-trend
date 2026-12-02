"""
H2 (기온 문턱) : 품목마다 '이 온도 아래로 내려가면 검색이 급증하는' 기온이 있고,
                그 기온은 품목마다 다른가?
=====================================================================
분석 자료: 각 시즌 '여름 바닥 날짜 ~ 시즌 최고점 날짜' (= 상승 구간), 2016~2025.
  왜 상승 구간만? 최고점 이후에는 이미 옷을 샀기 때문에 더 추워져도 검색이 줄어든다.
  이 '구매 후 감소'까지 섞으면 "추워질수록 검색 증가" 관계가 흐려진다
  (트렌치코트·가디건은 9~10월에 최고점을 찍고 내려가므로 특히 중요).
  y = level (여름 바닥 0 ~ 시즌 최고 1), x = 가운데 7일 평균기온.

세 가지 기온을 구분한다 (보고서 전체에서 같은 이름 사용)
  - 바닥 이탈 기온 (꺾인선 꺾임점): 여름 바닥(평평)에서 상승선으로 바뀌는 기온. 가장 따뜻한 쪽.
  - 검색 시작 기온 (H1): 검색이 바닥에서 30% 올라온 날의 기온.
  - 검색 급증 기온 (여기서 계산): LOWESS 곡선에서 '1℃ 추워질 때 증가량'이 가장 큰 기온.
    시즌 단위 부트스트랩(1000회)으로 95% 신뢰구간. 교차확인: 50% 도달 기온(H1 50% 기준).
  실제 자료의 모양: 평평한 바닥 → (바닥 이탈) → 거의 직선으로 상승 → 최고점.
  상승 구간 안에 '더 추운 쪽의 두 번째 꺾임'은 없었다. 그래서 '급증'은 꺾임점이 아니라
  '가장 가파른 곳'으로 정의한다 (자세한 이유: ANALYSIS_NOTES.md 시행착오).

비교하는 4가지 방법 (A유형 평가 기준: "왜 이 방법인가")
  (a) 상관계수(피어슨·스피어만): 관계의 강도·방향은 알려 주지만 '몇 도에서'는 모른다.
  (b) 5℃ 구간 평균(학생 초안): 직관적이지만 5℃ 단위로만 답할 수 있어 거칠다.
  (c) LOWESS(국소 회귀 곡선): 곡선 모양을 잘 보여 주지만 숫자 하나로 요약되지 않는다.
  (d) 꺾인선(구간) 회귀 + 시즌 부트스트랩: 0.1℃ 단위 T* 와 95% 신뢰구간.
      → '바닥 이탈 기온'에 채택 (꺾임점이 뚜렷하고 직선보다 유의하게 나음).
  (c') LOWESS 기울기 최대점 + 시즌 부트스트랩 → '검색 급증 기온'에 채택.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from . import common as C

BINS = np.arange(-10, 36, 5)          # 5℃ 구간 경계: -10, -5, 0, ..., 35
LOWESS_FRAC = 0.3
N_NULL = 199                          # '직선이면 이 정도 F 가 우연히 나올까' 재표집 횟수


def rising_data(st: pd.DataFrame, item: str, seasons=None) -> pd.DataFrame:
    """품목 하나의 상승 구간(여름 바닥 ~ 최고점) 자료."""
    seasons = C.SEASONS if seasons is None else seasons
    g = st[(st.item == item) & st.rising & st.season.isin(seasons)]
    return g.dropna(subset=["t7", "level"])


def bin_means(T, y) -> pd.DataFrame:
    """5℃ 구간별 평균 (학생 초안 방법). 구간 [a, a+5) 로 나눈 진짜 평균."""
    cut = pd.cut(T, BINS, right=False)
    t = pd.DataFrame({"bin": cut, "y": y}).groupby("bin", observed=False)["y"].agg(["mean", "count", "std"])
    t.index = [f"{int(iv.left)}~{int(iv.right)}" for iv in t.index]
    return t


def lowess_curve(T, y, frac=LOWESS_FRAC):
    fit = lowess(y, T, frac=frac, it=1, return_sorted=True)
    return fit[:, 0], fit[:, 1]


def lowess_summaries(xs, ys):
    """LOWESS 곡선에서 읽을 수 있는 숫자 2개:
    - 곡선이 0.3 을 처음 넘는 기온 (따뜻한 쪽에서 내려오며) → '시작 기온'과 비교용
    - 기울기가 가장 가파른 기온 (1℃ 추워질 때 증가가 최대) → '급증 기온'과 비교용"""
    df = pd.DataFrame({"x": xs, "y": ys}).groupby("x").mean()
    gx = np.arange(np.ceil(df.index.min()), np.floor(df.index.max()) + 0.01, 0.1)
    gy = np.interp(gx, df.index.values, df["y"].values)
    above = np.where(gy >= 0.3)[0]
    t30 = float(gx[above.max()]) if len(above) else np.nan
    slope = -np.gradient(gy, gx)
    sm = np.convolve(slope, np.ones(10) / 10, mode="same")      # 1℃ 폭으로 평활
    inner = (gx > gx.min() + 1) & (gx < gx.max() - 1)            # 양 끝 1℃ 제외(끝 잡음)
    return t30, float(gx[inner][np.argmax(sm[inner])])


def null_F_pvalue(d: pd.DataFrame, F_obs: float, seed=C.SEED, n_null=N_NULL) -> float:
    """'진짜는 직선인데 T* 를 골라서 우연히 F 가 커진 것' 아닌지 확인하는 재표집 검정.
    (Davies 검정과 같은 목적: 꺾이는 점을 자료로 고른 효과까지 포함한 p-값)
    방법: 직선 모델의 예측값 + '시즌 통째로 뽑은' 잔차로 가짜 자료를 만든 뒤
          똑같이 T* 를 찾아 F 를 계산 → 실제 F 이상이 나온 비율."""
    rng = np.random.default_rng(seed)
    T, y, sea = d["t7"].values, d["level"].values, d["season"].values
    A = np.column_stack([np.ones(len(T)), T])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat, res = A @ b, y - A @ b
    seasons = np.unique(sea)
    res_by = {s: res[sea == s] for s in seasons}
    idx_by = {s: np.where(sea == s)[0] for s in seasons}
    cnt = 0
    for _ in range(n_null):
        # 각 시즌 자리에 무작위 시즌의 잔차 묶음을 (길이를 맞춰 순환시켜) 넣는다
        ystar = yhat.copy()
        for s in seasons:
            src = res_by[rng.choice(seasons)]
            k = len(idx_by[s])
            ystar[idx_by[s]] += np.resize(src, k)
        f = C.fit_hinge(T, ystar)
        cnt += f["F_hinge_vs_linear"] >= F_obs
    return (cnt + 1) / (n_null + 1)


def bootstrap_surge(d: pd.DataFrame, seed=C.SEED, n_boot=C.N_BOOT):
    """검색 급증 기온(LOWESS 기울기 최대 기온)의 시즌 단위 부트스트랩 95% CI."""
    rng = np.random.default_rng(seed)
    parts = {s: g for s, g in d.groupby("season")}
    keys = list(parts)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        dd = pd.concat([parts[k] for k in rng.choice(keys, len(keys), replace=True)])
        bs[b] = lowess_summaries(*lowess_curve(dd["t7"].values, dd["level"].values))[1]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs


def analyse_item(d: pd.DataFrame) -> tuple[dict, pd.DataFrame, tuple, np.ndarray]:
    T, y = d["t7"].values, d["level"].values
    r = {}
    r["pearson_r"], r["pearson_p_naive"] = stats.pearsonr(T, y)
    r["spearman_rho"], r["spearman_p_naive"] = stats.spearmanr(T, y)
    r.update(C.fit_hinge(T, y))
    b = C.bootstrap_hinge(d, "t7", "level")
    boot = b.pop("boot_samples")
    r.update(b)
    r["p_F_null_bootstrap"] = null_F_pvalue(d, r["F_hinge_vs_linear"])
    xs, ys = lowess_curve(T, y)
    r["lowess_t_at_30pct"], r["lowess_t_steepest"] = lowess_summaries(xs, ys)
    r["surge_t"] = r["lowess_t_steepest"]
    r["surge_ci_lo"], r["surge_ci_hi"], _ = bootstrap_surge(d)
    # 꺾임점에서 기울기가 '가팔라지는지'(바닥 이탈) 확인: 아래쪽 증가율 > 위쪽 증가율
    r["hinge_is_takeoff"] = bool(r["rise_per_C_colder_below"] > r["rise_per_C_colder_above"])
    # 꺾임 종류: '바닥 이탈'(추운 쪽이 더 가파름) 또는 '포화'(추운 쪽이 더 완만: 이미 거의 다 오름, 예: 니트)
    r["hinge_type"] = "바닥 이탈" if r["hinge_is_takeoff"] else "포화"
    r["lowess_rmse"] = float(np.sqrt(np.mean((y - np.interp(T, xs, ys)) ** 2)))
    bm = bin_means(T, y)
    ok = bm[bm["count"] >= 10]
    jumps = ok["mean"].iloc[::-1].diff()      # 따뜻한 구간 → 추운 구간으로 갈 때 증가량
    r["bin_largest_jump_into"] = str(jumps.idxmax()) if jumps.notna().any() else ""
    r["n_seasons"] = int(d.season.nunique())
    return r, bm, (xs, ys), boot


def google_crosscheck(naver_bp: pd.Series) -> pd.DataFrame:
    """Google 주간 자료로 같은 방법(상승 구간·바닥~최고 정규화·꺾인선)을 반복."""
    g = pd.read_csv(C.GOOGLE_WEEKLY, parse_dates=["week_start"]).set_index("week_start")
    cols = {"패딩": "padding", "코트": "coat", "경량패딩": "light_padding",
            "트렌치코트": "trench_coat", "니트": "knit", "머플러": "muffler"}
    rows = []
    for item, col in cols.items():
        parts = []
        for y in C.SEASONS:
            w = g.loc[f"{y}-{C.WINDOW_START_MMDD}":f"{y}-{C.SEASON_END_MMDD}", ["tavg", col]].dropna()
            pk = w.loc[f"{y}-{C.FOCUS_START_MMDD}":, col].idxmax()
            tr = w.loc[:pk, col].idxmin()
            span = w.loc[pk, col] - w.loc[tr, col]
            if span <= 0:
                continue
            seg = w.loc[tr:pk].copy()
            seg["level"] = (seg[col] - w.loc[tr, col]) / span
            seg["season"] = y
            parts.append(seg)
        d = pd.concat(parts).rename(columns={"tavg": "t7"})
        f = C.fit_hinge(d["t7"], d["level"])
        b = C.bootstrap_hinge(d, "t7", "level")
        rows.append({"item": item, "google_weekly_breakpoint_c": f["breakpoint"],
                     "google_ci_lo": b["bp_ci_lo"], "google_ci_hi": b["bp_ci_hi"],
                     "naver_daily_breakpoint_c": float(naver_bp[item]),
                     "difference_c": f["breakpoint"] - float(naver_bp[item]),
                     "n_weeks": f["n"],
                     "note": "Google 주간(일요일 시작) 평균기온, 경량패딩·트렌치코트는 0 주가 많아 잡음 큼"})
    return pd.DataFrame(rows)


def run(ctx: dict) -> dict:
    st, st_spk = ctx["st"], ctx["st_spike"]
    rows, bins_all, curves, boots = [], {}, {}, {}
    for item in C.ITEMS:
        r, bm, cv, boot = analyse_item(rising_data(st, item))
        rows.append({"item": item, **r})
        bins_all[item], curves[item], boots[item] = bm, cv, boot
    res = pd.DataFrame(rows)
    # 다중비교: 9개 품목에 같은 검정을 반복했으므로 Holm 보정 p 도 함께 저장
    res["p_F_null_bootstrap_holm"] = C.holm(res["p_F_null_bootstrap"])
    res["spearman_p_naive_holm"] = C.holm(res["spearman_p_naive"])
    # 교차확인: 50% 도달 기온(시즌 중앙값)
    on = ctx["onsets"]
    o50 = on[on.season.isin(C.SEASONS)].groupby("item")["onset50_t7"].median()
    res["onset50_t7_median"] = res["item"].map(o50)
    res = res.sort_values("surge_t", ascending=False).reset_index(drop=True)
    ctx["h2"] = res.set_index("item")
    ctx["h2_curves"], ctx["h2_bins"], ctx["h2_boots"] = curves, bins_all, boots
    C.save_table(res.round(4), "thresholds")

    # 5℃ 구간 평균 (긴 표)
    br = []
    for item, bm in bins_all.items():
        for b, row in bm.iterrows():
            br.append({"item": item, "bin_c": b, "mean_level": row["mean"], "n_days": int(row["count"])})
    C.save_table(pd.DataFrame(br).round(4), "five_c_bin_means")

    # 방법 비교표 (품목별 한 줄 + 방법 설명은 summary)
    comp = res[["item", "surge_t", "surge_ci_lo", "surge_ci_hi", "onset50_t7_median", "pearson_r", "spearman_rho", "spearman_p_naive_holm", "bin_largest_jump_into",
                "lowess_t_at_30pct", "lowess_rmse", "breakpoint", "bp_ci_lo", "bp_ci_hi",
                "r2_linear", "r2_hinge", "aic_linear", "aic_hinge", "bic_linear", "bic_hinge",
                "F_hinge_vs_linear", "p_F_naive", "p_F_null_bootstrap", "p_F_null_bootstrap_holm", "n"]]
    C.save_table(comp.round(4), "method_comparison")

    # ---------- 민감도 ----------
    sens = []
    def _add(item, variant, d, x="t7", y="level"):
        f = C.fit_hinge(d[x], d[y])
        sens.append({"item": item, "variant": variant, "breakpoint": f["breakpoint"],
                     "r2_hinge": f["r2_hinge"], "n": f["n"]})
    tmin7 = C.ma7_center(ctx["df"]["tmin"])
    for item in C.ITEMS:
        d = rising_data(st, item)
        _add(item, "9~12월 전체(상승+하강)",
             st[(st.item == item) & st.in_focus & st.season.isin(C.SEASONS)].dropna(subset=["t7", "level"]))
        _add(item, "일별 검색값(7일평균X)", d.dropna(subset=["level_daily"]), y="level_daily")
        _add(item, "이상치(스파이크) 포함", rising_data(st_spk, item))
        d5 = d.copy(); d5["tmin7"] = tmin7.reindex(d5["date"]).values
        _add(item, "최저기온(7일평균) 기준", d5.dropna(subset=["tmin7"]), x="tmin7")
        _add(item, "지난 7일(trailing) 기온 기준", d.dropna(subset=["t7_trail"]), x="t7_trail")
    sens = pd.DataFrame(sens)
    sens["main_breakpoint"] = sens["item"].map(res.set_index("item")["breakpoint"])
    sens["diff_vs_main"] = sens["breakpoint"] - sens["main_breakpoint"]
    C.save_table(sens.round(3), "h2_sensitivity")

    # 스파이크 민감도 (패딩·롱패딩: 스파이크가 있는 품목)
    # 2016-10-31/11-01 패딩 스파이크는 실제 한파(8.9→3.7→1.2℃)와 겹친다 → 지우지 않고 포함/제외 둘 다 보고
    spike = []
    on_spk = ctx["onsets_spike"]
    for item in ["패딩", "롱패딩", "코트"]:
        d3 = rising_data(st_spk, item)
        f = C.fit_hinge(d3.t7, d3.level)
        b = C.bootstrap_hinge(d3, "t7", "level"); b.pop("boot_samples")
        sv = lowess_summaries(*lowess_curve(d3.t7.values, d3.level.values))[1]
        m = res.set_index("item").loc[item]
        o_ex = on[(on.item == item) & on.season.isin(C.SEASONS)]
        o_in = on_spk[(on_spk.item == item) & on_spk.season.isin(C.SEASONS)]
        spike.append({"item": item,
                      "takeoff_bp_excluded": m.breakpoint, "takeoff_bp_ci_excluded": f"{m.bp_ci_lo:.1f}~{m.bp_ci_hi:.1f}",
                      "takeoff_bp_included": f["breakpoint"], "takeoff_bp_ci_included": f"{b['bp_ci_lo']:.1f}~{b['bp_ci_hi']:.1f}",
                      "surge_excluded": m.surge_t, "surge_included": sv,
                      "onset_t7_median_excluded": float(o_ex.onset30_t7.median()),
                      "onset_t7_median_included": float(o_in.onset30_t7.median()),
                      "onset_2016_excluded": o_ex[o_ex.season == 2016].onset30_date.iloc[0],
                      "onset_2016_included": o_in[o_in.season == 2016].onset30_date.iloc[0],
                      "n_seasons_onset_changed": int((o_ex.set_index("season").onset30_dos
                                                      != o_in.set_index("season").onset30_dos).sum())})
    C.save_table(pd.DataFrame(spike), "spike_sensitivity")

    gc = google_crosscheck(res.set_index("item")["breakpoint"])
    C.save_table(gc.round(3), "google_crosscheck")

    # 품목 간 차이: 부트스트랩 CI 가 겹치지 않는 쌍의 수 (급증 기온, 바닥 이탈 기온 각각)
    def _nonover(lo, hi):
        ci = res.set_index("item")[[lo, hi]]
        pairs = [(a, b) for i, a in enumerate(ci.index) for b in ci.index[i + 1:]]
        return len(pairs), int(sum(ci.loc[a, hi] < ci.loc[b, lo] or ci.loc[b, hi] < ci.loc[a, lo] for a, b in pairs))
    n_pairs, nonover = _nonover("surge_ci_lo", "surge_ci_hi")
    _, nonover_bp = _nonover("bp_ci_lo", "bp_ci_hi")
    out = {
        "names": {"surge_t": C.NAME_BREAK + " (LOWESS 기울기 최대)", "breakpoint": C.NAME_TAKEOFF + " (꺾인선 꺾임점)"},
        "data_window": "각 시즌 여름 바닥 ~ 품목별 최고점(상승 구간), 2016~2025",
        "y": "level = (7일 평균 검색 − 여름 바닥)/(시즌 최고 − 여름 바닥)", "x": "가운데 7일 평균기온(℃)",
        "n_boot": C.N_BOOT, "n_null_F": N_NULL,
        "per_item": {r.item: {k: getattr(r, k) for k in
                              ["surge_t", "surge_ci_lo", "surge_ci_hi", "onset50_t7_median",
                               "breakpoint", "bp_ci_lo", "bp_ci_hi", "rise_per_C_colder_above",
                               "rise_per_C_colder_below", "r2_linear", "r2_hinge", "aic_linear", "aic_hinge",
                               "bic_linear", "bic_hinge", "p_F_naive", "p_F_null_bootstrap",
                               "p_F_null_bootstrap_holm", "pearson_r", "spearman_rho",
                               "lowess_t_at_30pct", "hinge_type", "n"]}
                     for r in res.itertuples()},
        "ladder_order_warm_to_cold_by_surge": list(res["item"]),
        "surge_range": [float(res.surge_t.min()), float(res.surge_t.max())],
        "breakpoint_range": [float(res.breakpoint.min()), float(res.breakpoint.max())],
        "n_items_hinge_is_takeoff": int(res.hinge_is_takeoff.sum()),
        "surge_vs_onset50_median_abs_diff_c": float((res.surge_t - res.onset50_t7_median).abs().median()),
        "n_items_bic_prefers_hinge": int((res.bic_hinge < res.bic_linear).sum()),
        "n_items_null_bootstrap_p_holm_lt_0_05": int((res.p_F_null_bootstrap_holm < 0.05).sum()),
        "n_item_pairs": n_pairs, "n_item_pairs_surge_ci_nonoverlap": nonover,
        "n_item_pairs_breakpoint_ci_nonoverlap": nonover_bp,
        "sensitivity_median_abs_diff_by_variant": sens.groupby("variant")["diff_vs_main"].apply(
            lambda v: float(v.abs().median())).to_dict(),
        "sensitivity_max_abs_diff_by_variant": sens.groupby("variant")["diff_vs_main"].apply(
            lambda v: float(v.abs().max())).to_dict(),
        "spike_sensitivity": spike,
        "google_crosscheck_median_abs_diff_c": float(gc["difference_c"].abs().median()),
        "google_crosscheck_spearman_rank": float(stats.spearmanr(gc.google_weekly_breakpoint_c,
                                                                 gc.naver_daily_breakpoint_c)[0]),
    }
    return out
