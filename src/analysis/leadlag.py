"""
H3 (선행/지연) : 검색이 기온보다 먼저 움직이나(예보·예상), 나중에 움직이나(체감 후 반응)?
=====================================================================
(a) 교차상관(cross-correlation)
    - 시즌(9/1~12/31)마다 따로: 일별 기온의 '하루 변화량'과 일별 검색(level_daily)의 '하루 변화량'.
      변화량(1차 차분)을 쓰는 이유: 가을에는 기온이 내려가고 검색은 오르는 '계절 추세'가 둘 다 있어서
      원래 값끼리 상관을 내면 무조건 강한 음의 상관이 나온다(가짜 상관). 변화량은 추세를 지운다.
    - 7일 이동평균이 아니라 일별 값을 쓰는 이유: 가운데 이동평균은 값을 앞뒤 3일로 번지게 해서
      '며칠 먼저/나중'이라는 시차를 흐린다.
    - 시즌을 이어 붙이지 않고 시즌별 상관을 낸 뒤 10개 시즌 평균 → 시즌 간 95% 신뢰구간(t 분포).
    - lag k > 0 : 오늘의 검색 변화와 k일 '뒤' 기온 변화의 상관 → 검색이 먼저(예보 반응)
      lag k < 0 : 오늘의 검색 변화와 k일 '앞' 기온 변화의 상관 → 검색이 나중(체감 후 반응)
    - 기준 띠 ±1.96/√N : 서로 관계없는 자료라면 상관이 95% 확률로 이 안에 든다 (N = 사용된 날짜 쌍 수).
(b) 한파 사건 연구(event study)
    - 사건: 9/1~12/31 에서 '최근 3일 평균기온'이 '그 전 3일 평균'보다 5℃ 이상 낮아진 경우.
      0일 = 차가운 3일 묶음의 '첫날'(= 실제로 기온이 떨어지기 시작한 날).
      (처음에는 0일을 차가운 3일의 '마지막 날'로 잡았더니 −2, −1일이 이미 추운 날이어서
       '한파 전에 검색이 오른다(예보 반응)'처럼 잘못 보였다 → 첫날로 고침.)
      같은 시즌 안에서 앞 사건과 7일 이상 떨어진 것만 사용(같은 한파를 두 번 세지 않게).
    - 0일 기준 −7 ~ +14 일의 검색(level_daily)을 −1일 값 대비 변화로 평균.
    - 신뢰구간: 사건(한 줄 전체)을 1000번 복원추출하는 부트스트랩.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import common as C

LAGS = range(-14, 15)
REL = np.arange(-7, 15)
DROP_C = 5.0
MIN_GAP = 7


def focus_frame(st: pd.DataFrame, item: str, season: int) -> pd.DataFrame:
    g = st[(st.item == item) & (st.season == season)].set_index("date").sort_index()
    return g


def ccf_season(dt: np.ndarray, ds: np.ndarray, lag: int):
    """한 시즌의 lag 별 상관과 사용된 쌍 수. lag>0 이면 검색(t) ↔ 기온(t+lag)."""
    if lag > 0:
        a, b = dt[lag:], ds[:-lag]
    elif lag < 0:
        a, b = dt[:lag], ds[-lag:]
    else:
        a, b = dt, ds
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return np.nan, 0
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


def find_events(df: pd.DataFrame, seasons, drop=DROP_C, gap=MIN_GAP) -> pd.DataFrame:
    """한파 사건 찾기 (9/1~12/31, 0일 = 차가운 3일 묶음의 첫날)."""
    t = df["tavg"]
    m3 = t.rolling(3).mean()
    d = m3 - m3.shift(3)                    # 최근 3일 평균 − 그 전 3일 평균
    ev = []
    for y in seasons:
        last = None
        w = d.loc[f"{y}-{C.FOCUS_START_MMDD}":f"{y}-{C.SEASON_END_MMDD}"]
        for day, v in w.items():
            if v <= -drop and (last is None or (day - last).days >= gap):
                ev.append({"season": y, "date": day - pd.Timedelta(days=2), "detected_on": day,
                           "drop_c": float(-v), "t3_after": float(m3.loc[day])})
                last = day
    ev = pd.DataFrame(ev)
    ev["snap_no"] = ev.groupby("season").cumcount() + 1     # 그 시즌 몇 번째 한파인가
    return ev


def run(ctx: dict) -> dict:
    df, st = ctx["df"], ctx["st"]
    rng = np.random.default_rng(C.SEED)
    # ---------- (a) 교차상관 ----------
    detail = []
    for item in C.ITEMS:
        for y in C.SEASONS:
            g = focus_frame(st, item, y)
            g = g.loc[f"{y}-{C.FOCUS_START_MMDD}":]
            dt, ds = np.diff(g["tavg"].values), np.diff(g["level_daily"].values)
            for lag in LAGS:
                r, n = ccf_season(dt, ds, lag)
                detail.append({"item": item, "season": y, "lag_days": lag, "corr": r, "n_pairs": n})
    detail = pd.DataFrame(detail)
    C.save_table(detail.round(4), "cross_correlation_by_season")
    rows = []
    for (item, lag), g in detail.groupby(["item", "lag_days"]):
        z = g["corr"].dropna().values
        k = len(z); m = z.mean(); se = z.std(ddof=1) / np.sqrt(k)
        tq = stats.t.ppf(0.975, k - 1)
        rows.append({"item": item, "lag_days": lag, "mean_corr": m, "ci_low": m - tq * se, "ci_high": m + tq * se,
                     "n_seasons": k, "n_pairs_total": int(g.n_pairs.sum()),
                     "white_noise_band": 1.96 / np.sqrt(g.n_pairs.sum())})
    ccf = pd.DataFrame(rows)
    C.save_table(ccf.round(4), "cross_correlation")
    peak = []
    for item, g in ccf.groupby("item"):
        b = g.loc[g.mean_corr.idxmin()]           # 기온 하락 ↔ 검색 증가 → 음의 상관이 가장 강한 lag
        neg = g[g.lag_days < 0].mean_corr.min(); pos = g[g.lag_days > 0].mean_corr.min()
        peak.append({"item": item, "strongest_negative_lag_days": int(b.lag_days), "corr": b.mean_corr,
                     "ci_low": b.ci_low, "ci_high": b.ci_high,
                     "corr_lag0": float(g[g.lag_days == 0].mean_corr.iloc[0]),
                     "min_corr_search_after(lag<0)": neg, "min_corr_search_before(lag>0)": pos})
    peak = pd.DataFrame(peak).set_index("item").loc[C.ITEMS].reset_index()
    C.save_table(peak.round(4), "cross_correlation_peaks")
    ctx["ccf"] = ccf

    # ---------- (b) 사건 연구 ----------
    ev = find_events(df, C.SEASONS)
    C.save_table(ev, "cold_snap_events")
    rule_counts = {f"{d}C": int(len(find_events(df, C.SEASONS, drop=d))) for d in (4, 5, 6)}
    es_rows, pre = [], []
    mats = {}
    for item in C.ITEMS:
        M = []
        for e in ev.itertuples():
            g = focus_frame(st, item, e.season)["level_daily"]
            idx = g.index.get_loc(e.date)
            vals = np.array([g.iloc[idx + r] if 0 <= idx + r < len(g) else np.nan for r in REL])
            M.append(vals - vals[REL == -1][0])          # −1일 대비 변화
        M = np.array(M)
        mats[item] = M
        # 사건 단위 부트스트랩: 사건(행)을 통째로 복원추출
        B = np.array([np.nanmean(M[rng.integers(0, len(M), len(M))], axis=0) for _ in range(C.N_BOOT)])
        lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
        for k, r in enumerate(REL):
            es_rows.append({"item": item, "relative_day": int(r), "mean_change_vs_day_minus1": np.nanmean(M[:, k]),
                            "ci_low": lo[k], "ci_high": hi[k], "n_events": int(np.isfinite(M[:, k]).sum())})
        # 예보 반응(사전 상승) 검정: −1일 − (−4일) 변화 (아직 기온이 떨어지기 전), 사후 반응: +3일 − (−1일)
        pre_v = M[:, REL == -1][:, 0] - M[:, REL == -4][:, 0]
        post_v = M[:, REL == 3][:, 0]
        bpre = np.array([np.nanmean(pre_v[rng.integers(0, len(pre_v), len(pre_v))]) for _ in range(C.N_BOOT)])
        bpost = np.array([np.nanmean(post_v[rng.integers(0, len(post_v), len(post_v))]) for _ in range(C.N_BOOT)])
        pre.append({"item": item, "pre_change_day-4_to_-1": np.nanmean(pre_v),
                    "pre_ci": [float(v) for v in np.percentile(bpre, [2.5, 97.5])],
                    "post_change_day-1_to_+3": np.nanmean(post_v),
                    "post_ci": [float(v) for v in np.percentile(bpost, [2.5, 97.5])],
                    "n_events": int(np.isfinite(post_v).sum())})
    es = pd.DataFrame(es_rows)
    C.save_table(es.round(4), "event_study")
    ctx["event_study"], ctx["events"] = es, ev
    pre_df = pd.DataFrame(pre)
    C.save_table(pre_df.round(4), "event_pre_post")
    return {
        "ccf_method": "시즌별(9/1~12/31) 일별 1차 차분 상관 → 10시즌 평균, t 분포 95% CI; lag>0 = 검색이 먼저",
        "ccf_peaks": peak.to_dict(orient="records"),
        "event_rule": f"최근 3일 평균기온이 그 전 3일 평균보다 {DROP_C:.0f}℃ 이상 하락, 9/1~12/31, 사건 간격 ≥ {MIN_GAP}일",
        "n_events": int(len(ev)), "n_events_by_rule": rule_counts,
        "events_per_season": ev.groupby("season").size().to_dict(),
        "event_pre_post": pre_df.to_dict(orient="records"),
    }
