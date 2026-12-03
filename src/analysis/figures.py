"""
그림 만들기 — 모든 그림은 src/style.py 의 글꼴(AppleSDGothicNeo)·품목 색을 쓴다.
그림에 들어가는 숫자는 모두 ctx(분석 결과)에서 읽는다. 손으로 쓴 숫자는 없다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import style
from . import common as C
from . import threshold as H2

XL = "7일 평균기온 (℃)  ← 따뜻함 · 추움 →"
# 매월 1일의 dos (9/1 = 0). 눈금은 반드시 실제 1일에 맞춘다.
MONTH_TICKS = [C.date_to_dos(f"2021-{m:02d}-01") for m in (7, 8, 9, 10, 11, 12)]


def fig_timeseries(df: pd.DataFrame):
    """10년 시계열. 이중 y축 대신 위(기온)·아래(검색) 두 칸으로 나눈다(같은 x축)."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    a1.plot(df.index, df["tavg"], color="#BBBBBB", lw=0.4, label="일평균기온")
    a1.plot(df.index, C.ma7_center(df["tavg"]), color=style.TEMP_COLOR, lw=0.9, label="7일 평균")
    a1.set_ylabel("기온 (℃)", fontsize=11)
    a1.set_title("서울 일평균기온과 아우터 검색지수, 2016-01-01 ~ 2026-11-30", fontsize=12)
    a1.legend(loc="lower left", ncol=2, fontsize=10.5, frameon=True, framealpha=0.92, edgecolor="none")
    top = 0
    for it in ["패딩", "코트", "경량패딩"]:
        m = C.ma7_center(C.item_series(df, it))
        top = max(top, m.max())
        a2.plot(df.index, m, lw=0.8, color=style.ITEM_COLORS[it], label=it)
    a2.set_ylabel("검색지수(7일 평균)", fontsize=11)
    a2.set_ylim(0, top * 1.15)
    # 날씨와 무관한 '코트' 6월 급증 (스포츠 코트 등 동음이의어 추정, 시즌 창을 7/1 부터로 정한 이유)
    cj = C.ma7_center(C.item_series(df, "코트")).loc["2021-06-01":"2021-07-15"]
    a2.annotate(f"코트 {cj.idxmax():%Y-%m} 비계절 급증", xy=(cj.idxmax(), cj.max()),
                xytext=(cj.idxmax() - pd.Timedelta(days=900), top * 0.55), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    sp = df[df["패딩_spike"].astype(bool)]
    for d in sp.index:
        a2.annotate("", xy=(d, top * 1.05), xytext=(d, top * 1.13), arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    a2.text(sp.index[0] + pd.Timedelta(days=25), top * 1.08,
            f"패딩 이상치 {len(sp)}일: 평균에서 제외",
            fontsize=10.5, va="center")
    a2.legend(loc="upper right", ncol=1, fontsize=10.5)
    for a in (a1, a2): a.tick_params(labelsize=11)
    a2.xaxis.set_major_locator(mdates.YearLocator()); a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a2.set_xlabel("날짜", fontsize=11)
    fig.tight_layout()
    style.save(fig, "fig_timeseries")


def fig_season_overlay(st: pd.DataFrame):
    """시즌 겹쳐 그리기: x = 날짜(7/1~12/31), y = 바닥~최고 정규화 검색. 시즌은 연도 순 진하기."""
    items = ["가디건", "코트", "패딩"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    cmap = plt.get_cmap("Greys")
    for ax, it in zip(axes, items):
        for k, y in enumerate(C.SEASONS):
            g = st[(st.item == it) & (st.season == y)]
            ax.plot(g.dos, g.level, color=cmap(0.3 + 0.65 * k / 9), lw=0.9)
        ax.axhline(C.ONSET_PCT, color=style.ITEM_COLORS[it], ls="--", lw=1.2)
        ax.text(-60, C.ONSET_PCT + 0.03, "시작 기준 30%", fontsize=8, color="black")
        ax.set_xticks(MONTH_TICKS, [C.dos_to_mmdd(t) for t in MONTH_TICKS])
        ax.set_title(it)
        ax.set_xlabel("날짜 (월-일)")
        ax.set_ylim(-0.05, 1.1)
    axes[0].set_ylabel("정규화 검색 (여름 바닥 0, 시즌 최고 1)")
    axes[-1].plot([], [], color=cmap(0.3), label="2016"); axes[-1].plot([], [], color=cmap(0.95), label="2025")
    axes[-1].legend(loc="upper left", fontsize=8, title="시즌(옅을수록 과거)", title_fontsize=8)
    fig.suptitle("시즌 겹쳐 보기 (2016~2025, 7일 평균): 간절기 품목은 8월, 겨울 품목은 10월에 오르기 시작", y=1.02)
    fig.tight_layout()
    style.save(fig, "fig_season_overlay")


def fig_hinge_grid(st, h2: pd.DataFrame, curves, summ):
    """품목별 산점도 + 꺾인선 + LOWESS + 세 기온(바닥 이탈 / 검색 시작 / 검색 급증)."""
    order = list(h2.sort_values("surge_t", ascending=False).index)
    fig, axes = plt.subplots(3, 3, figsize=(13, 11.5), sharey=True)
    s = summ.set_index("item")
    for ax, item in zip(axes.flat, order):
        d = H2.rising_data(st, item)
        col = style.ITEM_COLORS[item]
        f = h2.loc[item]
        ts = s.loc[item, "onset_t7_median"]
        ax.scatter(d.t7, d.level, s=4, alpha=0.22, color=col, lw=0)
        ax.axvspan(f.surge_ci_lo, f.surge_ci_hi, color=col, alpha=0.18, lw=0, label="검색 급증 기온 95% CI")
        xx = np.linspace(d.t7.min(), d.t7.max(), 300)
        ax.plot(xx, C.hinge_predict(f, xx), color="black", lw=1.5, label="꺾인선 회귀")
        xs, ys = curves[item]
        ax.plot(xs, ys, color="#555555", lw=1.2, ls="--", label="LOWESS 곡선")
        ax.axvline(f.breakpoint, color="#999999", lw=1.0, ls="-.", label="꺾임점 (니트만 '포화', 나머지 '바닥 이탈')")
        ax.axvline(ts, color="black", lw=1.0, ls=":", label="검색 시작 기온(30%, 중앙값)")
        ax.axvline(f.surge_t, color=col, lw=1.8, label="검색 급증 기온(LOWESS 최대 기울기)")
        ax.text(0.03, 0.97, f"꺾임 {f.breakpoint:.1f}℃ ({f.hinge_type})\n시작 {ts:.1f}℃\n급증 {f.surge_t:.1f}℃",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
                bbox=dict(fc="white", ec="#999999", lw=0.6, pad=2))
        ax.set_title(f"{item}  (R² 직선 {f.r2_linear:.2f} → 꺾인선 {f.r2_hinge:.2f})", fontsize=10.5)
        ax.set_xlim(32, -8); ax.set_ylim(-0.1, 1.1)
        ax.set_xlabel(XL, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("정규화 검색 (여름 바닥 0, 시즌 최고 1)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("품목별 기온–검색 관계 (상승 구간 = 여름 바닥~시즌 최고, 2016~2025, 7일 평균)", y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    style.save(fig, "fig_hinge_grid")


def fig_bins(bins_all):
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharey=True)
    for ax, item in zip(axes.flat, C.ITEMS):
        bm = bins_all[item]
        ok = bm[bm["count"] >= 10].iloc[::-1]          # 표본 10일 이상, 따뜻한 구간 → 추운 구간
        ax.bar(range(len(ok)), ok["mean"], color=style.ITEM_COLORS[item], width=0.8)
        ax.set_xticks(range(len(ok)), ok.index, rotation=45, fontsize=8)
        ax.set_title(item); ax.set_xlabel("7일 평균기온 구간 (℃)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("구간 평균 정규화 검색")
    fig.suptitle("[학생 초안 방법] 5℃ 구간별 평균 검색 (상승 구간, 표본 10일 이상 구간만) — 5℃ 단위로만 말할 수 있다", y=1.0)
    fig.tight_layout()
    style.save(fig, "fig_bins")


LADDER_XLIM = (30, -2)      # 롱패딩 급증 CI 하한(약 −1℃)까지만 보이게
LADDER_LABEL_W = 8.5        # 라벨 글자 폭(℃ 눈금 기준 대략값)


def fig_ladder(md: pd.DataFrame):
    """시그니처 그림 '아우터 사다리': 품목마다 두 표시
       ○ 검색 시작 기온 (중앙값, 막대 = 10시즌 IQR)   ● 검색 급증 기온 (점, 막대 = 95% CI)"""
    d = md.sort_values("onset_t7_median").reset_index(drop=True)      # 아래 = 늦게(추울 때) 시작
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for i, r in d.iterrows():
        col = style.ITEM_COLORS[r["품목"]]
        y1, y2 = i + 0.17, i - 0.17
        ax.plot([r.onset_t7_q1, r.onset_t7_q3], [y1, y1], color=col, lw=5, alpha=0.45, solid_capstyle="round")
        ax.plot(r.onset_t7_median, y1, "o", mfc="white", mec=col, mew=2, ms=9, zorder=3)
        ax.plot([r.surge_ci_lo, r.surge_ci_hi], [y2, y2], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.surge_t, y2, "o", color=col, ms=9, mec="white", mew=1.2, zorder=3)
        # 숫자 라벨은 표시 바로 옆에 둔다: 추운 쪽에 자리가 있으면 오른쪽, 없으면(CI가 긴 품목) 따뜻한 쪽 왼쪽
        lab = f"시작 {r.onset_t7_median:.1f}℃ → 급증 {r.surge_t:.1f}℃"
        lo, hi = min(r.onset_t7_q1, r.surge_ci_lo), max(r.onset_t7_q3, r.surge_ci_hi)
        if lo - 0.7 - LADDER_LABEL_W > LADDER_XLIM[1]:
            ax.text(lo - 0.7, i, lab, va="center", ha="left", fontsize=12.5)
        else:
            ax.text(hi + 0.7, i, lab, va="center", ha="right", fontsize=12.5)
    ax.set_yticks(range(len(d)), d["품목"], fontsize=14)
    ax.set_xlim(*LADDER_XLIM)
    ax.set_xlabel(XL, fontsize=13)
    ax.tick_params(axis="x", labelsize=13)
    ax.plot([], [], "o", mfc="white", mec="black", mew=2, ms=8, label="검색 시작 기온 (중앙값, 막대 = 10시즌 IQR)")
    ax.plot([], [], "o", color="black", ms=8, label="검색 급증 기온 (가장 빠르게 느는 기온, 막대 = 95% CI)")
    ax.legend(loc="upper left", fontsize=12.5, bbox_to_anchor=(0, -0.11), ncol=1)
    ax.set_title("아우터 사다리: 검색 시작 기온과 검색 급증 기온", fontsize=14)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    style.save(fig, "fig_outerwear_ladder")


def fig_ccf(ccf: pd.DataFrame):
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
    for ax, item in zip(axes.flat, C.ITEMS):
        q = ccf[ccf.item == item]
        col = style.ITEM_COLORS[item]
        ax.fill_between(q.lag_days, q.ci_low, q.ci_high, color=col, alpha=0.25, lw=0, label="시즌 간 95% CI")
        ax.plot(q.lag_days, q.mean_corr, color=col, lw=2, marker="o", ms=3, label="10시즌 평균 상관")
        band = q.white_noise_band.iloc[0]
        ax.axhspan(-band, band, color="#DDDDDD", alpha=0.6, lw=0, label="±1.96/√N (무관할 때 범위)")
        ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6, ls=":")
        ax.set_title(item)
    for ax in axes[-1]:
        ax.set_xlabel("시차 (일)  ← 검색이 나중 · 검색이 먼저 →")
    for ax in axes[:, 0]:
        ax.set_ylabel("상관 (기온 변화 vs 검색 변화)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("교차상관: 하루 기온 변화와 하루 검색 변화 (시즌별 9/1~12/31 계산 후 평균, 2016~2025)", y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    style.save(fig, "fig_cross_correlation")


def fig_event(es: pd.DataFrame, n_events: int):
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True)
    for ax, item in zip(axes.flat, C.ITEMS):
        q = es[es.item == item]
        col = style.ITEM_COLORS[item]
        ax.fill_between(q.relative_day, q.ci_low, q.ci_high, color=col, alpha=0.25, lw=0)
        ax.plot(q.relative_day, q.mean_change_vs_day_minus1, color=col, lw=2, marker="o", ms=3)
        ax.axvline(0, color="black", ls="--", lw=0.8); ax.axhline(0, color="black", lw=0.6)
        ax.set_title(item)
    for ax in axes[-1]:
        ax.set_xlabel("한파일(0일)로부터 일수")
    for ax in axes[:, 0]:
        ax.set_ylabel("검색 변화 (-1일 대비, 정규화)")
    fig.suptitle(f"한파 사건 연구: 3일 평균기온 5℃ 이상 하락 {n_events}건 (9~12월, 2016~2025), 띠 = 사건 부트스트랩 95% CI", y=1.0)
    fig.tight_layout()
    style.save(fig, "fig_event_study")


def fig_holdout(cv: pd.DataFrame, hold: dict):
    from .holdout import MODELS, MODEL_KO
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    marks = {"calendar": ("s", "#888888"), "temperature": ("o", style.TEMP_COLOR), "combined": ("^", "#1F4E79")}
    for m, (mk, col) in marks.items():
        q = cv[cv.model == m]
        ax.scatter(q.actual_dos, q.predicted_dos, marker=mk, s=22, color=col, alpha=0.7, label=MODEL_KO[m], lw=0)
    lim = [cv.actual_dos.min() - 10, cv.actual_dos.max() + 10]
    ax.plot(lim, lim, color="black", lw=0.8)
    ticks = MONTH_TICKS[1:]
    ax.set_xticks(ticks, [C.dos_to_mmdd(t) for t in ticks]); ax.set_yticks(ticks, [C.dos_to_mmdd(t) for t in ticks])
    ax.set_xlabel("실제 검색 시작일"); ax.set_ylabel("예측 검색 시작일")
    ax.set_title("시즌 하나씩 빼기(LOSO) 예측: 9품목 × 10시즌")
    ax.legend(fontsize=9, loc="upper left")
    ax = axes[1]
    labels = ["LOSO\n10시즌", "2024", "2025"]
    vals = {m: [hold["LOSO_MAE_days"][m], hold["test_by_season_MAE_days"][2024][m], hold["test_by_season_MAE_days"][2025][m]]
            for m in MODELS}
    cols = {"calendar": "#888888", "temperature": style.TEMP_COLOR, "hybrid": "#C8A165", "combined": "#1F4E79"}
    w = 0.2
    for k, m in enumerate(MODELS):
        x = np.arange(3) + (k - 1.5) * w
        ax.bar(x, vals[m], width=w * 0.92, color=cols[m], label=MODEL_KO[m])
        for xi, v in zip(x, vals[m]):
            ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(3), labels)
    ax.set_ylabel("평균 절대오차 (일)")
    ax.set_title("시작일 예측 오차 (작을수록 좋음)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_ylim(0, max(max(v) for v in vals.values()) * 1.25)
    fig.tight_layout()
    style.save(fig, "fig_holdout")


def fig_holdout_anomaly(A: pd.DataFrame, at: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for it in C.ITEMS:
        q = A[A.item == it]
        ax.scatter(q.anomaly_c, -q.calendar_err, s=22, color=style.ITEM_COLORS[it], label=it, lw=0, alpha=0.85)
    r = at["actual_minus_calendar_vs_anomaly"]
    xx = np.linspace(A.anomaly_c.min(), A.anomaly_c.max(), 10)
    b0 = (-A.calendar_err).mean() - r["slope_days_per_c"] * A.anomaly_c.mean()
    ax.plot(xx, b0 + r["slope_days_per_c"] * xx, color="black", lw=1.2)
    ax.axhline(0, color="black", lw=0.5); ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("시작 무렵 30일 기온 편차 (℃, + = 평년보다 따뜻)")
    ax.set_ylabel("실제 - 달력 예측 (일, + = 늦게 시작)")
    lo, hi = r["slope_ci_season_cluster"]
    ax.set_title(f"따뜻한 해엔 늦게 시작: {r['slope_days_per_c']:.1f}일/℃ (95% CI {lo:.1f}~{hi:.1f})", fontsize=11)
    ax.legend(fontsize=7.5, ncol=3, loc="upper left")
    ax = axes[1]
    g = at["mae_by_anomaly_group"]
    labs = [f"평년 비슷\n(|편차|<{g['abs_anomaly_cut_c']:.1f}℃, n={g['normal']['n']})",
            f"이상기온\n(|편차|≥{g['abs_anomaly_cut_c']:.1f}℃, n={g['anomalous']['n']})"]
    cols = {"calendar": "#888888", "temperature": style.TEMP_COLOR, "combined": "#1F4E79"}
    names = {"calendar": "달력 규칙", "temperature": "기온 규칙", "combined": "결합 규칙"}
    for k, m in enumerate(["calendar", "temperature", "combined"]):
        v = [g["normal"][m], g["anomalous"][m]]
        x = np.arange(2) + (k - 1) * 0.26
        ax.bar(x, v, width=0.24, color=cols[m], label=names[m])
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.12, f"{vi:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(2), labs)
    ax.set_ylabel("평균 절대오차 (일)")
    ax.set_title("이상기온 해에 기온 규칙이 특별히 유리한가? (LOSO)", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    style.save(fig, "fig_holdout_anomaly")


def fig_onset_variability(var: pd.DataFrame, on: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    v = var.set_index("item").loc[C.ITEMS]
    x = np.arange(len(v))
    ax.bar(x - 0.2, v.onset_date_sd_days, width=0.38, color="#888888", label="시작 날짜의 표준편차 (일)")
    ax.bar(x + 0.2, v.onset_temp_sd_in_days, width=0.38, color=style.TEMP_COLOR,
           label="시작 기온의 표준편차 ÷ 그 무렵 냉각 속도 (일 환산)")
    ax.set_xticks(x, v.index, rotation=30)
    ax.set_ylabel("시즌 간 흔들림 (일)")
    ax.set_ylim(0, max(v.onset_date_sd_days.max(), v.onset_temp_sd_in_days.max()) * 1.3)
    ax.set_title("시작 날짜 vs 시작 기온: 어느 쪽이 해마다 더 일정한가")
    ax.legend(fontsize=8.5, loc="upper left")
    ax = axes[1]
    full = on[on.season.isin(C.SEASONS)]
    for it in C.ITEMS:
        q = full[full.item == it]
        ax.scatter(q.onset30_t7, q.onset30_dos, s=24, color=style.ITEM_COLORS[it], label=it, lw=0)
    ticks = MONTH_TICKS[1:]
    ax.set_yticks(ticks, [C.dos_to_mmdd(t) for t in ticks])
    ax.set_xlim(32, 4)
    ax.set_xlabel("검색 시작 기온 (℃, 가운데 7일 평균)")
    ax.set_ylabel("검색 시작일")
    ax.set_title("시즌×품목별 검색 시작일과 시작 기온 (2016~2025)")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    style.save(fig, "fig_onset_variability")


def run(ctx: dict, results: dict):
    style.setup()
    fig_timeseries(ctx["df"])
    fig_season_overlay(ctx["st"])
    fig_hinge_grid(ctx["st"], ctx["h2"], ctx["h2_curves"], ctx["h1_summary"])
    fig_bins(ctx["h2_bins"])
    fig_ladder(ctx["md"])
    fig_ccf(ctx["ccf"])
    fig_event(ctx["event_study"], len(ctx["events"]))
    fig_holdout(ctx["holdout_cv"], results["holdout"])
    fig_holdout_anomaly(ctx["anomaly_frame"], ctx["anomaly_tests"])
    fig_onset_variability(ctx["variability"], ctx["onsets"])
