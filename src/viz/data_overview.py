"""[그림] 2016–2026 데이터 한눈에 보기 (기술 통계용, 분석 결과 아님).
위: 서울 일평균 기온(7일 이동평균). 가운데: 패딩 원값(일간, 로그축)과 2016-11-01 급증.
아래: 나머지 8품목 원값(7일 이동평균, 로그축) 작은 그림.
Run: .venv/bin/python -I src/viz/data_overview.py  ->  figures/viz_data_overview.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter, LogLocator

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

from _common import PROC
import style

df = pd.read_csv(PROC / "merged_naver.csv", parse_dates=["date"]).set_index("date")
OTHERS = ["트렌치코트", "가디건", "니트", "코트", "플리스", "경량패딩", "머플러", "롱패딩"]

fig = plt.figure(figsize=(16 / 2.54, 21 / 2.54))
outer = GridSpec(3, 1, figure=fig, height_ratios=[1.25, 1.35, 4.3], hspace=0.42)
inner = outer[2].subgridspec(4, 2, hspace=0.22, wspace=0.12)
yr = mdates.YearLocator()
yfmt = mdates.DateFormatter("%y")

# 1) 기온
ax = fig.add_subplot(outer[0])
ax.plot(df.index, df.tavg, color=style.TEMP_COLOR, lw=0.4, alpha=0.35, label="일평균")
ax.plot(df.index, df.tavg.rolling(7, center=True).mean(), color=style.TEMP_COLOR, lw=1.0,
        label="7일 이동평균")
ax.axhline(0, color="#999999", lw=0.6)
ax.set_ylabel("기온 (℃)")
ax.set_title("서울 일평균 기온", loc="left", fontsize=10)
ax.legend(loc="upper right", fontsize=7.5, ncol=2, bbox_to_anchor=(1, 1.22))
ax.xaxis.set_major_locator(yr); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.tick_params(labelsize=7.5)
ax.set_xlim(df.index.min(), df.index.max())

# 2) 패딩 원값 (로그)
ax2 = fig.add_subplot(outer[1], sharex=ax)
c = style.ITEM_COLORS["패딩"]
ax2.plot(df.index, df["패딩"], color=c, lw=0.5)
ax2.set_yscale("log"); ax2.yaxis.set_major_formatter(PLAIN)
ax2.set_ylabel("검색 상대지수\n(원값, 로그축)")
ax2.set_title("패딩 네이버 검색 (일간 원값)", loc="left", fontsize=10)
peak = pd.Timestamp("2016-11-01")
ax2.annotate("2016-11-01 첫 한파 + 검색 폭증\n(값 100 = 평소의 약 46배)",
             xy=(peak, df.loc[peak, "패딩"]), xytext=(pd.Timestamp("2018-03-01"), 40),
             fontsize=7.8, va="center", color="#B71C1C",
             arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=0.9))
ax2.tick_params(labelsize=7.5)
plt.setp(ax2.get_xticklabels(), visible=True)

# 3) 나머지 8품목
axes = []
for k, item in enumerate(OTHERS):
    a = fig.add_subplot(inner[k // 2, k % 2], sharex=ax,
                        sharey=axes[0] if axes else None)
    s = df[item].rolling(7, center=True).mean()
    a.plot(df.index, s, color=style.ITEM_COLORS[item], lw=0.7)
    a.set_yscale("log"); a.yaxis.set_major_locator(LogLocator(numticks=5)); a.yaxis.set_major_formatter(PLAIN)
    a.text(0.01, 0.97, item, transform=a.transAxes, fontsize=8.5, fontweight="bold",
           va="top", color=style.ITEM_COLORS[item],
           bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    a.xaxis.set_major_locator(yr); a.xaxis.set_major_formatter(yfmt)
    a.tick_params(labelsize=7)
    if k % 2 == 1:
        plt.setp(a.get_yticklabels(), visible=False)
    axes.append(a)
axes[0].set_ylim(0.002, 30)
for k, a in enumerate(axes):
    if k < 6:
        plt.setp(a.get_xticklabels(), visible=False)
axes[0].set_title("나머지 8품목 (같은 세로축 · 원값 · 로그축)", loc="left", fontsize=10, pad=8)
fig.text(0.04, 0.3, "검색 상대지수 (7일 이동평균, 로그축)", rotation=90, va="center", fontsize=9)
fig.text(0.5, 0.06, "연도 (’16 = 2016)", ha="center", fontsize=8.5)
style.save(fig, "viz_data_overview")
print("saved figures/viz_data_overview.png")
