"""주별 네이버·Google 검색지수 비교와 출처 간 상관계수."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
import pandas as pd

from _common import PROC
import style

items = ["패딩", "코트", "머플러"]
gcols = {"패딩": "padding", "코트": "coat", "머플러": "muffler"}
n = pd.read_csv(PROC / "merged_naver_weekly.csv", parse_dates=["week_start"])
# Google weekly backbone is Sunday-start; aggregate its daily series to the
# same Monday-start convention used by Naver and by source_agreement.csv.
gd = pd.read_csv(PROC / "merged_google.csv", parse_dates=["date"])
gd["week_start"] = gd.date - pd.to_timedelta(gd.date.dt.weekday, unit="D")
g = gd.groupby("week_start", as_index=False)[list(set(gcols.values()))].mean()
agree = pd.read_csv(PROC / "source_agreement.csv").set_index("item")

fig, axes = plt.subplots(3, 1, figsize=(16 / 2.54, 12 / 2.54), sharex=True)
for ax, item in zip(axes, items):
    col = gcols[item]
    # Each source is on its own relative scale; normalize each weekly series to its own peak.
    j = n[["week_start", item]].merge(g[["week_start", col]], on="week_start", how="inner")
    nv = j[item] / j[item].max() * 100
    gv = j[col] / j[col].max() * 100
    ax.plot(j.week_start, nv, color=style.ITEM_COLORS[item], lw=0.9, label="네이버")
    ax.plot(j.week_start, gv, color="#4A7C59", lw=0.8, alpha=0.85, label="Google")
    r = agree.loc[item, "pearson_r"]
    ax.text(0.99, 0.88, f"원자료 주별 r = {r:.3f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
            bbox=dict(fc="white", ec="#D8DDE3", lw=0.5, pad=2))
    ax.set_ylabel("상대지수\n(자체 최대=100)", fontsize=8)
    ax.set_title(item, loc="left", color=style.ITEM_COLORS[item], fontsize=9)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=7)
axes[0].legend(loc="upper left", ncol=2, fontsize=7.5)
axes[-1].set_xlabel("주 시작일 (월요일)")
fig.suptitle("네이버와 Google의 주별 검색 흐름 비교", fontsize=11, fontweight="bold", y=1.01)
fig.text(0.5, 0.005, "각 출처의 주별 값을 해당 출처 내 최댓값으로 환산. 상관계수는 source_agreement.csv의 원자료 Pearson r.",
         ha="center", fontsize=7, color="#555555")
fig.tight_layout(rect=[0.04, 0.035, 0.99, 0.98])
style.save(fig, "viz_naver_vs_google")
print("saved figures/viz_naver_vs_google.png")
