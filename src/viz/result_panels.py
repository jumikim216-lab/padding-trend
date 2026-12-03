"""[그림] 결과 그래프 2칸 (결과 파일만 읽어 다시 그림, 새 계산 없음)
 (왼쪽) H3: 한파 전후 검색 변화 — 사전(−4→−1일)과 사후(−1→+3일) 평균 level 변화와 95% CI
        출처: results/tables/event_pre_post.csv
 (오른쪽) 검증: 품목별 LOSO 평균 절대오차 — 달력 규칙 대 결합 규칙
        출처: results/summary.json holdout.LOSO_MAE_by_item_days
품목 순서는 [표 4]와 같다(검색 시작 순위의 중앙값 순).
Run: .venv/bin/python -I src/viz/result_panels.py  ->  figures/viz_result_panels.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import ROOT
import style

ORDER = ["가디건", "트렌치코트", "니트", "플리스", "경량패딩", "코트", "패딩", "머플러", "롱패딩"]
H1_GROUP = {
    "가디건": 1, "트렌치코트": 1, "니트": 2, "플리스": 2, "코트": 2,
    "경량패딩": 3, "패딩": 4, "머플러": 4, "롱패딩": 4,
}
FS = 8.6
ev = pd.read_csv(ROOT / "results" / "tables" / "event_pre_post.csv", encoding="utf-8-sig").set_index("item").loc[ORDER]
summ = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
loso = summ["holdout"]["LOSO_MAE_by_item_days"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(16.3 / 2.54, 6.2 / 2.54), gridspec_kw={"wspace": 0.60})
y = np.arange(len(ORDER))[::-1]

# ---- (왼쪽) 사전·사후 변화
PRE, POST = "#E07A5F", "#1F4E79"
for col, ci, c, dy, lab in [("pre_change_day-4_to_-1", "pre_ci", PRE, 0.15, "사전 (-4→-1일)"),
                            ("post_change_day-1_to_+3", "post_ci", POST, -0.15, "사후 (-1→+3일)")]:
    m = ev[col].values
    lo = np.array([json.loads(v)[0] for v in ev[ci]])
    hi = np.array([json.loads(v)[1] for v in ev[ci]])
    a1.errorbar(m, y + dy, xerr=[m - lo, hi - m], fmt="o", ms=4, color=c, ecolor=c, elinewidth=1.2,
                capsize=0, label=lab, zorder=3)
a1.axvline(0, color="#333333", lw=0.8, zorder=2)
a1.set_yticks(y, ORDER, fontsize=FS)
a1.set_xlabel("한파 전후 level 변화 (평균, 95% CI)", fontsize=FS)
a1.set_title("H3: 한파 직전에는 오르지 않았다", fontsize=FS + 0.6, loc="left", pad=17)
a1.tick_params(axis="x", labelsize=FS - 0.4)
a1.legend(fontsize=FS - 0.6, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2,
           columnspacing=0.8, borderaxespad=0.1)
a1.set_ylim(-0.6, len(ORDER) - 0.4)
a1.grid(axis="y", visible=False)

# ---- (오른쪽) 품목별 LOSO 오차: 달력 대 결합
CAL, COMB = "#8A8A8A", "#4FA3C7"
cal = np.array([loso[i]["calendar"] for i in ORDER])
comb = np.array([loso[i]["combined"] for i in ORDER])
for yy, c1, c2 in zip(y, cal, comb):
    a2.plot([c1, c2], [yy, yy], color="#CCCCCC", lw=2.2, zorder=1, solid_capstyle="round")
a2.scatter(cal, y, s=26, color=CAL, zorder=3, label="달력 (예년 시작일 중앙값)")
a2.scatter(comb, y, s=26, color=COMB, marker="D", zorder=4, label="결합 (허용 기간+기온 신호)")
a2.set_yticks(y, [f"{i} ({H1_GROUP[i]}그룹)" for i in ORDER], fontsize=FS)
a2.set_xlabel("LOSO 평균 절대오차 (일, 작을수록 좋음)", fontsize=FS)
a2.set_title("검증: 품목별 LOSO 오차(달력 대 결합)", fontsize=FS + 0.6, loc="left", pad=28)
a2.tick_params(axis="x", labelsize=FS - 0.4)
a2.set_xlim(3, 13)
a2.legend(fontsize=FS - 0.6, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2,
           labelspacing=0.15, borderaxespad=0.1)
i0 = ORDER.index("가디건")
if cal[i0] == comb[i0]:
    a2.text(comb[i0] + 0.35, y[i0], "달력 = 결합", va="center", fontsize=FS - 0.8, color="#555555")
a2.set_ylim(-0.6, len(ORDER) - 0.4)
a2.grid(axis="y", visible=False)

style.save(fig, "viz_result_panels")
print("saved figures/viz_result_panels.png")
