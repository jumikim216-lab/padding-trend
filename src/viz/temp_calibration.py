"""[그림] 기온 보정이 필요한 이유: Open-Meteo(재분석) vs 서울 관측소 일평균 기온.
수치는 temperature_calibration.json 에서 읽는다.
Run: .venv/bin/python -I src/viz/temp_calibration.py  ->  figures/viz_temp_calibration.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PROC
import style

cal = json.load(open(PROC / "temperature_calibration.json", encoding="utf-8"))
t = cal["tavg"]
df = pd.read_csv(PROC / "merged_naver.csv", parse_dates=["date"])
obs = df[df.temp_source.isin(["station", "station+openmeteo_cal"])]   # tavg 관측값이 있는 날
assert len(obs) == t["n"], (len(obs), t["n"])
x, y = obs.tavg_openmeteo.to_numpy(), obs.tavg.to_numpy()
a, b = t["a"], t["b"]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16 / 2.54, 7.6 / 2.54),
                              gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.32))
ax.scatter(x, y, s=2, alpha=0.18, color="#555555", lw=0, rasterized=True)
lim = np.array([-20, 37])
ax.plot(lim, lim, ls="--", color="#999999", lw=1, label="y = x (차이 없음)")
ax.plot(lim, a + b * lim, color=style.TEMP_COLOR, lw=1.4, label=f"보정식 y = {a:.2f} + {b:.3f}x")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("Open-Meteo 일평균 기온 (℃, 보정 전)")
ax.set_ylabel("서울 관측소 일평균 기온 (℃)")
ax.legend(loc="upper left", fontsize=7.2, handlelength=1.6)
ax.text(0.97, 0.04,
        f"n = {t['n']:,}일 ({cal['overlap_start']} ~ {cal['overlap_end']})\n"
        f"r = {t['raw_r']:.3f},  R² = {t['r2']:.3f}\n잔차 표준편차 {t['resid_sd']:.2f}℃",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7, linespacing=1.4,
        bbox=dict(fc="white", ec="#CCCCCC", lw=0.6, pad=3))
ax.set_title("두 자료는 거의 일직선이지만", loc="left", fontsize=9.5)

d_raw = x - y
d_cal = (a + b * x) - y
bins = np.arange(-7, 5.01, 0.25)
ax2.hist(d_raw, bins=bins, color="#9E9E9E", alpha=0.75, label=f"보정 전 (평균 {d_raw.mean():+.2f}℃)")
ax2.hist(d_cal, bins=bins, color=style.TEMP_COLOR, alpha=0.55, label=f"보정 후 (평균 {d_cal.mean():+.2f}℃)")
ax2.axvline(0, color="#333333", lw=0.8)
ax2.axvline(t["raw_bias_om_minus_station"], color="#616161", lw=1, ls="--")
ax2.set_xlabel("Open-Meteo − 관측소 (℃)".replace("−", "-"))
ax2.set_ylabel("일수")
ax2.legend(loc="upper left", fontsize=7.2)
oos = t["oos"]
ax2.text(0.97, 0.62,
         f"시험 기간 {cal['split_date'][:4]}~ ({oos['n_test']:,}일)\n평균 절대오차\n"
         f"{oos['mae_raw']:.2f}℃ → {oos['mae_calibrated']:.2f}℃",
         transform=ax2.transAxes, ha="right", va="top", fontsize=7, linespacing=1.4,
         bbox=dict(fc="white", ec="#CCCCCC", lw=0.6, pad=3))
ax2.set_title(f"보정 전엔 평균 {abs(t['raw_bias_om_minus_station']):.2f}℃ 더 춥게 나온다", loc="left", fontsize=9.5)
for a_ in (ax, ax2):
    a_.tick_params(labelsize=7.5)
style.save(fig, "viz_temp_calibration")
print("saved figures/viz_temp_calibration.png")
