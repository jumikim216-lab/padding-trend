"""[표] 데이터 명세표 (merged_naver.csv). 모든 수치는 CSV·JSON에서 직접 계산한다.
Run: .venv/bin/python -I src/viz/data_spec_table.py  ->  figures/viz_data_spec_table.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from _common import PROC
import style

ITEMS = ["패딩", "코트", "경량패딩", "트렌치코트", "니트", "롱패딩", "머플러", "플리스", "가디건"]
df = pd.read_csv(PROC / "merged_naver.csv", parse_dates=["date"])
q = json.load(open(PROC / "quality_naver.json", encoding="utf-8"))
cal = json.load(open(PROC / "temperature_calibration.json", encoding="utf-8"))

n = len(df)
d0, d1 = df.date.min().date(), df.date.max().date()
dup = int(df.date.duplicated().sum())
missing = len(pd.date_range(d0, d1).difference(df.date))
nan_total = int(df.isna().sum().sum())
src = df.temp_source.value_counts()
n_kma = int(src.get("kma_asos", 0))
assert n_kma == n, f"tavg 출처가 KMA ASOS 가 아닌 날 {n - n_kma}일"
t_nan = {c: int(df[c].isna().sum()) for c in ("tavg", "tmin", "tmax")}
t_nan_days = ", ".join(sorted({str(d.date()) for c in ("tmin", "tmax") for d in df.loc[df[c].isna(), "date"]}))
om_bias = json.load(open(PROC.parents[1] / "results" / "summary.json", encoding="utf-8"))["temperature_source"]["raw_openmeteo_bias_c"]
meta = q["search_meta"]
ratio = list(meta["anchor_ratios"].values())[0]
p99 = meta["index_base_p99_padding_raw"]
spk = {k: int(df[k + "_spike"].sum()) for k in ITEMS}
n_any = int(df.any_spike.sum())
raw_min = df[ITEMS].min().min()
zeros = int((df[ITEMS] == 0).sum().sum())
med_idx = df[[i + "_idx" for i in ITEMS]].median()


def rng(c, nd=1):
    return f"{df[c].min():.{nd}f} ~ {df[c].max():.{nd}f}"


period = f"{d0} ~ {d1}\n{n:,}행"
spike_txt = ", ".join(f"{k} {v}" for k, v in spk.items() if v)
rows = [
    # (변수명, 의미, 단위·형식, 출처, 기간·행 수, 비고)
    ("date", "관측 날짜 (병합 기준 키)", "날짜\nYYYY-MM-DD", "-", period,
     f"결측 날짜 {missing}, 중복 {dup}\n전체 NaN {nan_total}"),
    ("tavg", "일평균 기온", f"℃\n{rng('tavg')}", "기상청 ASOS\n서울(108)\n기상자료개방포털", period,
     f"KMA 관측 {n_kma:,}일 (100%)\n결측 {t_nan['tavg']}\n(Open-Meteo 재분석은 편향\n{om_bias:+.1f}℃ → 쓰지 않음)"),
    ("tmin / tmax", "일최저 / 일최고 기온", f"℃\n최저 {rng('tmin')}\n최고 {rng('tmax')}", "위와 같음", period,
     f"결측 tmin {t_nan['tmin']} · tmax {t_nan['tmax']}\n({t_nan_days})\n민감도 분석에만 사용"),
    ("temp_source", "기온 값의 출처 표시", "문자 (1종)", "전처리에서 생성", period,
     f"kma_asos {n_kma:,}일"),
    ("패딩 · 코트 · 경량패딩\n트렌치코트 · 니트\n롱패딩 · 머플러\n플리스 · 가디건\n(9개 열)",
     "품목별 네이버 검색\n상대지수 (원값)", f"실수, 요청 최대 = 100\n{raw_min:.4f} ~ 100",
     "네이버 데이터랩\n검색어트렌드\n엑셀 2세트\n(통합검색, 일간)",
     f"{d0} ~ {d1}\n{n:,}행 (원파일 3,988행,\n기온 없는 1일 제외)",
     f"세트2 → 세트1 기준 비율\n= {ratio:.6f} (재조정 불필요)\n0값 {zeros}개, 결측 0"),
    ("<품목>_idx", "패딩 기준 지수\n(9품목 공통 척도)", "실수\n100 ≈ 한겨울 패딩",
     "계산 열", period,
     f"품목 ÷ P99(패딩) × 100\nP99 = {p99} (이상치일 제외)\n중앙값 패딩 {med_idx['패딩_idx']:.1f} · 가디건 {med_idx['가디건_idx']:.1f}"),
    ("<품목>_spike\nany_spike", "이상치 날 표시", "참/거짓 (bool)", "계산 열", period,
     f"값 > 15일 중심 이동중앙값 × 10\n{spike_txt}\n→ 이상치 있는 날 {n_any}일 (값은 보존)"),
]
cols = ["변수명", "의미", "단위 · 형식", "출처", "기간 · 행 수", "비고 (결측 · 처리)"]
widths = [3.1, 2.75, 2.85, 2.85, 3.05, 4.25]  # cm

line_h = 0.42
row_h = [max(c.count("\n") + 1 for c in r) * line_h + 0.4 for r in rows]
head_h = 0.75
W = sum(widths)
H = head_h + sum(row_h)
fig = plt.figure(figsize=(W / 2.54, (H + 0.1) / 2.54))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H + 0.05, -0.05); ax.axis("off")

HEAD = style.ITEM_COLORS["패딩"]
xs = [0]
for w in widths:
    xs.append(xs[-1] + w)
ax.add_patch(Rectangle((0, 0), W, head_h, fc=HEAD, ec="none"))
for i, c in enumerate(cols):
    ax.text(xs[i] + 0.15, head_h / 2, c, color="white", fontsize=8, fontweight="bold", va="center")
y = head_h
for r_i, (r, h) in enumerate(zip(rows, row_h)):
    if r_i % 2 == 1:
        ax.add_patch(Rectangle((0, y), W, h, fc="#F3F6FA", ec="none"))
    for i, c in enumerate(r):
        ax.text(xs[i] + 0.15, y + h / 2, c, fontsize=7.2, va="center", ha="left",
                linespacing=1.45, fontweight="bold" if i == 0 else "normal",
                family="monospace" if False else None, color="#111111")
    y += h
    ax.plot([0, W], [y, y], color="#C9CED6", lw=0.6)
ax.plot([0, W], [0, 0], color=HEAD, lw=1.4)
ax.plot([0, W], [H, H], color=HEAD, lw=1.4)
style.save(fig, "viz_data_spec_table")
print("saved figures/viz_data_spec_table.png")
