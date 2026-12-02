"""[그림] merged_naver.csv 미리보기 (df.head() 5행 + df.tail() 2행, 주요 열), 노트북 출력 모양.
Run: .venv/bin/python -I src/viz/data_head.py  ->  figures/viz_data_head.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle, FancyBboxPatch

from _common import PROC
import style

df = pd.read_csv(PROC / "merged_naver.csv")
cols = ["date", "tavg", "tmin", "tmax", "temp_source", "패딩", "코트", "경량패딩", "니트",
        "패딩_idx", "코트_idx", "any_spike"]
show = pd.concat([df.head(5), df.tail(2)])[cols]


def fmt(v, c):
    if isinstance(v, (bool,)) or c == "any_spike":
        return str(bool(v))
    if isinstance(v, float):
        return f"{v:.2f}" if c.endswith("_idx") or c in ("tavg", "tmin", "tmax") else f"{v:.4f}"
    return str(v)


cells = [[str(i)] + [fmt(v, c) for v, c in zip(r, cols)] for i, r in zip(show.index, show.itertuples(index=False))]
cells.insert(5, ["…"] * (len(cols) + 1))
header = [""] + cols
widths = [0.9, 2.0, 1.05, 1.05, 1.05, 2.6, 1.25, 1.25, 1.45, 1.25, 1.45, 1.45, 1.6]
W = sum(widths) + 0.4
code_h, gap, rh = 0.75, 0.35, 0.5
nrow = len(cells) + 1
H = code_h + gap + nrow * rh + 0.75
fig = plt.figure(figsize=(W / 2.54, H / 2.54))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

# 입력 셀
ax.add_patch(FancyBboxPatch((0.2, 0.1), W - 0.4, code_h, boxstyle="round,pad=0,rounding_size=0.08",
                            fc="#F5F5F5", ec="#DDDDDD", lw=0.8))
ax.text(0.35, 0.1 + code_h / 2, "In [3]:", color="#303F9F", fontsize=7.5, va="center", family="monospace")
ax.text(1.75, 0.1 + code_h / 2,
        "df = pd.read_csv('merged_naver.csv');  pd.concat([df.head(5), df.tail(2)])[cols]",
        fontsize=7.5, va="center", family="monospace", color="#222222")
y0 = 0.1 + code_h + gap
ax.text(0.35, y0 + rh / 2, "Out[3]:", color="#D84315", fontsize=7.5, va="center", family="monospace")
x0 = 1.75 - widths[0]
xs = [x0]
for w in widths:
    xs.append(xs[-1] + w)
for r in range(nrow):
    y = y0 + r * rh
    row = header if r == 0 else cells[r - 1]
    if r > 0 and r % 2 == 0:
        ax.add_patch(Rectangle((x0, y), xs[-1] - x0, rh, fc="#F5F5F5", ec="none"))
    for i, t in enumerate(row):
        bold = r == 0 or i == 0
        num = i >= 1 and header[i] not in ("date", "temp_source")
        ax.text(xs[i + 1] - 0.1 if num else xs[i] + 0.1, y + rh / 2, t,
                ha="right" if num else "left", va="center", fontsize=7.2,
                fontweight="bold" if bold else "normal",
                color="#B71C1C" if t == "True" else "#222222")
ax.plot([x0, xs[-1]], [y0 + rh, y0 + rh], color="#888888", lw=0.8)
ax.text(x0 + 0.1, y0 + nrow * rh + 0.38, f"{len(df):,} rows × {df.shape[1]} columns  (표시: 주요 열 {len(cols)}개)",
        fontsize=7, va="center", color="#555555")
style.save(fig, "viz_data_head")
print("saved figures/viz_data_head.png")
