"""[그림] 전체 분석 순서도 (표준 기호: 타원=시작/끝, 평행사변형=입력/출력, 사각형=처리, 마름모=판단).
Run: .venv/bin/python -I src/viz/flowchart_pipeline.py  ->  figures/viz_flowchart_pipeline.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
from _common import Flow, YES, NO, INK
import style

W, H = 16.0, 22.6
f = Flow(W, H, fs=8.5)
cx = 7.2          # 본류 x 중심
side = 13.4       # 오른쪽 곁가지 x 중심

f.node("start", "terminal", cx, 0.7, 2.6, 0.9, "시작", weight="bold")

f.node("in1", "io", cx - 3.3, 2.35, 5.4, 1.35,
       "[입력] 네이버 데이터랩 엑셀 2세트\n9품목 · 일간 2016–2026")
f.node("in2", "io", cx + 3.3, 2.35, 5.0, 1.35,
       "[입력] 기상청 ASOS 서울(108)\n일별 기온")
f.node("read", "process", cx, 4.25, 5.6, 0.95, "엑셀 읽기 · 날짜 형식 정리")

f.node("d_anchor", "decision", cx, 6.05, 5.6, 1.75, "두 세트의 기준(패딩)\n비율 = 1 ?")
f.node("rescale", "process", side, 6.05, 3.6, 1.15, "기준 재조정\n(세트2 × 비율)")
f.node("merge", "process", cx, 8.0, 5.6, 0.95, "날짜 기준으로 병합")

f.node("d_spike", "decision", cx, 9.8, 5.6, 1.75, "이상치?\n(평소의 10배 초과)")
f.node("flag", "process", side, 9.8, 3.6, 1.15, "이상치 표시\n평균에서만 제외")
f.node("smooth", "process", cx, 11.75, 6.4, 1.15, "7일 이동평균 · 시즌 창 7/1–12/31\n여름 바닥 = 0, 시즌 최고 = 1 정규화")

# 분석 4갈래
by = 14.0
bw, bh = 3.3, 1.85
gap = 3.55
xs = [cx - 1.5 * gap, cx - 0.5 * gap, cx + 0.5 * gap, cx + 1.5 * gap]
labels = [
    ("H1", "검색 시작일 순서\nKendall W"),
    ("H2", "시작 기온 · 급증 기온\nLOWESS 최대 기울기"),
    ("H3", "선행 · 후행\n교차상관 · 이벤트 분석"),
    ("H4", "첫 한파 효과\n시기 보정 회귀"),
]
for i, (x, (h, t)) in enumerate(zip(xs, labels)):
    f.node(f"h{i}", "process", x, by, bw, bh, "")
    f.ax.text(x, by - 0.5, h, ha="center", va="center", fontsize=9.5, fontweight="bold",
              color=style.ITEM_COLORS["패딩"], zorder=5)
    f.ax.text(x, by + 0.28, t, ha="center", va="center", fontsize=8, linespacing=1.35, zorder=5)

f.node("holdout", "process", cx, 16.45, 6.4, 1.15,
       "검증: LOSO 10시즌 + 2024·2025 홀드아웃\n달력 · 기온 · 혼합 · 결합 규칙 비교")
f.node("d_err", "decision", cx, 18.4, 6.4, 1.9, "예측 오차가\n달력 기준보다 작은가?")
f.node("revise", "process", side, 18.4, 3.6, 1.15, "변수 · 구간 재검토\n(한계로 기록)")
f.node("out", "io", cx, 20.3, 6.0, 1.05, "[출력] MD 출시 · 프로모션 캘린더")
f.node("end", "terminal", cx, 21.75, 2.6, 0.9, "끝", weight="bold")

P = f.port
# 시작 → 입력 2개
s = P("start", "b")
f.arrow([s, (s[0], 1.38), (f.nodes["in1"][0], 1.38), P("in1", "t")])
f.arrow([(s[0], 1.38), (f.nodes["in2"][0], 1.38), P("in2", "t")])
# 입력 → 읽기
f.arrow([P("in1", "b"), (f.nodes["in1"][0], 3.45), (cx, 3.45), P("read", "t")])
f.arrow([P("in2", "b"), (f.nodes["in2"][0], 3.45), (cx, 3.45)], head=False)
f.arrow([P("read", "b"), P("d_anchor", "t")])
# 기준 판단
f.arrow([P("d_anchor", "b"), P("merge", "t")], label="예", label_at=0, label_dy=0.3, color=INK, lcolor=YES)
f.arrow([P("d_anchor", "r"), P("rescale", "l")], label="아니오", label_at=0, label_dx=0.15,
        label_dy=-0.25, lcolor=NO)
r = P("rescale", "b")
f.arrow([r, (r[0], 8.0), P("merge", "r")])
f.arrow([P("merge", "b"), P("d_spike", "t")])
# 이상치 판단
f.arrow([P("d_spike", "b"), P("smooth", "t")], label="아니오", label_at=0, label_dy=0.3, lcolor=NO)
f.arrow([P("d_spike", "r"), P("flag", "l")], label="예", label_at=0, label_dx=0.2, label_dy=-0.25,
        lcolor=YES)
r = P("flag", "b")
f.arrow([r, (r[0], 11.75), P("smooth", "r")])
# 4갈래
s = P("smooth", "b")
fy = 12.7
f.ax.plot([xs[0], xs[-1]], [fy, fy], color=INK, lw=1.0, zorder=2)
f.ax.plot([s[0], s[0]], [s[1], fy], color=INK, lw=1.0, zorder=2)
for i, x in enumerate(xs):
    f.arrow([(x, fy), P(f"h{i}", "t")])
# 합류
jy = 15.4
f.ax.plot([xs[0], xs[-1]], [jy, jy], color=INK, lw=1.0, zorder=2)
for i, x in enumerate(xs):
    f.ax.plot([x, x], [P(f"h{i}", "b")[1], jy], color=INK, lw=1.0, zorder=2)
f.arrow([(cx, jy), P("holdout", "t")])
f.arrow([P("holdout", "b"), P("d_err", "t")])
# 오차 판단
f.arrow([P("d_err", "b"), P("out", "t")], label="예", label_at=0, label_dy=0.25, lcolor=YES)
f.arrow([P("d_err", "r"), P("revise", "l")], label="아니오", label_at=0, label_dx=0.15,
        label_dy=-0.25, lcolor=NO)
r = P("revise", "r")
lx_ = 15.55
f.arrow([r, (lx_, r[1]), (lx_, fy), (xs[-1], fy)], color="#777777")
f.ax.text(lx_ + 0.28, (fy + r[1]) / 2, "다시 분석", rotation=270, ha="center", va="center",
          fontsize=7.5, color="#777777", zorder=6)
f.arrow([P("out", "b"), P("end", "t")])

# 범례
lx, ly = 0.3, 21.25
f.ax.text(lx, ly, "기호", fontsize=7.5, fontweight="bold", va="center")
f.ax.text(lx, ly + 0.45, "타원 시작·끝   평행사변형 입력·출력\n사각형 처리   마름모 판단",
          fontsize=7, va="top", color="#555555", linespacing=1.5)

f.save("viz_flowchart_pipeline")
print("saved figures/viz_flowchart_pipeline.png")
