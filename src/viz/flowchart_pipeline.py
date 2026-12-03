"""[그림] 전체 분석 순서도 (표준 기호: 타원=시작/끝, 평행사변형=입력/출력, 사각형=처리, 마름모=판단).
가로로 세 줄을 지그재그(→, ←, →)로 읽도록 배치해, 본문 폭(약 16cm)에 넣어도 글자가 8pt 이상이 되게 했다.
Run: .venv/bin/python -I src/viz/flowchart_pipeline.py  ->  figures/viz_flowchart_pipeline.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
from matplotlib.patches import FancyBboxPatch

from _common import Flow, YES, NO
import style

W, H = 16.5, 8.1
f = Flow(W, H, fs=9.6)
P = f.port

# ---------------- 1줄: 입력 → 읽기·보정 → 비율 판단 → 병합 (왼쪽 → 오른쪽)
y1 = 1.25
f.node("start", "terminal", 0.65, y1, 1.1, 0.7, "시작", weight="bold")
f.node("in1", "io", 3.55, 0.62, 3.9, 1.15, "네이버 검색어트렌드\n엑셀 2세트 (9품목·일간)")
f.node("in2", "io", 3.55, 1.88, 3.9, 0.95, "기상청 ASOS\n서울(108) 일별 기온")
f.node("read", "process", 7.45, y1, 3.2, 1.65, "엑셀 읽기·날짜 정리\n공통어 '패딩' 비율로\n세트 2 척도 보정")
f.node("d_anchor", "decision", 11.0, y1, 3.5, 2.1, "비율과 1의 차이\n< 0.01?")
f.node("stop", "process", 11.0, 2.95, 3.3, 0.6, "실행 중단 (척도 재확인)")
f.node("merge", "process", 14.4, y1, 2.4, 1.0, "날짜 기준\n병합")

jx0, jx = 1.4, 5.68
f.arrow([P("start", "r"), (jx0, y1), (jx0, 0.62), P("in1", "l")])
f.arrow([(jx0, y1), (jx0, 1.88), P("in2", "l")])
f.arrow([P("in1", "r"), (jx, 0.62), (jx, y1), P("read", "l")])
f.arrow([P("in2", "r"), (jx, 1.88), (jx, y1)], head=False)
f.arrow([P("read", "r"), P("d_anchor", "l")])
f.arrow([P("d_anchor", "r"), P("merge", "l")], label="예", label_at=0, label_dx=0.12, label_dy=-0.24,
        lcolor=YES)
f.arrow([P("d_anchor", "b"), P("stop", "t")], label="아니오", label_at=0, label_dx=0.14, label_dy=0.1,
        lcolor=NO)

# ---------------- 2줄: 이상치 판단 → 정규화 → 가설별 분석 (오른쪽 → 왼쪽)
y2 = 4.35
f.node("d_spike", "decision", 14.4, y2, 3.4, 1.9, "15일 중앙값\n×10 초과?")
f.node("flag", "process", 14.4, 6.11, 2.7, 1.0, "이상치 표시\n분석값 NaN 처리")
f.node("smooth", "process", 9.15, y2, 4.5, 1.55, "7일 평균 · 7/1~12/31\n시즌별 정규화\n여름 바닥 0 · 시즌 최고 1")
gx0, gx1, gy0, gy1 = 0.3, 6.5, 3.15, 5.6
f.ax.add_patch(FancyBboxPatch((gx0, gy0), gx1 - gx0, gy1 - gy0, boxstyle="round,pad=0,rounding_size=0.15",
                              fc="#FAFAFA", ec="#888888", lw=0.9, ls="--", zorder=1))
f.ax.text(gx0 + 0.15, gy0 + 0.27, "가설별 분석", fontsize=9.6, color="#555555", va="center", zorder=5)
hx, hy = [1.85, 4.95], [4.1, 5.0]
labels = [("H1", "시작일 순위"), ("H2", "시작·급증 기온"), ("H3", "선행·후행"), ("H4", "첫 한파 효과")]
for i, (hname, txt) in enumerate(labels):
    x, y = hx[i % 2], hy[i // 2]
    f.node(f"h{i}", "process", x, y, 2.85, 0.72, "")
    f.ax.text(x - 1.28, y, hname, ha="left", va="center", fontsize=9.6, fontweight="bold",
              color=style.ITEM_COLORS["패딩"], zorder=5)
    f.ax.text(x + 0.3, y, txt, ha="center", va="center", fontsize=9.6, zorder=5)

f.arrow([P("merge", "b"), P("d_spike", "t")])
f.arrow([P("d_spike", "l"), P("smooth", "r")], label="아니오", label_at=0, label_dx=-0.12, label_dy=-0.28,
        lcolor=NO, ha="right")
f.arrow([P("d_spike", "b"), P("flag", "t")], label="예", label_at=0, label_dx=0.17, label_dy=0.14, lcolor=YES)
fl = P("flag", "l")
f.arrow([fl, (P("smooth", "b")[0], fl[1]), P("smooth", "b")])
f.arrow([P("smooth", "l"), (gx1, y2)])

# ---------------- 3줄: 검증 → 결합 적용·근거 등급 → 캘린더 (왼쪽 → 오른쪽)
y3 = 7.2
f.node("holdout", "process", 3.4, y3, 6.1, 1.1,
       "검증: LOSO 10시즌 + 2024·2025 홀드아웃\n달력 · 기온 · 결합 규칙의 시작일 오차 비교")
f.node("apply", "process", 9.0, y3, 3.5, 1.3, "9품목 결합 적용\n품목별 근거 등급 판정")
f.node("out", "io", 13.2, y3, 3.1, 1.05, "[출력] MD 출시·\n프로모션 캘린더")
f.node("end", "terminal", 15.75, y3, 1.0, 0.7, "끝", weight="bold")

f.arrow([(3.4, gy1), P("holdout", "t")])
f.arrow([P("holdout", "r"), P("apply", "l")])
f.arrow([P("apply", "r"), P("out", "l")])
f.arrow([P("out", "r"), P("end", "l")])

f.save("viz_flowchart_pipeline")
print("saved figures/viz_flowchart_pipeline.png")
