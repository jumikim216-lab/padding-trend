"""[그림] 검색 급증 기온(LOWESS 곡선에서 1℃당 증가가 가장 큰 기온) 탐색 알고리즘 순서도.
2.5절 Step 5 코드(report/content/snippets/step5.py)와 src/analysis/threshold.py 의 계산 순서와 같다.
Run: .venv/bin/python -I src/viz/flowchart_threshold.py  ->  figures/viz_flowchart_threshold.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
from _common import Flow, YES, NO, INK

W, H = 16.0, 22.3
f = Flow(W, H, fs=11.5)
cx = 6.4
bw = 8.6
P = f.port

f.node("start", "terminal", cx, 0.7, 2.6, 0.9, "시작", weight="bold")
f.node("in", "io", cx, 2.2, 9.4, 1.15, "[입력] 품목 1개의 상승 구간 (10시즌)\nx = 7일 평균기온, y = 정규화 검색(level)")
f.node("init", "process", cx, 3.8, bw, 1.3, "LOWESS 곡선 맞추기 (frac = 0.3)\n→ 0.1℃ 눈금마다 곡선 높이")
f.node("fit", "process", cx, 5.6, bw, 1.45,
       "눈금마다 1℃ 추워질 때 증가량(기울기)\n계산 후 1℃ 폭으로 평활")
f.node("sse", "process", cx, 7.5, bw, 1.4, "최대값 ← -∞\nT ← 가장 낮은 내부 눈금 (양 끝 1℃ 넘게 안쪽만)")
f.node("d_min", "decision", cx, 9.6, 8.0, 2.0, "증가량(T) > 최대값 ?\n(같으면 먼저 본 낮은 기온 유지)")
f.node("save", "process", 13.4, 9.6, 4.2, 1.15, "급증 기온 ← T\n최대값 ← 증가량(T)")
f.node("inc", "process", cx, 11.75, bw, 0.95, "T ← T + 0.1℃ (한 눈금 더 따뜻한 쪽)")
f.node("d_last", "decision", cx, 13.8, 8.0, 2.0, "T > 가장 높은 내부 눈금 ?\n(마지막 눈금까지 확인)")
f.node("boot", "process", cx, 16.15, bw, 1.45,
       "부트스트랩: 10개 시즌을 복원추출 1000회\n표본마다 위 탐색을 다시 해서 급증 기온 기록")
f.node("ci", "process", cx, 18.1, bw, 1.4, "95% 신뢰구간\n= 급증 기온 1000개의 2.5% · 97.5% 백분위")
f.node("out", "io", cx, 19.95, 8.4, 1.05, "[출력] 검색 급증 기온과 95% 신뢰구간")
f.node("end", "terminal", cx, 21.4, 2.6, 0.9, "끝", weight="bold")

f.arrow([P("start", "b"), P("in", "t")])
f.arrow([P("in", "b"), P("init", "t")])
f.arrow([P("init", "b"), P("fit", "t")])
f.arrow([P("fit", "b"), P("sse", "t")])
f.arrow([P("sse", "b"), P("d_min", "t")])
f.arrow([P("d_min", "r"), P("save", "l")], label="예", label_at=0, label_dx=0.25, label_dy=-0.25,
        lcolor=YES)
r = P("save", "b")
f.arrow([r, (r[0], 10.95), (cx, 10.95)], head=True)
f.arrow([P("d_min", "b"), P("inc", "t")], label="아니오", label_at=0, label_dx=-0.2, label_dy=0.2, lcolor=NO, ha="right")
f.arrow([P("inc", "b"), P("d_last", "t")])
# 루프: 아니오 → 다음 T로 다시 fit
lx = 1.2
l = P("d_last", "l")
fit_l = P("d_min", "l")   # 반복은 판단(가장 가파른가?)으로 돌아간다
f.arrow([l, (lx, l[1]), (lx, fit_l[1]), fit_l], color="#1F4E79", lw=1.4,
        label="아니오", label_at=0, label_dx=-0.6, label_dy=-0.35, lcolor=NO, ha="center")
f.ax.text(lx - 0.3, (l[1] + fit_l[1]) / 2, "반복: 0.1℃씩 따뜻한 쪽으로",
          rotation=90, ha="center", va="center", fontsize=14, color="#1F4E79", zorder=6)
f.arrow([P("d_last", "b"), P("boot", "t")], label="예", label_at=0, label_dy=0.3, lcolor=YES)
f.arrow([P("boot", "b"), P("ci", "t")])
f.arrow([P("ci", "b"), P("out", "t")])
f.arrow([P("out", "b"), P("end", "t")])

f.save("viz_flowchart_threshold")
print("saved figures/viz_flowchart_threshold.png")
