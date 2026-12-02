"""[그림] 검색 급증 기온(LOWESS 곡선에서 1℃당 증가가 가장 큰 기온) 탐색 알고리즘 순서도.
2.5절 Step 5 코드(report/content/snippets/step5.py)와 src/analysis/threshold.py 의 계산 순서와 같다.
Run: .venv/bin/python -I src/viz/flowchart_threshold.py  ->  figures/viz_flowchart_threshold.png
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # -I 실행 대비
from _common import Flow, YES, NO, INK

W, H = 16.0, 22.3
f = Flow(W, H, fs=8.5)
cx = 6.6
bw = 6.6
P = f.port

f.node("start", "terminal", cx, 0.7, 2.6, 0.9, "시작", weight="bold")
f.node("in", "io", cx, 2.2, 6.0, 1.0, "[입력] 품목 1개의 상승 구간 (10시즌)\nx = 7일 평균기온, y = 정규화 검색(level)")
f.node("init", "process", cx, 3.75, bw, 0.95, "LOWESS 곡선 맞추기 (frac = 0.3)\n→ 0.1℃ 눈금마다 곡선 높이")
f.node("fit", "process", cx, 5.6, bw, 1.45,
       "눈금마다 1℃ 추워질 때 증가량(기울기)\n계산 후 1℃ 폭으로 평활")
f.node("sse", "process", cx, 7.5, bw, 1.15, "최대값 ← -∞\nT ← 자료 최고기온 - 1℃ (양 끝 1℃ 제외)")
f.node("d_min", "decision", cx, 9.6, 6.2, 1.9, "증가량(T) > 최대값 ?\n(지금까지 가장 가파른가?)")
f.node("save", "process", 13.0, 9.6, 3.9, 1.15, "급증 기온 ← T\n최대값 ← 증가량(T)")
f.node("inc", "process", cx, 11.75, bw, 0.95, "T ← T - 0.1℃ (한 눈금 더 추운 쪽)")
f.node("d_last", "decision", cx, 13.8, 6.2, 1.9, "T < 자료 최저기온 + 1℃ ?\n(마지막 눈금까지 확인)")
f.node("boot", "process", cx, 16.15, bw, 1.45,
       "부트스트랩: 10개 시즌을 복원추출 1000회\n표본마다 위 탐색을 다시 해서 급증 기온 기록")
f.node("ci", "process", cx, 18.1, bw, 1.15, "95% 신뢰구간\n= 급증 기온 1000개의 2.5% · 97.5% 백분위")
f.node("out", "io", cx, 19.95, 6.0, 1.05, "[출력] 검색 급증 기온과 95% 신뢰구간")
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
lx = 1.0
l = P("d_last", "l")
fit_l = P("d_min", "l")   # 반복은 판단(가장 가파른가?)으로 돌아간다
f.arrow([l, (lx, l[1]), (lx, fit_l[1]), fit_l], color="#1F4E79", lw=1.4,
        label="아니오", label_at=0, label_dx=-0.25, label_dy=-0.3, lcolor=NO, ha="right")
f.ax.text(lx - 0.3, (l[1] + fit_l[1]) / 2, "반복: 0.1℃ 눈금을 따뜻한 쪽 → 추운 쪽으로 하나씩",
          rotation=90, ha="center", va="center", fontsize=7.8, color="#1F4E79", zorder=6)
f.arrow([P("d_last", "b"), P("boot", "t")], label="예", label_at=0, label_dy=0.3, lcolor=YES)
f.arrow([P("boot", "b"), P("ci", "t")])
f.arrow([P("ci", "b"), P("out", "t")])
f.arrow([P("out", "b"), P("end", "t")])

# 오른쪽 설명 메모
f.node("memo", "note", 13.0, 5.9, 4.6, 2.9,
       "왜 LOWESS인가?\n\n직선이나 꺾인선을 미리\n가정하지 않고 자료 모양을\n그대로 따라가서, 검색이\n가장 빨리 느는 곳을 찾는다.", fs=7.6)
f.node("memo2", "note", 13.0, 16.15, 4.6, 2.6,
       "왜 시즌 단위로 재표본?\n\n하루하루는 서로 닮아서\n(자기상관) 날 단위로 뽑으면\n신뢰구간이 너무 좁아진다.", fs=7.6)
f.ax.plot([cx + bw / 2, 13.0 - 2.3], [5.6, 5.6], ls=":", color="#999999", lw=0.9, zorder=1)
f.ax.plot([cx + bw / 2, 13.0 - 2.3], [16.15, 16.15], ls=":", color="#999999", lw=0.9, zorder=1)

f.save("viz_flowchart_threshold")
print("saved figures/viz_flowchart_threshold.png")
