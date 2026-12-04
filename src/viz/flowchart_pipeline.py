'''전체 분석 순서도.

두 경로(일별·7일 평균)가 모두 'H1~H4 가설 판정' 상자로 모인 뒤 MD 캘린더(출력)와 '끝'으로 이어진다.
보고서 배치 폭 15.5cm 에서 가장 작은 글자(화살표 표시 8.7pt)도 8pt 이상이 되도록 캔버스를 15.5 × 9.05cm 로 둔다.
'''
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Flow, YES, NO

f = Flow(15.5, 9.05, fs=9.2)
port = f.port

# 1행: 입력 → 병합 → 척도 점검(판단)
Y1 = 0.85
f.node("start", "terminal", 0.6, Y1, 1.0, 0.65, "시작")
f.node("input", "io", 3.25, Y1, 3.05, 1.05, "네이버 엑셀 2세트\n서울 ASOS 기온")
f.node("merge", "process", 6.81, Y1, 2.8, 1.05, "공통어로 척도 보정\n날짜 기준 병합·저장")
f.node("check", "decision", 10.61, Y1, 4.2, 1.5, "비율과 1의\n차이 < 0.01?")
f.node("stop", "terminal", 14.65, Y1, 1.6, 0.7, "실행 중단")
for left, right in [("start", "input"), ("input", "merge"), ("merge", "check")]:
    f.arrow([port(left, "r"), port(right, "l")])
cx_r, stop_l = port("check", "r")[0], port("stop", "l")[0]
f.arrow([port("check", "r"), port("stop", "l")], label="아니오",
        label_dx=(stop_l - cx_r) / 2, label_dy=-0.27, ha="center", lcolor=NO)

# 2~3행: 이상치 표시 → 공통 기준
f.node("mask", "process", 10.61, 2.3, 5.85, 0.76, "15일 중앙값(양수)의 10배 초과 → 결측 처리")
f.arrow([port("check", "b"), port("mask", "t")], label="예", label_dx=0.15, label_dy=0.15, lcolor=YES)
f.node("base", "process", 7.75, 3.47, 6.0, 0.95, "공통 기준 · 가운데 7일 검색평균으로\n시즌별 여름 바닥과 시즌 최고 산출")
f.arrow([port("mask", "b"), (10.61, 2.85), (7.75, 2.85), port("base", "t")])

# 4행: 두 경로
f.node("daily", "process", 3.9, 5.12, 6.5, 1.60,
       "일별 경로 · 일평균기온과 일별 검색 level\nH3 일별 차분의 교차상관과 한파 전후 변화\nH4 첫 한파와 이후 한파의 사건 반응 비교")
f.node("smooth", "process", 11.6, 5.12, 6.75, 1.60,
       "7일 평균 경로 · 가운데 7일 평균 검색·기온\nH1 시작일 순위 · H2 시작·급증 기온\nH4 보조 회귀 · 평활 level과 최근 3일 냉각량")
for branch, x in [("daily", 3.9), ("smooth", 11.6)]:
    f.arrow([port("base", "b"), (7.75, 4.15), (x, 4.15), port(branch, "t")])

# 5행: 검증(오른쪽)과 두 경로가 모이는 가설 판정(왼쪽)
f.node("validate", "process", 11.6, 6.85, 6.75, 1.08,
       "그날까지의 7일 평균기온으로 출시일 예측\nLOSO 10시즌·2024~25 홀드아웃으로 규칙 비교")
f.arrow([port("smooth", "b"), port("validate", "t")])
f.node("judge", "process", 3.9, 6.85, 4.4, 1.08, "H1~H4 가설 판정\nMD 시사점 정리")
f.arrow([port("daily", "b"), port("judge", "t")])
f.arrow([port("validate", "l"), port("judge", "r")])

# 6행: 규칙 적용 → 캘린더(출력) → 끝
f.node("apply", "process", 11.6, 8.30, 5.7, 0.76, "9품목에 결합 규칙 적용 · 품목별 근거 등급")
f.node("output", "io", 3.9, 8.30, 3.9, 0.87, "MD 출시·프로모션 캘린더")
f.node("end", "terminal", 0.75, 8.30, 1.0, 0.65, "끝")
f.arrow([port("validate", "b"), port("apply", "t")])
f.arrow([port("apply", "l"), port("output", "r")])
f.arrow([port("judge", "b"), port("output", "t")])
f.arrow([port("output", "l"), port("end", "r")])

f.save("viz_flowchart_pipeline")
