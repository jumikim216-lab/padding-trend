"""
자동 점검(assertion test) — run_all.py 가 분석 전·후에 실행한다.
하나라도 틀리면 AssertionError 로 멈춘다. '숫자가 그럴듯해 보이는지'가 아니라
'정의대로 계산되었는지'를 기계적으로 확인하는 장치다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as C


def test_date_conversion():
    """(결함 a 재발 방지) 시즌 일수(dos) ↔ 달력 날짜 변환."""
    assert C.dos_to_mmdd(0) == "09-01"
    assert C.dos_to_mmdd(30) == "10-01"
    assert C.dos_to_mmdd(-1) == "08-31"
    assert C.dos_to_mmdd(121) == "12-31"
    assert C.dos_to_korean(47) == "10월 18일"
    assert C.date_to_dos("2016-10-28") == 57 and C.date_to_dos("2024-10-28") == 57   # 윤년과 무관
    # 여러 해 날짜의 중앙값은 dos 로 계산해야 한다: 10-28 과 10-17 의 중앙값은 10월 하순 근처
    ds = [C.date_to_dos(d) for d in ["2016-10-28", "2025-10-17"]]
    assert C.dos_to_mmdd(np.median(ds)) in ("10-22", "10-23")


def test_holm():
    p = C.holm([0.01, 0.04, 0.03])
    assert np.allclose(p, [0.03, 0.06, 0.06])


def test_hinge_recovers_known_breakpoint():
    """가짜(합성) 자료로 꺾인선 회귀가 알려진 T*=10 을 되찾는지 확인 (실제 분석 자료 아님)."""
    rng = np.random.default_rng(0)
    T = rng.uniform(-5, 30, 2000)
    y = 0.1 + 0.005 * (30 - T) + 0.05 * np.maximum(0, 10 - T) + rng.normal(0, 0.02, 2000)
    f = C.fit_hinge(T, y)
    assert abs(f["breakpoint"] - 10) < 0.5, f["breakpoint"]


def run_pre():
    test_date_conversion(); test_holm(); test_hinge_recovers_known_breakpoint()


def run_post(ctx: dict):
    """분석 결과에 대한 점검."""
    on, md = ctx["onsets"], ctx["md"]
    full = on[on.season.isin(C.SEASONS)]
    # 모든 품목·시즌에 시작일이 있어야 하고, 왼쪽 잘림이 없어야 한다
    assert full.onset30_dos.notna().all(), "시작일이 없는 시즌-품목이 있음"
    assert not full.onset30_censored.any(), "왼쪽 잘림(창 시작 직후 시작) 사례가 있음"
    # 시작일은 반드시 여름 바닥 이후, 최고점 이전
    assert (pd.to_datetime(full.onset30_date) >= pd.to_datetime(full.trough_date)).all()
    assert (pd.to_datetime(full.onset30_date) <= pd.to_datetime(full.peak_date)).all()
    # MD 캘린더 날짜: 중앙값이 범위 안에 있고 범위가 뒤집히지 않았는지
    assert (md.onset_dos_min <= md.onset_dos_median).all() and (md.onset_dos_median <= md.onset_dos_max).all()
    for s in md["시작 날짜(중앙값, 범위)"]:
        med, rng_ = s.split(" (")
        lo, hi = rng_.rstrip(")").split("~")
        assert lo <= med <= hi, s          # 'MM-DD' 문자열은 같은 해 안에서 사전순 = 날짜순
        assert lo >= "07-01", s
    # (결함 d 재발 방지) 상승 구간 꺾인선의 아래쪽 기울기는 '증가'여야 한다(음수면 정점 후 감소가 섞인 것).
    # 처음 버전은 꺾임점 아래 기울기가 반대 부호(= 정점 후 감소)였는데 '급증'이라고 불렀다.
    assert (ctx["h2"]["rise_per_C_colder_below"] > 0).all(), "꺾임점 아래에서 검색이 줄어듦(정점 이후 자료 혼입)"
    # 꺾임 종류 표시가 기울기와 일치하는지
    h = ctx["h2"]
    assert ((h.hinge_type == "바닥 이탈") == (h.rise_per_C_colder_below > h.rise_per_C_colder_above)).all()
    # 시작 기온 표(item summary) 와 MD 표가 같은 숫자인지
    s = ctx["h1_summary"].set_index("item")
    for r in md.itertuples():
        assert abs(s.loc[r.품목, "onset_t7_median"] - r.onset_t7_median) < 1e-9
