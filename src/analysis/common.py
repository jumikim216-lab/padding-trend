"""
공통 도구 모음 (모든 분석 파일이 import 해서 쓴다)
================================================
여기에는 다음이 들어 있다.
  1) 경로·상수·품목 목록
  2) 데이터 읽기와 7일 이동평균            : load_daily(), ma7_center(), ma7_trail()
  3) 시즌 표 만들기 (바닥~최고 정규화)     : build_season_table()
  4) 꺾인선(힌지) 회귀와 시즌 부트스트랩    : fit_hinge(), bootstrap_hinge()
  5) 날짜 변환 (시즌 일수 ↔ 달력 날짜)      : dos_to_mmdd(), dos_to_date()
  6) 결과 저장 도우미                       : save_table(), save_json()

초보자를 위한 핵심 용어
  - 7일 이동평균(MA): 7일 동안의 평균. 네이버 검색량은 요일마다 출렁이므로
    7일 평균을 내면 요일 효과가 사라지고 '추세'만 남는다.
      * 가운데 정렬(centred): 오늘 ±3일. 날짜 위치가 어긋나지 않아 '설명'에 쓴다.
      * 뒤쪽 정렬(trailing): 오늘 포함 지난 7일. 미래를 보지 않으므로 '예측'에 쓴다.
  - 시즌 정규화(바닥~최고 정규화):
      level = (7일 평균 − 그 해 여름 바닥값) / (그 해 가을·겨울 최고치 − 여름 바닥값)
      → 여름 바닥 = 0, 시즌 최고 = 1.
    '최고치로만 나누기'를 쓰면 가디건·니트처럼 여름에도 검색이 꽤 있는 품목은
    바닥이 이미 최고치의 10~20%여서, '30% 도달'이 너무 일찍(심지어 창 시작일에) 일어난다.
    바닥을 빼면 모든 품목이 '여름 바닥에서 얼마나 올라왔나'라는 같은 척도로 비교된다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# 0. 경로와 상수
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]          # 프로젝트 최상위 폴더
DATA = ROOT / "data" / "processed" / "merged_naver.csv"
GOOGLE_WEEKLY = ROOT / "data" / "processed" / "merged_google_weekly.csv"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures"

# 분석할 9개 품목 (얇은 옷 → 두꺼운 옷 '예상' 순서)
ITEMS = ["트렌치코트", "가디건", "니트", "코트", "플리스", "경량패딩", "패딩", "롱패딩", "머플러"]

# H1에서 예상한 순서 그룹 (숫자가 작을수록 먼저 검색될 것으로 예상)
EXPECTED_GROUP = {"트렌치코트": 1, "가디건": 1, "코트": 2, "니트": 2, "플리스": 2,
                  "경량패딩": 3, "패딩": 4, "롱패딩": 4, "머플러": 4}

SEASONS = list(range(2016, 2026))   # 완전한 10개 시즌 (2016~2025)
HOLDOUT_PARTIAL = 2026              # 2026년은 11월 30일까지만 있는 '부분 시즌'
SEED = 20261202                     # 난수 고정값 (누가 돌려도 같은 결과가 나오게)
N_BOOT = 1000                       # 부트스트랩 반복 횟수

# 시즌 창(window)
#   - 7/1 ~ 12/31 : 여름 바닥(최저점)과 가을·겨울 최고점을 모두 포함하도록 넓게 잡는다.
#     (처음 버전은 9/1에서 시작해서 트렌치코트·가디건·니트의 '시작일'이 9/1에 몰리는
#      왼쪽 잘림(left-censoring) 문제가 있었다 → ANALYSIS_NOTES.md 시행착오 참고)
#     6/1 부터 잡아 보았더니 2021년 6월 '코트'에 날씨와 무관한 10일짜리 검색 폭증
#     (하루 1.6 → 50.8, 스포츠 '코트' 등 동음이의어로 추정)이 '시작'으로 잡혀서 7/1 로 정했다.
#     가장 이른 시작일이 8월 중순이므로 7/1 시작은 잘림 없이 충분히 앞이다(자동 점검함).
#   - 9/1 ~ 12/31 : 기온-검색 반응(H3, H4)을 보는 '초점 시즌'.
WINDOW_START_MMDD = "07-01"
FOCUS_START_MMDD = "09-01"
SEASON_END_MMDD = "12-31"

ONSET_PCT = 0.30      # 검색 시작 = 바닥~최고 사이의 30% 지점
ONSET_PCT_ALT = 0.50  # 민감도용 50%
ONSET_HOLD = 7        # 7일 연속 유지해야 '시작'으로 인정

# 용어를 보고서 전체에서 통일한다.
#   검색 시작 기온 (onset)  : 검색이 여름 바닥에서 30% 올라온 날의 기온 (H1)  → '관심이 생김'
#   검색 급증 기온 (surge)  : 1℃ 추워질 때 검색이 가장 빠르게 느는 기온 (H2, LOWESS 기울기 최대)
#                            → '수요가 가장 빠르게 붙음'. 보통 시작 기온보다 몇 ℃ 낮다.
#   바닥 이탈 기온 (hinge)  : 꺾인선 회귀의 꺾임점. 여름 바닥(거의 평평)에서 상승선으로 바뀌는 기온.
#                            시작 기온보다 '따뜻한' 쪽에 있다(상승의 맨 처음).
#   ※ 처음 버전은 9~12월 전체(최고점 이후 감소 포함)에 꺾인선을 맞춰서, 꺾임점이 사실은
#     '검색이 정점을 찍고 줄어들기 시작하는 기온'(아래쪽 기울기가 반대 부호)이었는데
#     '급증 기온'이라고 불렀다. → ANALYSIS_NOTES.md 시행착오 참고.
NAME_ONSET = "검색 시작 기온"
NAME_BREAK = "검색 급증 기온"
NAME_TAKEOFF = "바닥 이탈 기온"


# ------------------------------------------------------------------
# 1. 데이터 읽기와 이동평균
# ------------------------------------------------------------------
def load_daily() -> pd.DataFrame:
    """merged_naver.csv 를 읽어 날짜를 인덱스로 둔 표를 돌려준다."""
    return pd.read_csv(DATA, parse_dates=["date"]).set_index("date").sort_index()


def item_series(df: pd.DataFrame, item: str, drop_spike: bool = True) -> pd.Series:
    """품목 하나의 '패딩 기준 지수(_idx)'를 꺼낸다.
    drop_spike=True 이면 이상치(평소 10배 이상) 날짜를 빈칸(NaN)으로 바꾼다.
    → 자료를 지우는 게 아니라 '이 날은 평균에 넣지 않는다'는 표시. 7일 평균은 남은 날로 계산.
    """
    s = df[f"{item}_idx"].astype(float).copy()
    if drop_spike:
        s[df[f"{item}_spike"].astype(bool)] = np.nan
    return s


def ma7_center(s: pd.Series) -> pd.Series:
    """가운데 정렬 7일 평균 (오늘 ±3일). 7일 중 4일 이상 값이 있으면 계산."""
    return s.rolling(7, center=True, min_periods=4).mean()


def ma7_trail(s: pd.Series) -> pd.Series:
    """뒤쪽 정렬 7일 평균 (오늘 포함 지난 7일). 예측에서는 반드시 이것만 쓴다(미래 정보 누출 방지)."""
    return s.rolling(7, min_periods=4).mean()


# ------------------------------------------------------------------
# 2. 시즌 표 만들기
# ------------------------------------------------------------------
def build_season_table(df: pd.DataFrame, drop_spike: bool = True, seasons=None) -> pd.DataFrame:
    """시즌(연도)×품목×날짜의 '긴 표(long table)'를 만든다.

    결과 열
      season, item, date, dos(9월 1일로부터 며칠째; 9/1 = 0, 8/31 = −1)
      tavg = 그날 평균기온, t7 = 가운데 7일 평균기온, t7_trail = 지난 7일 평균기온
      s7   = 가운데 7일 평균 검색지수
      level       = (s7 − 바닥) / (최고 − 바닥)      ← 0 = 여름 바닥, 1 = 시즌 최고
      level_daily = (그날 검색지수 − 바닥) / (최고 − 바닥)   ← H3·H4의 일별 반응용
      peak_date, trough_date, rising(바닥~최고 사이면 True), in_focus(9/1 이후면 True)
      peak_confirmed: 최고점이 자료 끝보다 14일 이상 앞이면 True (2026 부분 시즌 확인용)
    """
    if seasons is None:
        seasons = SEASONS + [HOLDOUT_PARTIAL]
    t7 = ma7_center(df["tavg"])
    t7_trail = ma7_trail(df["tavg"])
    last_day = df.index.max()
    frames = []
    for item in ITEMS:
        s = item_series(df, item, drop_spike)
        s7 = ma7_center(s)
        for y in seasons:
            a, b = pd.Timestamp(f"{y}-{WINDOW_START_MMDD}"), pd.Timestamp(f"{y}-{SEASON_END_MMDD}")
            w = s7.loc[a:b]
            if w.dropna().empty:
                continue
            # 시즌 최고점: 9/1 이후의 최고치 (봄 시즌 잔여가 6월에 남아 있어도 섞이지 않게)
            peak_date = w.loc[pd.Timestamp(f"{y}-{FOCUS_START_MMDD}"):].idxmax()
            peak = w.loc[peak_date]
            # 여름 바닥: 창 시작 ~ 최고점 사이의 최저치
            trough_date = w.loc[:peak_date].idxmin()
            trough = w.loc[trough_date]
            span = peak - trough
            f = pd.DataFrame({
                "season": y, "item": item, "date": w.index,
                "tavg": df["tavg"].loc[a:b].values,
                "t7": t7.loc[a:b].values,
                "t7_trail": t7_trail.loc[a:b].values,
                "raw": s.loc[a:b].values,
                "s7": w.values,
                "level": ((w - trough) / span).values,
                "level_daily": ((s.loc[a:b] - trough) / span).values,
                "peak_date": peak_date, "trough_date": trough_date,
                "peak_value": peak, "trough_value": trough,
                "peak_confirmed": bool(peak_date <= last_day - pd.Timedelta(days=14)),
            })
            f["rising"] = (f["date"] >= trough_date) & (f["date"] <= peak_date)
            frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out["dos"] = (out["date"] - pd.to_datetime(out["season"].astype(str) + "-09-01")).dt.days
    out["in_focus"] = out["date"].dt.strftime("%m-%d") >= FOCUS_START_MMDD
    return out


# ------------------------------------------------------------------
# 3. 꺾인선(힌지) 회귀
# ------------------------------------------------------------------
# 모델:  y = b0 + b1·T + b2·max(0, T* − T)
#   - 기온 T 가 꺾이는 점 T* 보다 높으면 기울기 = b1
#   - T* 보다 낮으면 기울기 = b1 − b2  (추워질수록 검색이 '급증'하면 크게 음수)
#   - 두 직선은 T* 에서 이어진다(연속 꺾인선).
# T* 는 공식으로 바로 구할 수 없어서, 0.1℃ 간격 후보를 모두 넣어 보고
# 오차제곱합(SSE)이 가장 작은 값을 고른다(격자 탐색, grid search).
# 상승 구간 자료에서 이 T* 는 '바닥 이탈 기온'(평평한 여름 바닥 → 상승선)이다.

def _hinge_sse_grid(T: np.ndarray, y: np.ndarray, grid: np.ndarray):
    """모든 후보 T* 에 대해 한꺼번에(벡터 연산) 최소제곱을 풀어 SSE 와 계수를 계산."""
    n = len(T)
    H = np.maximum(0.0, grid[:, None] - T[None, :])     # (후보 수, 자료 수)
    s1, sT, sTT = n, T.sum(), (T * T).sum()
    sh, shh, sTh = H.sum(1), (H * H).sum(1), (H * T).sum(1)
    sy, sTy, shy = y.sum(), (T * y).sum(), (H * y).sum(1)
    k = len(grid)
    XtX = np.empty((k, 3, 3))
    XtX[:, 0, 0] = s1; XtX[:, 0, 1] = sT; XtX[:, 0, 2] = sh
    XtX[:, 1, 0] = sT; XtX[:, 1, 1] = sTT; XtX[:, 1, 2] = sTh
    XtX[:, 2, 0] = sh; XtX[:, 2, 1] = sTh; XtX[:, 2, 2] = shh
    Xty = np.stack([np.full(k, sy), np.full(k, sTy), shy], axis=1)
    XtX[:, 2, 2] += 1e-9          # 한쪽에 자료가 거의 없는 후보도 계산되도록 아주 작은 값
    beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    sse = (y * y).sum() - (beta * Xty).sum(1)
    return sse, beta


def make_grid(T: np.ndarray, step: float = 0.1, q=(0.05, 0.95)) -> np.ndarray:
    """후보 T* 범위: 자료 기온의 하위 5% ~ 상위 5% (양쪽에 자료가 충분하도록)."""
    lo, hi = np.quantile(T, q)
    return np.round(np.arange(np.ceil(lo * 10) / 10, hi + 1e-9, step), 1)


def fit_hinge(T, y, grid=None) -> dict:
    """꺾인선 회귀를 맞추고 단순 직선 모델과 비교한 지표(R², AIC, BIC, F)를 돌려준다."""
    from scipy import stats
    T = np.asarray(T, float); y = np.asarray(y, float)
    ok = np.isfinite(T) & np.isfinite(y)
    T, y = T[ok], y[ok]
    if grid is None:
        grid = make_grid(T)
    sse, beta = _hinge_sse_grid(T, y, grid)
    j = int(np.argmin(sse))
    n = len(T)
    b0, b1, b2 = beta[j]
    A = np.column_stack([np.ones(n), T])                # 비교용 직선 y = a + b·T
    lb, *_ = np.linalg.lstsq(A, y, rcond=None)
    sse_lin = float(((y - A @ lb) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    sse_h = float(sse[j])
    # AIC/BIC (정규오차 가정). 모수 수: 직선 = 절편·기울기·오차분산 3개,
    # 꺾인선 = 절편·기울기 2개·T*·오차분산 5개 (T* 도 자료로 골랐으므로 1개로 센다)
    aic = lambda s, k: n * np.log(s / n) + 2 * k
    bic = lambda s, k: n * np.log(s / n) + k * np.log(n)
    # F-검정: 꺾인선(추가 모수 2개: b2, T*)이 직선보다 나은가?
    # 주의: T* 를 자료로 골랐으므로 보통 F 분포를 쓰면 p 가 너무 작게 나온다 → '참고용(naive)'.
    df1, df2 = 2, n - 4
    F = ((sse_lin - sse_h) / df1) / (sse_h / df2)
    return {
        "breakpoint": float(grid[j]),
        "slope_above": float(b1), "slope_below": float(b1 - b2),
        # 해석용: '1℃ 추워질 때 정규화 검색 증가량'
        "rise_per_C_colder_above": float(-b1), "rise_per_C_colder_below": float(b2 - b1),
        "intercept": float(b0), "b1": float(b1), "b2": float(b2),
        "r2_hinge": 1 - sse_h / sst, "r2_linear": 1 - sse_lin / sst,
        "aic_hinge": float(aic(sse_h, 5)), "aic_linear": float(aic(sse_lin, 3)),
        "bic_hinge": float(bic(sse_h, 5)), "bic_linear": float(bic(sse_lin, 3)),
        "F_hinge_vs_linear": float(F), "p_F_naive": float(stats.f.sf(F, df1, df2)),
        "sse_hinge": sse_h, "sse_linear": sse_lin,
        "n": int(n), "grid_lo": float(grid[0]), "grid_hi": float(grid[-1]),
    }


def hinge_predict(fit: dict, T):
    T = np.asarray(T, float)
    return fit["intercept"] + fit["b1"] * T + fit["b2"] * np.maximum(0, fit["breakpoint"] - T)


def bootstrap_hinge(data: pd.DataFrame, xcol: str, ycol: str, n_boot: int = N_BOOT,
                    seed: int = SEED, group: str = "season") -> dict:
    """시즌 단위 블록 부트스트랩으로 T* 의 95% 신뢰구간을 구한다.

    왜 '시즌 단위'인가? 하루하루 값은 서로 붙어 있어서(자기상관) 하루 단위로 뽑으면
    정보가 실제보다 많은 것처럼 보이고 신뢰구간이 너무 좁아진다.
    그래서 '한 해 시즌 통째로'를 복원추출한다 (10개 중 10개, 중복 허용) → T* 재계산 × 1000번.
    """
    rng = np.random.default_rng(seed)
    d = data[[group, xcol, ycol]].dropna()
    groups = sorted(d[group].unique())
    parts = {g: (d.loc[d[group] == g, xcol].values, d.loc[d[group] == g, ycol].values) for g in groups}
    grid = make_grid(d[xcol].values)            # 본 추정과 같은 0.1℃ 격자
    bps = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        T = np.concatenate([parts[g][0] for g in pick])
        y = np.concatenate([parts[g][1] for g in pick])
        sse, _ = _hinge_sse_grid(T, y, grid)
        bps[b] = grid[int(np.argmin(sse))]
    return {"bp_ci_lo": float(np.percentile(bps, 2.5)), "bp_ci_hi": float(np.percentile(bps, 97.5)),
            "bp_boot_median": float(np.median(bps)), "bp_boot_sd": float(bps.std(ddof=1)),
            "boot_samples": bps}


# ------------------------------------------------------------------
# 4. 날짜 변환 (시즌 일수 dos ↔ 달력 날짜)
# ------------------------------------------------------------------
# dos = 그 해 9월 1일로부터 며칠째인가 (9/1 = 0, 10/1 = 30, 8/31 = −1).
# 여러 해의 '날짜'를 비교할 때는 반드시 dos 로 바꿔서 중앙값·범위를 구한 다음
# 마지막에 달력 날짜로 되돌린다. (서로 다른 해의 Timestamp 를 그대로 중앙값 내면
#  2016-10-28 과 2025-10-17 의 '가운데'인 2021년 4월 같은 엉뚱한 날짜가 나온다 —
#  처음 버전 md_calendar.csv 의 '04-14' 버그가 바로 이것이었다.)
_REF_YEAR = 2021   # 윤년이 아닌 해를 기준으로 사용 (9월 이후에는 윤년 영향 없음)


def dos_to_date(season: int, dos: float) -> pd.Timestamp:
    return pd.Timestamp(f"{int(season)}-09-01") + pd.Timedelta(days=int(round(dos)))


def dos_to_mmdd(dos) -> str:
    """dos(숫자) → 'MM-DD' 문자열."""
    if dos is None or not np.isfinite(dos):
        return ""
    return dos_to_date(_REF_YEAR, dos).strftime("%m-%d")


def dos_to_korean(dos) -> str:
    """dos(숫자) → '10월 18일' 같은 한국어 날짜."""
    if dos is None or not np.isfinite(dos):
        return ""
    d = dos_to_date(_REF_YEAR, dos)
    return f"{d.month}월 {d.day}일"


def date_to_dos(date) -> int:
    d = pd.Timestamp(date)
    return int((d - pd.Timestamp(f"{d.year}-09-01")).days)


# ------------------------------------------------------------------
# 5. 저장 도우미
# ------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, index: bool = False):
    """results/tables/<name>.csv 로 저장 (엑셀에서 한글이 깨지지 않게 utf-8-sig)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index, encoding="utf-8-sig")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def save_json(obj, name: str):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(_jsonable(obj), f, ensure_ascii=False, indent=2)


def holm(pvals) -> np.ndarray:
    """Holm 다중비교 보정. 9개 품목에 같은 검정을 9번 하면 '우연히 유의'가 나올 확률이 커지므로
    p-값을 보정한다. (가장 작은 p 에 ×9, 다음에 ×8, ... 그리고 순서가 뒤집히지 않게 누적 최대)"""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]; m = len(pv)
    order = np.argsort(pv)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pv[i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out
