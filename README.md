# 기온이 몇 도일 때 사람들이 패딩을 찾기 시작할까?

네이버 데이터랩 검색량과 기상청 서울 기온(2016~2026)으로 **아우터 9개 품목이 몇 도에서 검색되기 시작하고, 몇 도에서 검색이 급증하는지** 찾은 데이터 분석 프로젝트입니다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jumikim216-lab/padding-trend/blob/main/tutorial.ipynb)

## 한눈에 보기

![아우터 사다리](figures/fig_outerwear_ladder.png)

* **검색 시작 기온**: 7일 평균 검색이 '여름 바닥 → 시즌 최고'의 30%를 넘어 7일 이상 유지된 날의 7일 평균기온 (10시즌 중앙값)
* **검색 급증 기온**: LOWESS 곡선에서 '1℃ 추워질 때 검색이 가장 빨리 느는' 기온 (시즌 부트스트랩 1000회로 95% 신뢰구간)

| 품목 | 검색 시작 기온 ℃ | 시작 날짜(중앙값) | 검색 급증 기온 ℃ (95% CI) |
|---|---|---|---|
| 가디건 | 26.0 | 08-24 | 24.5 (22.9~25.7) |
| 트렌치코트 | 26.2 | 08-26 | 24.1 (23.0~25.2) |
| 니트 | 22.7 | 09-09 | 23.9 (19.4~25.1) |
| 플리스 | 18.1 | 10-03 | 16.7 (16.1~18.8) |
| 경량패딩 | 17.5 | 10-06 | 16.7 (11.1~18.9) |
| 코트 | 16.9 | 10-10 | 14.4 (13.8~16.1) |
| 패딩 | 13.7 | 10-23 | 11.3 (4.4~13.2) |
| 머플러 | 13.5 | 10-25 | 12.5 (10.5~13.7) |
| 롱패딩 | 12.6 | 10-30 | 9.6 (-1.0~10.8) |

2016~2023년으로 규칙을 만들어 2024·2025년 검색 시작일을 예측했을 때 평균 절대오차는 **달력 규칙 9.22일, 결합 규칙 5.17일**이었습니다. 10시즌 교차검증(LOSO)에서는 각각 7.42일과 6.27일이었습니다. 결합−달력 차이는 −1.16일(시즌 부트스트랩 95% CI −2.66~+0.38일)이었습니다. 보고서의 운영 후보안은 9품목 모두 달력 창과 기온 신호를 함께 쓰는 결합 규칙입니다. 전체 숫자는 [핵심 결과](results/headline_numbers.md)에 있습니다.

## 따라 해 보기 (Google Colab, 설치 필요 없음)

1. 위의 **Open in Colab** 배지를 누릅니다.
2. 노트북 `1단계` 셀의 `REPO_RAW` 안 `jumikim216-lab`가 이 저장소 주인의 아이디인지 확인합니다.
3. 메뉴 **런타임 → 모두 실행**. 약 2~4분이면 끝납니다.

[`tutorial.ipynb`](tutorial.ipynb)는 초보자용 단계별 설명입니다: 데이터 합치기 → 7일 평균과 시즌 정규화 → 검색 시작 기온 → 검색 급증 기온(LOWESS + 부트스트랩) → 아우터 사다리 그림 → 달력 규칙 vs 기온 규칙 검증 → 연습 문제(내 품목으로 해 보기).
각 단계마다 보고서 숫자와 같은지 자동으로 확인(`assert`)합니다. 실행 결과가 담긴 사본은 [`tutorial_executed.ipynb`](tutorial_executed.ipynb)입니다.

## 내 컴퓨터에서 전체 분석 재현하기

Python 3.12에서 확인했습니다. 저장소를 받은 뒤 아래 명령을 최상위 폴더에서 실행합니다.

### 최초 환경 설정 (패키지 다운로드에 인터넷 필요)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 동봉 자료로 분석 (설치 후 오프라인 실행)

```bash
python -I src/run_all.py             # 본 분석과 결과표·그림, 약 1~3분
python -I src/robust/national_temp.py # ASOS 서울 vs 6도시 인구가중 기온
```

`run_all.py`는 `results/headline_numbers.md`, `results/summary.json`, `results/tables/*.csv`, `figures/fig_*.png`를 생성합니다. 고정 난수 시드로 계산합니다. 설명용 그림은 본 분석 뒤 `python -I src/viz/<파일>.py`로 다시 그릴 수 있습니다.

보고서의 [코드 1]~[코드 3]은 동일한 세션에서 순서대로 실행합니다. [코드 3]은 [코드 1]의 분석 변수를 사용하고 [검색 급증 기온 결과표](results/tables/thresholds.csv)의 값과 대조합니다. 결과표를 직접 만들려면 [코드 3]에 앞서 `python -I src/run_all.py`를 실행하세요. 노트북의 4단계 예제는 0~3단계와 4단계의 LOWESS 계산 셀 실행 후 사용할 수 있습니다.

[검증 오차 표](results/tables/holdout_mae_table.csv), [MD 캘린더](results/tables/md_calendar.csv), [규칙 선택 검증](results/tables/md_calendar_selection_eval.csv) 및 검색 급증 기온 결과표는 동봉했습니다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `tutorial.ipynb` | Colab 튜토리얼 (한국어) |
| `tutorial_executed.ipynb` | 실행 결과가 들어 있는 사본 |
| `src/run_all.py` | 전체 분석 재현 스크립트 |
| `src/analysis/` | 분석 모듈: 검색 시작일(`onset.py`), 기온 문턱(`threshold.py`), 선행·지연(`leadlag.py`), 검증(`holdout.py`), 한파 충격(`shock.py`), MD 캘린더(`mdcal.py`), 그림(`figures.py`) |
| `src/load_data.py` | 원자료 → `data/processed/merged_naver.csv` 가공 (기온·검색 병합, 이상치 표시, 패딩 기준 지수) |
| `src/style.py`, `src/viz/` | 그래프 공통 스타일, 설명용 그림 |
| `data/` | 원자료와 가공 자료 ([`data/README.md`](data/README.md)) |
| `figures/` | 보고서 그림 ([`figures/README.md`](figures/README.md)) |
| `results/headline_numbers.md` | 핵심 숫자 (자동 생성) |
| `src/extension/`, `results/extension/` | 확장 점검: 네이버 쇼핑인사이트 패딩 클릭 대 검색(2026), 통계청 온라인 의복 거래액 대 기온(월별). `python src/extension/run.py` (`src/run_all.py` 다음에 실행). 결과 설명은 [`results/extension/README_ko.md`](results/extension/README_ko.md) |

## 데이터 출처

* **기온**: 기상청 기상자료개방포털, 종관기상관측(ASOS) 일자료, 서울(지점 108), 2016-01-01 ~ 2026-11-30. <https://data.kma.go.kr>
* **검색량**: 네이버 데이터랩 검색어트렌드, 일간, 전체 성별·연령, 2016-01-01 ~ 2026-12-01. <https://datalab.naver.com>
  값은 조회 기간 최댓값을 100으로 둔 상대 비율이며 실제 검색 횟수가 아닙니다.
* 교차확인용: Google Trends(주간), Meteostat·Open-Meteo 기온 (자세한 내용은 `data/README.md`).
* 확장 점검용: 네이버 데이터랩 쇼핑인사이트(여성의류 > 아우터 > 패딩, 일간 클릭 지수, 2025-12-03 ~ 2026-11-30), 통계청 KOSIS 온라인쇼핑동향조사 의복 거래액(월별, 2017-01 ~ 2026-10), 기상청 ASOS 6개 도시 일자료(서울은 본 분석의 ASOS 108, 나머지 다섯 도시는 `data/raw/kma/kma_asos_daily_temperature.csv`). Google Trends 시도별·2004~2015년 자료는 요청 제한(HTTP 429)으로 받지 못했습니다.

## 라이선스와 이용 조건

* **코드**(`src/`, 노트북): MIT 라이선스로 자유롭게 사용·수정할 수 있습니다.
* **데이터**는 각 제공처의 이용 조건을 따릅니다. 기상청 자료는 공공누리 제1유형(출처표시), 네이버 데이터랩 자료는 출처(네이버 데이터랩)를 밝히고 사용하세요. 다시 사용할 때는 위 출처를 함께 적어 주세요.

## 만든 사람

김주미 — 기말 대체 프로젝트(A유형) 공개 자료
