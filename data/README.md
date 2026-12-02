# 데이터 안내

모든 자료는 공개 출처에서 받은 실제 값입니다(시뮬레이션 없음). 수집일: 2026-12-02.

## 파일

| 파일 | 내용 | 출처 |
|---|---|---|
| `raw/kma/OBS_ASOS_DD_108_*.csv` | 서울(지점 108) 일평균·최저·최고기온, 2016-01-01 ~ 2026-11-30. 인코딩 **cp949** | 기상청 기상자료개방포털 ASOS 일자료 <https://data.kma.go.kr> |
| `raw/naver/datalab_set1_…xlsx`, `datalab_set2_…xlsx` | 검색어트렌드 일간 상대 비율, 2016-01-01 ~ 2026-12-01. 데이터랩은 한 번에 5개까지라 두 파일로 받았고, 두 파일 모두 '패딩'을 넣어 척도를 맞춥니다 | 네이버 데이터랩 <https://datalab.naver.com/keyword/trendSearch.naver> |
| `processed/merged_naver.csv` | **주 분석 표**: 날짜별 기온 + 9개 품목 검색값 + `<품목>_spike`(이상치 표시) + `<품목>_idx`(패딩 기준 지수). 3,987행, 결측 0 | `src/load_data.py`로 위 두 원자료에서 생성 |
| `processed/merged_naver_weekly.csv` | 위 표의 주간(월요일 시작) 평균 | 〃 |
| `processed/merged_google*.csv`, `quality_google.json` | 교차확인용 Google Trends(6개 품목) + 같은 기온 | Google Trends <https://trends.google.com> |
| `processed/quality_naver.json`, `source_agreement.csv`, `temperature_calibration.json` | 품질 점검·출처 비교 결과 | 분석 코드 생성 |
| `raw/meteostat/47108_daily.csv.gz` | 온도 출처 비교용 서울 관측소(WMO 47108) 일자료 | Meteostat <https://meteostat.net> (CC BY-NC 4.0) |
| `raw/temperature/openmeteo_seoul_daily.csv` | 온도 출처 비교용 재분석 기온 (요청 URL은 `openmeteo_provenance.json`) | Open-Meteo <https://open-meteo.com> (CC BY 4.0) |

## 주요 열 (`merged_naver.csv`)

* `date`, `tavg`·`tmin`·`tmax`(℃, 기상청 ASOS), `temp_source`, `tavg_openmeteo`(비교용)
* `패딩`, `코트`, … : 데이터랩 원래 값(파일 1 척도)
* `<품목>_spike`: 앞뒤 15일 중앙값의 10배를 넘는 날 (분석에서 평균에 넣지 않음)
* `<품목>_idx`: 패딩 기준 지수 = 값 / P99(패딩, 이상치 제외) × 100

## 이용 조건과 출처 표시

* 기상청 자료: 공공누리 제1유형(출처표시). 출처: 기상청 기상자료개방포털.
* 네이버 데이터랩: 공개 통계 서비스이며, 사용 시 "출처: 네이버 데이터랩"을 밝힙니다. 값은 상대 비율이고 실제 검색 횟수가 아닙니다.
* Google Trends, Meteostat, Open-Meteo: 각 서비스의 이용 조건과 출처 표시 방법을 따릅니다.
