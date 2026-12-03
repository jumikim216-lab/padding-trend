"""Compute all extension results offline from existing inputs and cached Trends."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import common as C
from analysis.onset import find_onset
from google import CITIES, NATIONAL, REGIONAL, cache_path

RAW = ROOT / "data/raw"
OUT = ROOT / "results/extension"
TEMP = "평균기온(°C)"
STATIONS = {"서울": 108, "부산": 159, "대구": 143, "인천": 112, "광주": 156, "대전": 133}
SPARSE_FRACTION = 0.5
KEYS = {}


def register(prefix, obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            register(f"{prefix}.{key}", value)
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            register(f"{prefix}.{index}", value)
    elif isinstance(obj, np.ndarray):
        register(prefix, obj.tolist())
    else:
        KEYS[prefix] = C._jsonable(obj)


def save_json(name, data):
    (OUT / f"{name}.json").write_text(
        json.dumps(C._jsonable(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_csv(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.6f")


def load_asos():
    kma = RAW / "kma"
    frames = [pd.read_csv(kma / "kma_asos_daily_temperature.csv", encoding="utf-8-sig")]
    for path in sorted(kma.glob("OBS_ASOS_DD_108_*.csv")):
        frames.append(pd.read_csv(path, encoding="cp949"))
    frame = pd.concat(frames, ignore_index=True)
    frame["일시"] = pd.to_datetime(frame["일시"])
    return (frame.pivot(index="일시", columns="지점", values=TEMP)
            .asfreq("D").rename(columns={code: city for city, code in STATIONS.items()}))


def trends_segments(geo, keyword, windows):
    """Scale successive weekly windows by median ratio across nonzero overlaps."""
    segments, missing, joins = [], [], []
    for start, end in windows:
        path = cache_path(geo, keyword, start, end)
        if not path.exists():
            missing.append(f"{start}~{end}")
            continue
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        if frame.empty:
            joins.append({"window_start": start, "status": "empty_response"})
            continue
        if not (frame.index.day_of_week == 6).all():
            raise ValueError(f"Expected Sunday-start weeks in {path}")
        # Exclude weeks truncated by request bounds (even if Google marks them complete).
        full = (frame.index >= start) & (frame.index + 6 * pd.Timedelta(days=1) <= end)
        series = frame.loc[full & ~frame["isPartial"].astype(bool), keyword].astype(float)
        if series.empty:
            continue
        n_overlap, ratio = 0, None
        if segments:
            current = segments[-1]
            pairs = pd.concat([current.rename("old"), series.rename("new")], axis=1)
            pairs = pairs[(pairs.old > 0) & (pairs.new > 0)]
            n_overlap = len(pairs)
            if n_overlap >= 4:
                ratio = (pairs.old / pairs.new).median()
                segments[-1] = current.combine_first(series * ratio).sort_index()
        if ratio is None:
            segments.append(series)
        joins.append({"window_start": start, "paired_positive_weeks": n_overlap, "scale": ratio})
    return segments, {"missing_windows": missing, "joins": joins,
                      "n_cached_windows": len(windows) - len(missing)}


def onset_info(values, peak_start, hold):
    peak = values.loc[peak_start:].idxmax() if values.loc[peak_start:].notna().any() else None
    if peak is None:
        return None, None, None
    trough = values.loc[:peak].idxmin()
    span = values.loc[peak] - values.loc[trough]
    if span <= 0:
        return None, trough, peak
    level = (values.loc[trough:] - values.loc[trough]) / span
    index = find_onset(level.to_numpy(), 0, C.ONSET_PCT, hold)
    return (None if index is None else level.index[index]), trough, peak


def weekly_rows(segments, daily_temp, seasons):
    weekly_temp = daily_temp.resample("W-SUN", label="left", closed="left").agg(["mean", "count"])
    for year in seasons:
        start, end = f"{year}-07-01", f"{year}-12-31"
        index = pd.date_range(start, end, freq="W-SUN")
        candidates = [series.reindex(index) for series in segments]
        values = max(candidates, key=lambda series: series.notna().sum(), default=pd.Series(index=index, dtype=float))
        n_weeks = int(values.notna().sum())
        zeros = float(values.dropna().eq(0).mean())
        row = dict(season=year, status="missing_weeks", n_weeks=n_weeks, zero_fraction=zeros,
                   onset_week=None, onset_dos=np.nan, onset_temp_c=np.nan)
        if values.notna().all():
            if zeros >= SPARSE_FRACTION:
                row["status"] = "sparse"
            else:
                onset, _, _ = onset_info(values, f"{year}-09-01", 2)
                row["status"] = "no_onset"
                if onset is not None:
                    row.update(onset_week=onset.strftime("%Y-%m-%d"), onset_dos=C.date_to_dos(onset))
                    if onset in weekly_temp.index and weekly_temp.at[onset, "count"] == 7:
                        row.update(status="ok", onset_temp_c=weekly_temp.at[onset, "mean"])
                    else:
                        row["status"] = "incomplete_temperature_week"
        yield row


def summary(values):
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    return dict(n=len(values), median=median, q1=q1, q3=q3, iqr=q3 - q1)


def correlation(x, y, method="pearson"):
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 3 or pair.nunique().min() < 2:
        return dict(n=len(pair), r=None, p=None)
    test = stats.pearsonr if method == "pearson" else stats.spearmanr
    result = test(pair.iloc[:, 0], pair.iloc[:, 1])
    return dict(n=len(pair), r=result.statistic, p=result.pvalue)


def regions(asos):
    summaries, rows, audits = [], [], {}
    for city, geo in CITIES.items():
        segments, audits[city] = trends_segments(geo, "패딩", REGIONAL)
        region = pd.DataFrame(weekly_rows(segments, asos[city], range(2017, 2026)))
        region.insert(0, "city", city)
        region["autumn_mean_c"] = [asos.loc[f"{year}-09-01":f"{year}-11-30", city].mean()
                                   for year in region.season]
        observed = region[region.status.isin(["ok", "sparse", "no_onset", "incomplete_temperature_week"])]
        sparse = len(observed) > 0 and observed.status.eq("sparse").mean() >= 0.5
        if sparse:
            region.loc[region.status == "ok", "status"] = "excluded_sparse_city"
        rows.append(region)
        valid = region[region.status == "ok"]
        temp = summary(valid.onset_temp_c)
        day = valid.onset_dos.median() if len(valid) else np.nan
        summaries.append(dict(city=city, geo=geo, median_onset_mmdd=C.dos_to_mmdd(day),
                              median_onset_dos=day, median_onset_temp_c=temp["median"],
                              temp_q1_c=temp["q1"], temp_q3_c=temp["q3"], temp_iqr_c=temp["iqr"],
                              n_seasons=len(valid), n_sparse=int(region.status.eq("sparse").sum()),
                              n_missing_weeks=int(region.status.eq("missing_weeks").sum()),
                              excluded_sparse_city=bool(sparse)))
    cities, city_seasons = pd.DataFrame(summaries), pd.concat(rows, ignore_index=True)
    save_csv("e1_regions_by_city", cities)
    save_csv("e1_regions_by_city_season", city_seasons)
    valid_cities = cities[cities.n_seasons > 0]
    by_year = {}
    for year, group in city_seasons[city_seasons.status == "ok"].groupby("season"):
        by_year[str(year)] = correlation(group.autumn_mean_c, group.onset_dos, "spearman")
    rhos = pd.Series([test["r"] for test in by_year.values() if test["r"] is not None], dtype=float)
    nonzero = rhos[rhos != 0]
    result = dict(n_cities=len(valid_cities), spread_date_days=None, spread_temp_c=None,
                  n_years_spearman=len(rhos), median_within_year_rho=rhos.median() if len(rhos) else None,
                  n_positive_rho=int((rhos > 0).sum()),
                  sign_test_p=stats.binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue if len(nonzero) else None,
                  by_year=by_year, cache=audits)
    if len(valid_cities) >= 2:
        result["spread_date_days"] = valid_cities.median_onset_dos.max() - valid_cities.median_onset_dos.min()
        result["spread_temp_c"] = valid_cities.median_onset_temp_c.max() - valid_cities.median_onset_temp_c.min()
    return result, cities, city_seasons


def seasons(asos):
    naver = pd.read_csv(C.TABLES / "md_calendar.csv")
    rows, result = [], {}
    for keyword in ("패딩", "코트"):
        segments, audit = trends_segments("KR", keyword, NATIONAL)
        frame = pd.DataFrame(weekly_rows(segments, asos["서울"], range(2004, 2026)))
        frame.insert(0, "keyword", keyword)
        rows.append(frame)
        valid = frame[frame.status == "ok"]
        old = valid.loc[valid.season <= 2015, "onset_temp_c"]
        new = valid.loc[valid.season >= 2016, "onset_temp_c"]
        naver_median = naver.loc[naver["품목"] == keyword, "onset_t7_median"].item()
        slopes = {}
        for name, column in (("temp_c", "onset_temp_c"), ("dos_days", "onset_dos")):
            trend = stats.theilslopes(valid[column], valid.season) if len(valid) >= 2 else None
            slopes[name] = (None if trend is None else
                            dict(slope=10 * trend.slope, low95=10 * trend.low_slope, high95=10 * trend.high_slope))
        result[keyword] = dict(early_2004_2015=summary(old), late_2016_2025=summary(new),
                               n_sparse=int(frame.status.eq("sparse").sum()),
                               n_missing_weeks=int(frame.status.eq("missing_weeks").sum()),
                               n_excluded=len(frame) - len(valid),
                               mann_whitney_p=stats.mannwhitneyu(old, new).pvalue if len(old) and len(new) else None,
                               theil_sen_per_decade=slopes, trend_n=len(valid),
                               naver_daily_median_c=naver_median, google_minus_naver_c=new.median() - naver_median,
                               cache=audit)
    season_rows = pd.concat(rows, ignore_index=True)
    save_csv("e2_seasons_by_season", season_rows)
    save_json("e2_summary", result)
    return result, season_rows


def shopping(daily):
    raw = pd.read_excel(RAW / "naver/naver_shopping_insight_daily.xlsx", header=None, skiprows=9,
                        usecols=[0, 1], names=["date", "clicks"])
    raw["date"] = pd.to_datetime(raw.date)
    clicks = raw.set_index("date").clicks.astype(float).sort_index().asfreq("D")
    start, end = "2025-12-03", "2026-11-30"
    temp = C.ma7_center(daily.tavg.loc[:end])
    details = {}
    for key, series in (("search", C.item_series(daily, "패딩")), ("clicks", clicks)):
        values = C.ma7_center(series.loc[:end]).loc["2026-07-01":]
        onset, trough, peak = onset_info(values, "2026-09-01", C.ONSET_HOLD)
        details[key] = dict(onset_date=onset, onset_temp_c=None if onset is None else temp.loc[onset],
                            trough_date=trough, observed_peak_date=peak)
    search_change = daily["패딩"].loc[start:end].asfreq("D").diff()
    click_change = clicks.loc[start:end].diff()
    cross = {str(lag): correlation(search_change, click_change.shift(-lag)) for lag in range(-14, 15)}
    for observation in cross.values():
        del observation["p"]
    peak_lag = max((lag for lag in cross if cross[lag]["r"] is not None), key=lambda lag: cross[lag]["r"])
    search_on, click_on = details["search"]["onset_date"], details["clicks"]["onset_date"]
    lag = (click_on - search_on).days if search_on is not None and click_on is not None else None
    result = dict(seasons=1, peak_window_end=end, pair_window_start=start, **details,
                  click_minus_search_onset_days=lag, xcorr_peak_lag_days=int(peak_lag),
                  xcorr_peak_r=cross[peak_lag]["r"], xcorr_peak_n=cross[peak_lag]["n"],
                  xcorr_by_lag=cross)
    save_json("e3_shopping_vs_search", result)
    return result


def sales(daily, asos):
    raw = pd.read_csv(RAW / "kosis_clothing_monthly.csv", encoding="utf-8-sig")
    revenue = raw.set_index(pd.PeriodIndex(raw["년월"], freq="M"))["의복_거래액_백만원"].sort_index()
    revenue = revenue.reindex(pd.period_range("2017-01", "2026-10", freq="M"))
    temp = asos["서울"].groupby(asos.index.to_period("M")).mean().reindex(revenue.index)
    search = daily["패딩"].groupby(daily.index.to_period("M")).mean().reindex(revenue.index)
    sales_yoy = 100 * revenue.pct_change(12, fill_method=None)
    temp_yoy = temp.diff(12)
    search_yoy = 100 * search.pct_change(12, fill_method=None)
    autumn = pd.DataFrame(dict(sales=sales_yoy, temp=temp_yoy)).loc[revenue.index.month >= 9].dropna()
    years = [part for _, part in autumn.groupby(autumn.index.year)]
    rng = np.random.default_rng(C.SEED)
    boot = []
    for picks in rng.integers(0, len(years), size=(C.N_BOOT, len(years))):
        sample = pd.concat([years[pick] for pick in picks])
        if sample.temp.nunique() > 1:
            boot.append(stats.linregress(sample.temp, sample.sales).slope)
    result = dict(period_start=str(revenue.index.min()), period_end=str(revenue.index.max()),
                  sales_vs_temp_levels={method: correlation(revenue, temp, method)
                                        for method in ("pearson", "spearman")},
                  autumn_yoy_temp=correlation(autumn.temp, autumn.sales),
                  autumn_yoy_slope_pct_per_c=stats.linregress(autumn.temp, autumn.sales).slope,
                  autumn_yoy_slope_ci95=np.quantile(boot, [0.025, 0.975]),
                  autumn_yoy_n_years=len(years), bootstrap_n=len(boot),
                  sales_vs_search_levels=correlation(revenue, search),
                  sales_vs_search_yoy=correlation(sales_yoy, search_yoy))
    save_json("e4_sales", result)
    return result


def fmt(value):
    value = C._jsonable(value)
    return "산출 불가" if value is None else str(value)


def write_readme(regional, cities, national, shop, market):
    cache_states = [*regional["cache"].values(), *(item["cache"] for item in national.values())]
    cached = sum(item["n_cached_windows"] for item in cache_states)
    missing = sum(len(item["missing_windows"]) for item in cache_states)
    log = RAW / "google/extension/requests_log.jsonl"
    rate_limited = log.exists() and any("429" in line for line in log.read_text().splitlines())
    lines = [
        "# 패딩 검색·쇼핑 확장 분석",
        "",
        "## 재현",
        "",
        "프로젝트 루트에서 아래 명령을 실행한다. 첫 명령은 원자료를 갱신할 때만 필요하다.",
        "",
        "```sh",
        ".venv/bin/python -BI src/extension/google.py",
        ".venv/bin/python -BI src/extension/run.py",
        "```",
        "",
        "두 번째 명령은 네트워크 없이 결과 전체를 다시 계산한다. `extension_keys.csv`에는 요약·시즌별 값과 모든 지연의 상관계수가 들어 있다. 빈 값은 산출 불가를 뜻한다.",
        "전국 창과 별도로 도시 자료를 요청하려면 `.venv/bin/python -BI src/extension/google.py --scope regional`을 실행한다.",
        f"Google 주간 요청 창은 캐시 {cached}개, 미확보 {missing}개다. " +
        ("신규 요청에서 Google HTTP 429가 기록됐다. " if rate_limited else "") +
        "캐시가 없는 창은 검색값을 채우지 않는다. 전국은 기존 단일 키워드 캐시도 재사용한다.",
        "",
        "## E1·E2 주간 기준",
        "",
        "Google 주간 상대검색지수와 ASOS 일평균기온을 사용했다. 시즌 7/1~12/31에 시작하는 일요일 표본을 사용하며, 기온은 같은 일요일~토요일의 7일 모두가 있을 때 평균했다.",
        "9/1 이후 최고점까지의 최솟값을 여름 바닥으로 삼고, 바닥 이후 바닥~최고 범위의 30% 이상을 2주 연속 유지한 첫 주를 시작으로 정했다. 시즌 일수는 프로젝트와 같이 9/1을 0으로 뒀다.",
        "요청 경계에서 잘린 주는 제거했다. 두 창에서 모두 양수인 공통 주가 4개 이상이면 기존값/새값 비율의 중앙값으로 새 창의 배율을 맞췄으며 겹치는 값은 기존 창을 사용했다.",
        "연결할 수 없는 창은 별개 구간으로 유지했다. 해당 시즌의 주가 한 구간에 모두 있는 경우에만 그 구간에서 시즌별로 정규화했다.",
        "0인 주가 절반 이상이면 해당 시즌을 희소로 제외했다. 관측된 시즌의 절반 이상이 희소하면 도시 전체를 제외했다. 누락 주가 있는 시즌도 제외하며, 희소와 자료 누락은 따로 집계했다.",
        "",
        "## E1. 여섯 도시, 2017~2025년",
        "",
        "지역별 두 요청 창 사이에 2020-12-01~2022-11-30 연결 창을 두었다. 가을 평균기온은 9~11월 ASOS 일평균기온의 평균이다.",
        "",
        "| 도시 | 시작일 중앙값 | 시작 기온 중앙값 ℃ | Q1~Q3 ℃ | 사용 시즌 | 희소 시즌 | 자료 누락 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for city in cities.itertuples():
        lines.append(f"| {city.city} | {city.median_onset_mmdd or '산출 불가'} | {fmt(city.median_onset_temp_c)} | "
                     f"{fmt(city.temp_q1_c)}~{fmt(city.temp_q3_c)} | {city.n_seasons} | {city.n_sparse} | {city.n_missing_weeks} |")
    lines.extend([
        "",
    ])
    if regional["n_cities"] < 2:
        lines.append("도시별 유효 시즌 자료가 부족하여 중앙 시작일과 중앙 시작 기온의 도시 간 범위를 계산할 수 없었다.")
    else:
        lines.append(f"도시 {regional['n_cities']}곳의 중앙 시작일 범위는 {fmt(regional['spread_date_days'])}일, 중앙 시작 기온 범위는 {fmt(regional['spread_temp_c'])}℃다.")
        lines.append("두 범위의 단위가 다르므로 범위 숫자만으로 날짜와 기온 중 어느 쪽이 더 일정한지 판정하기 어렵다.")
    if regional["n_years_spearman"]:
        lines.append(f"시즌별 도시 간 Spearman ρ의 중앙값은 {fmt(regional['median_within_year_rho'])}이며, "
                     f"산출 가능한 {regional['n_years_spearman']}시즌 중 양수는 {regional['n_positive_rho']}시즌이다. "
                     f"0을 뺀 양측 부호검정 p는 {fmt(regional['sign_test_p'])}다. 동일 도시가 반복되므로 탐색적으로 해석한다.")
    else:
        lines.append("가을 평균기온과 시작일의 도시 간 순위상관을 계산할 수 있는 시즌은 0개였다.")
    lines.extend(["", "## E2. 서울 기온·전국 Google 검색, 2004~2025년", "",
                  "| 검색어 | 2004~2015 중앙값 [Q1~Q3] ℃, n | 2016~2025 중앙값 [Q1~Q3] ℃, n | Mann–Whitney p | 희소 제외 | 주간자료 누락 |",
                  "|---|---|---|---:|---:|---:|"])
    for keyword, item in national.items():
        groups = [item[key] for key in ("early_2004_2015", "late_2016_2025")]
        intervals = [f"{fmt(g['median'])} [{fmt(g['q1'])}~{fmt(g['q3'])}], {g['n']}" for g in groups]
        lines.append(f"| {keyword} | {' | '.join(intervals)} | {fmt(item['mann_whitney_p'])} | "
                     f"{item['n_sparse']} | {item['n_missing_weeks']} |")
    for keyword, item in national.items():
        temp = item["theil_sen_per_decade"]["temp_c"]
        dos = item["theil_sen_per_decade"]["dos_days"]
        lines.extend([
            "",
            f"- {keyword}의 가용 {item['trend_n']}시즌 Theil–Sen 기울기는 "
            f"기온 {fmt(None if temp is None else temp['slope'])}℃/10년, 시작일 {fmt(None if dos is None else dos['slope'])}일/10년이다. "
            f"같은 2016~2025년 네이버 일간 중앙값은 {item['naver_daily_median_c']:.3f}℃이고, Google 주간에서 네이버 일간을 뺀 차이는 {fmt(item['google_minus_naver_c'])}℃다.",
        ])
    if any(item["early_2004_2015"]["n"] == 0 for item in national.values()):
        lines.extend(["", "초기 Google 창이 누락된 검색어는 초기·후기 검정과 2004년부터의 장기 추세를 계산할 수 없다. 위 기울기는 관측된 기간에 한정된다."])
    lines.extend([
        "",
        "전국 Google 검색에 서울 기온을 대응했다. 네이버 일간은 7일 중심 평균에서 7일 연속, Google 주간은 주간값에서 2주 연속으로 기준을 적용했다.",
        "",
        "## E3. 네이버 쇼핑 클릭과 검색, 2026년 한 시즌",
        "",
        "여성의류 아우터 중 패딩 클릭 지수와 패딩 검색 지수를 비교했다. 검색 시작은 본 분석의 이상치 제외 계열, 클릭 시작은 원지수에 동일한 7일 중심평균과 30%·7일 지속 기준을 적용했다.",
        "시즌 최고점은 9/1~2026-11-30의 관측 최대값으로 두었다. 이후 더 높은 값이 나오면 정규화와 시작일이 달라질 수 있다.",
        f"검색은 {fmt(shop['search']['onset_date'])} ({fmt(shop['search']['onset_temp_c'])}℃), "
        f"클릭은 {fmt(shop['clicks']['onset_date'])} ({fmt(shop['clicks']['onset_temp_c'])}℃)에 시작했다. "
        f"클릭 시작일에서 검색 시작일을 뺀 차이는 {fmt(shop['click_minus_search_onset_days'])}일이다.",
        f"2025-12-03~2026-11-30 원지수의 일차 차분을 비교했다. −14~+14일에서 가장 큰 Pearson r은 "
        f"{fmt(shop['xcorr_peak_r'])}이며 지연 {shop['xcorr_peak_lag_days']:+d}일, 쌍 {shop['xcorr_peak_n']}개다. "
        "양의 지연은 검색이 클릭보다 먼저 움직이는 방향이다. 한 시즌(n=1)의 기술 결과다.",
        "",
        "## E4. KOSIS 월별 온라인 의복 거래액",
        "",
        f"{market['period_start']}~{market['period_end']} 서울 월평균 기온과 명목 거래액의 상관은 "
        f"Pearson r={fmt(market['sales_vs_temp_levels']['pearson']['r'])}, "
        f"Spearman ρ={fmt(market['sales_vs_temp_levels']['spearman']['r'])} "
        f"(n={market['sales_vs_temp_levels']['pearson']['n']}개월)다.",
        f"9~12월만 비교한 전년 동월 대비 거래액 증감률과 기온 차의 Pearson r은 {fmt(market['autumn_yoy_temp']['r'])} "
        f"(n={market['autumn_yoy_temp']['n']}개월)이다. 기온이 1℃ 더 높을 때 거래액 증감률 기울기는 "
        f"{fmt(market['autumn_yoy_slope_pct_per_c'])}%p이며, 연도 단위 {market['bootstrap_n']}회 재표집으로 계산한 "
        f"95% 구간은 [{fmt(market['autumn_yoy_slope_ci95'][0])}, {fmt(market['autumn_yoy_slope_ci95'][1])}]%p다 "
        f"(연도 {market['autumn_yoy_n_years']}개). 2026년은 10월까지만 관측됐다.",
        f"네이버 월평균 패딩 원지수와 거래액의 Pearson r은 원수준 {fmt(market['sales_vs_search_levels']['r'])} "
        f"(n={market['sales_vs_search_levels']['n']})이고, 양쪽 모두 전년 동월 대비 증감률로 바꾸면 "
        f"{fmt(market['sales_vs_search_yoy']['r'])} (n={market['sales_vs_search_yoy']['n']})다.",
        "의복 전체의 온라인 거래액을 월 단위로 집계한 자료다. 거래액에는 가격·판촉 등이 함께 반영되고 전국 거래액에 서울 기온을 대응했다. 상관을 패딩 개별 판매량이나 기온의 인과효과로 해석하기 어렵다.",
    ])
    lower, upper = market["autumn_yoy_slope_ci95"]
    if lower <= 0 <= upper:
        lines.append("가을 전년 동월 대비 기울기의 95% 구간에 0이 포함되어 효과 방향을 확정하기 어렵다.")
    (OUT / "README_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    asos, daily = load_asos(), C.load_daily()
    regional, cities, city_seasons = regions(asos)
    national, season_rows = seasons(asos)
    shop, market = shopping(daily), sales(daily, asos)
    for key, result in (("e1", regional), ("e2", national), ("e3", shop), ("e4", market)):
        register(key, result)
    for prefix, indexes, frame in (
        ("e1.city", ["city"], cities),
        ("e1.city_season", ["city", "season"], city_seasons),
        ("e2.keyword_season", ["keyword", "season"], season_rows),
    ):
        for row in frame.to_dict("records"):
            key = ".".join(str(row.pop(index)) for index in indexes)
            register(f"{prefix}.{key}", row)
    with (OUT / "extension_keys.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["key", "value"])
        writer.writerows(KEYS.items())
    write_readme(regional, cities, national, shop, market)


if __name__ == "__main__":
    main()
