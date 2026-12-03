"""Loading / cleaning layer for 「기온이 몇 도일 때 사람들이 패딩을 찾기 시작할까?」

    from load_data import load_temperature, load_search, build_merged
    df = build_merged("google")   # or "naver"

Item columns (English names so plotting/code is font-safe):
    padding=패딩, coat=코트, light_padding=경량패딩, trench_coat=트렌치코트,
    knit=니트, muffler=머플러

Run as a script to rebuild the available sources and print data-quality reports:
    .venv/bin/python -I src/load_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

ITEMS = {"패딩": "padding", "코트": "coat", "경량패딩": "light_padding",
         "트렌치코트": "trench_coat", "니트": "knit", "머플러": "muffler"}
ANCHOR = "패딩"


# ----------------------------------------------------------------- quality checks
def check_daily(df: pd.DataFrame, name: str, date_col: str = "date", verbose: bool = True) -> dict:
    """Report duplicates, missing calendar dates and NaNs of a daily table."""
    d = pd.to_datetime(df[date_col])
    full = pd.date_range(d.min(), d.max(), freq="D")
    missing = full.difference(pd.DatetimeIndex(d.unique()))
    rep = {
        "name": name, "rows": int(len(df)),
        "start": str(d.min().date()), "end": str(d.max().date()),
        "duplicate_dates": int(d.duplicated().sum()),
        "missing_dates": int(len(missing)),
        "missing_date_examples": [str(x.date()) for x in missing[:10]],
        "nan_per_column": {c: int(v) for c, v in df.drop(columns=[date_col]).isna().sum().items() if v},
    }
    if verbose:
        print(f"[{name}] rows={rep['rows']} {rep['start']}..{rep['end']} dup={rep['duplicate_dates']} "
              f"missing_dates={rep['missing_dates']} NaN={rep['nan_per_column'] or 0}")
    return rep


def _dedupe_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date")
    dup = df["date"].duplicated(keep="first")
    if dup.any():
        print(f"  dropping {int(dup.sum())} duplicate date rows (keeping first)")
    return df[~dup].reset_index(drop=True)


# ----------------------------------------------------------------- temperature
def _read_kma_csv(path: Path) -> pd.DataFrame:
    """KMA 기상자료개방포털 ASOS 일자료 CSV (CP949). Columns like
    지점,지점명,일시,평균기온(°C),최저기온(°C),최고기온(°C)."""
    for enc in ("cp949", "utf-8-sig", "utf-8"):
        try:
            raw = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"cannot decode {path}")
    raw.columns = [c.strip() for c in raw.columns]

    def col(prefix):
        hit = [c for c in raw.columns if c.replace(" ", "").startswith(prefix)]
        if not hit:
            raise KeyError(f"{path.name}: no column starting with {prefix}; got {list(raw.columns)}")
        return hit[0]

    if "지점" in raw.columns and raw["지점"].nunique() > 1:
        raw = raw[raw["지점"] == 108]
    return pd.DataFrame({
        "date": pd.to_datetime(raw[col("일시")]).dt.normalize(),
        "tavg": pd.to_numeric(raw[col("평균기온")], errors="coerce"),
        "tmin": pd.to_numeric(raw[col("최저기온")], errors="coerce"),
        "tmax": pd.to_numeric(raw[col("최고기온")], errors="coerce"),
    })


def _read_meteostat(path: Path | None = None) -> pd.DataFrame:
    """Meteostat bulk daily file for WMO 47108 (Seoul station, observations).
    No header; columns date,tavg,tmin,tmax,prcp,snow,wdir,wspd,wpgt,pres,tsun."""
    path = path or RAW / "meteostat" / "47108_daily.csv.gz"
    cols = ["date", "tavg", "tmin", "tmax", "prcp", "snow", "wdir", "wspd", "wpgt", "pres", "tsun"]
    df = pd.read_csv(path, header=None, names=cols, parse_dates=["date"])
    return _dedupe_daily(df[["date", "tavg", "tmin", "tmax"]])


def _read_openmeteo() -> pd.DataFrame:
    return pd.read_csv(RAW / "temperature" / "openmeteo_seoul_daily.csv", parse_dates=["date"])


CAL_SPLIT = pd.Timestamp("2023-01-01")  # train < split <= test, for the out-of-sample check


def calibrate_openmeteo(om: pd.DataFrame, st: pd.DataFrame) -> dict:
    """Linear calibration  station = a + b * openmeteo  per variable (tavg, tmin, tmax),
    fitted on all overlapping days. Out-of-sample check: fit on days < CAL_SPLIT,
    evaluate on days >= CAL_SPLIT (MAE of raw Open-Meteo vs calibrated)."""
    j = om.merge(st, on="date", suffixes=("_om", "_st"))
    out = {"overlap_start": str(j.date.min().date()), "overlap_end": str(j.date.max().date()),
           "split_date": str(CAL_SPLIT.date())}
    for v in ("tavg", "tmin", "tmax"):
        d = j[["date", v + "_om", v + "_st"]].dropna()
        x, y = d[v + "_om"].to_numpy(), d[v + "_st"].to_numpy()
        b, a = np.polyfit(x, y, 1)
        res = y - (a + b * x)
        tr, te = d[d.date < CAL_SPLIT], d[d.date >= CAL_SPLIT]
        bt, at = np.polyfit(tr[v + "_om"], tr[v + "_st"], 1)
        out[v] = {
            "a": round(float(a), 4), "b": round(float(b), 4), "n": int(len(d)),
            "r2": round(float(1 - res.var() / y.var()), 4), "resid_sd": round(float(res.std(ddof=2)), 3),
            "raw_bias_om_minus_station": round(float((x - y).mean()), 3),
            "raw_r": round(float(np.corrcoef(x, y)[0, 1]), 4),
            "oos": {"n_train": int(len(tr)), "n_test": int(len(te)),
                    "a_train": round(float(at), 4), "b_train": round(float(bt), 4),
                    "mae_raw": round(float((te[v + "_om"] - te[v + "_st"]).abs().mean()), 3),
                    "mae_calibrated": round(float((at + bt * te[v + "_om"] - te[v + "_st"]).abs().mean()), 3),
                    "bias_calibrated": round(float((at + bt * te[v + "_om"] - te[v + "_st"]).mean()), 3)},
        }
    return out


def load_temperature(path: str | Path | None = None, verbose: bool = True) -> pd.DataFrame:
    """Daily Seoul temperature -> DataFrame[date, tavg, tmin, tmax, temp_source, tavg_openmeteo] (°C).

    Priority when `path` is None:
      1. KMA ASOS CSV(s) in data/raw/kma/ (station 108, authoritative)  temp_source='kma_asos'
      2. station-calibrated series on the Open-Meteo date range:
           Meteostat WMO 47108 observation where available           temp_source='station'
           else Open-Meteo corrected by a linear fit on the overlap  temp_source='openmeteo_cal'
         (tmin/tmax are filled the same way per variable; if only tmin/tmax had to be
          filled while tavg is observed, temp_source='station+openmeteo_cal')
    `tavg_openmeteo` keeps the uncorrected reanalysis value for transparency.
    With an explicit `path` the file is read as-is (Open-Meteo CSV or KMA CSV)."""
    if path is not None:
        p = Path(path)
        if p.read_bytes()[:200].startswith(b"date,tavg"):
            df, src = pd.read_csv(p, parse_dates=["date"]), "open-meteo"
        else:
            df, src = _read_kma_csv(p), "kma_asos"
        df = _dedupe_daily(df)
        df["temp_source"] = src
        df.attrs["source"] = src
        check_daily(df, f"temperature/{src}", verbose=verbose)
        return df

    kma = sorted((RAW / "kma").glob("OBS_ASOS_DD_*.csv")) if (RAW / "kma").exists() else []
    om = _read_openmeteo()
    if kma:
        df = _dedupe_daily(pd.concat([_read_kma_csv(p) for p in kma], ignore_index=True))
        df["temp_source"] = "kma_asos"
        df = df.merge(om[["date", "tavg"]].rename(columns={"tavg": "tavg_openmeteo"}), on="date", how="left")
        df.attrs["source"] = "kma_asos"
    else:
        st = _read_meteostat()
        cal = calibrate_openmeteo(om, st)
        df = om[["date"]].merge(st, on="date", how="left")
        obs = df[["tavg", "tmin", "tmax"]].notna()
        for v in ("tavg", "tmin", "tmax"):
            c = cal[v]
            fill = c["a"] + c["b"] * om[v].to_numpy()
            df[v] = df[v].where(df[v].notna(), pd.Series(fill, index=df.index)).round(2)
        df["temp_source"] = np.where(~obs["tavg"], "openmeteo_cal",
                                     np.where(obs.all(axis=1), "station", "station+openmeteo_cal"))
        df["tavg_openmeteo"] = om["tavg"].to_numpy()
        df.attrs["source"] = "meteostat_47108+openmeteo_cal"
        df.attrs["calibration"] = cal
        df.attrs["source_counts"] = df["temp_source"].value_counts().to_dict()
        PROC.mkdir(parents=True, exist_ok=True)
        (PROC / "temperature_calibration.json").write_text(json.dumps(
            cal | {"day_counts_by_source": df.attrs["source_counts"]}, ensure_ascii=False, indent=2))
    if verbose:
        print(f"temperature source: {df.attrs['source']}  {df['temp_source'].value_counts().to_dict()}")
    check_daily(df, "temperature", verbose=verbose)
    return df


# ----------------------------------------------------------------- Google Trends
def _stitch_windows(files: list[Path], kw: str, freq: str = "D") -> tuple[pd.Series, list[float]]:
    """Chain-stitch overlapping windows (each scaled 0-100 on its own). Used for the
    weekly single-keyword series, and for daily data only when no weekly backbone exists.

    Window i+1 is multiplied by  sum(stitched[overlap]) / sum(window[overlap]);
    on overlap days the two (rescaled) estimates are averaged. If a window's overlap
    sum is 0 the ratio is undefined -> 1.0 is used and the ratio is reported as nan."""
    stitched: pd.Series | None = None
    ratios = []
    for f in sorted(files):
        w = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        if w.empty:
            s, e = f.stem.split("_")
            w = pd.DataFrame({kw: 0.0}, index=pd.date_range(s, e, freq=freq))
        w = w[kw].astype(float)
        if stitched is None:
            stitched = w
            continue
        ov = stitched.index.intersection(w.index)
        a, b = stitched.loc[ov].sum(), w.loc[ov].sum()
        r = a / b if (len(ov) and b > 0 and a > 0) else np.nan
        ratios.append(r)
        w = w * (1.0 if np.isnan(r) else r)
        both = (stitched.loc[ov] + w.loc[ov]) / 2
        stitched = pd.concat([stitched.drop(ov), both, w.drop(ov)]).sort_index()
    return stitched / stitched.max() * 100, ratios


def _calibrate_to_weekly(files: list[Path], kw: str, weekly: pd.Series) -> tuple[pd.Series, list[float]]:
    """Put every daily window on the scale of the stitched WEEKLY series (the backbone).

    For each window: factor = sum(weekly backbone over the window's complete weeks)
                              / sum(weekly mean of the window's daily values over those weeks).
    Scaled windows are averaged on overlap days. Errors do not accumulate along a chain,
    because every window is tied directly to the backbone. Result unit: 100 = the peak
    *weekly average* in 2016-2026 (single days can exceed 100)."""
    parts, factors = [], []
    for f in sorted(files):
        w = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        if w.empty:
            s, e = f.stem.split("_")
            w = pd.DataFrame({kw: 0.0}, index=pd.date_range(s, e, freq="D"))
        w = w[kw].astype(float)
        wk = _week_start(w.index)
        n = w.groupby(wk).size()
        full = [x for x in n.index[n == 7] if x in weekly.index]
        a, b = weekly.loc[full].sum(), w.groupby(wk).mean().loc[full].sum()
        if b > 0:
            fac = a / b
        elif a == 0:
            fac = 0.0  # both zero: the window is genuinely ~0
        else:
            fac = np.nan  # daily all zero but weekly > 0: window carries no information
        factors.append(fac)
        if np.isfinite(fac):
            parts.append(w * fac)
    out = pd.concat(parts, axis=1).mean(axis=1).sort_index()
    return out, factors


def _week_start(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # Google weekly rows are labelled with the Sunday that starts the week
    return idx - pd.to_timedelta((idx.day_of_week + 1) % 7, unit="D")


def _common_scale_factors(daily: pd.DataFrame) -> dict:
    """Factor per item that puts its own-scale daily series into 패딩 units using the
    weekly JOINT requests (all items requested together with the anchor 패딩)."""
    out = {}
    wk_daily = daily.groupby(_week_start(daily.index)).sum()
    for f in sorted((RAW / "google" / "weekly_joint").glob("*.csv")):
        j = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        weeks = j.index.intersection(wk_daily.index)
        # use only complete weeks (7 daily values) to compare like with like
        n = daily.groupby(_week_start(daily.index)).size()
        weeks = [w for w in weeks if n.get(w, 0) == 7]
        for kw in j.columns:
            if kw in (ANCHOR, "isPartial") or kw not in daily.columns:
                continue
            jr = j.loc[weeks, kw].sum() / j.loc[weeks, ANCHOR].sum()          # joint: item / 패딩
            dr = wk_daily.loc[weeks, kw].sum() / wk_daily.loc[weeks, ANCHOR].sum()  # own-scale ratio
            out.setdefault(kw, []).append({"file": f.name, "factor": jr / dr if dr else np.nan,
                                           "joint_ratio_item_to_padding": jr})
    return out


def _load_google(verbose=True) -> pd.DataFrame:
    base = RAW / "google" / "daily"
    cols, meta = {}, {}
    for kw in ITEMS:
        files = sorted((base / kw).glob("*.csv")) if (base / kw).exists() else []
        if not files:
            if verbose:
                print(f"  google: no data for {kw}")
            continue
        chain, ratios = _stitch_windows(files, kw)
        meta[kw] = {"windows": len(files),
                    "chain_stitch_ratios": [None if np.isnan(r) else round(r, 4) for r in ratios]}
        wfiles = sorted((RAW / "google" / "weekly_single" / kw).glob("*.csv"))
        if wfiles:  # preferred: calibrate each window against the weekly backbone
            weekly, _ = _stitch_windows(wfiles, kw, freq="W-SUN")
            s, facs = _calibrate_to_weekly(files, kw, weekly)
            meta[kw]["method"] = "weekly_backbone"
            meta[kw]["window_factors"] = [None if not np.isfinite(x) else round(x, 4) for x in facs]
            meta[kw]["corr_with_chain_method"] = round(float(s.corr(chain.reindex(s.index))), 4)
        else:
            s = chain
            meta[kw]["method"] = "chain"
        cols[kw] = s
    daily = pd.DataFrame(cols)
    if ANCHOR in daily:
        facs = _common_scale_factors(daily)
        for kw, lst in facs.items():
            vals = [x["factor"] for x in lst if np.isfinite(x["factor"])]
            if vals:
                daily[kw + "__common"] = daily[kw] * float(np.mean(vals))
            meta[kw]["common_scale"] = lst
    daily.index.name = "date"
    df = daily.reset_index()
    df.attrs["meta"] = meta
    return df


def load_search_weekly(source: str = "google", verbose: bool = True) -> pd.DataFrame:
    """Weekly Google Trends, single-keyword requests over overlapping <=5-year ranges,
    chain-stitched like the daily data. Rows are labelled with the week's Sunday.
    Use this for sparse items (경량패딩, 트렌치코트) whose daily values are mostly 0."""
    if source != "google":
        raise ValueError("weekly loader is implemented for google only (Naver daily can be resampled)")
    base = RAW / "google" / "weekly_single"
    cols = {}
    for kw, eng in ITEMS.items():
        files = sorted((base / kw).glob("*.csv")) if (base / kw).exists() else []
        if files:
            cols[eng], _ = _stitch_windows(files, kw, freq="W-SUN")
    df = pd.DataFrame(cols)
    df.index.name = "week_start"
    df = df.reset_index()
    if verbose:
        print(f"[search/google weekly] rows={len(df)} {df.week_start.min().date()}..{df.week_start.max().date()} "
              f"dup={int(df.week_start.duplicated().sum())}")
    return df


def build_merged_weekly(source: str = "google", save: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Weekly table [week_start, tavg, tmin, tmax, <items>] -> data/processed/merged_<source>_weekly.csv.
    Temperatures are means over the 7 days Sun..Sat; incomplete weeks are dropped."""
    if source == "naver":
        return build_merged_naver_weekly(save=save, verbose=verbose)
    t = load_temperature(verbose=False).set_index("date")
    g = t[["tavg", "tmin", "tmax"]].groupby(_week_start(t.index))
    tw = g.mean()[g.size() == 7]
    tw.index.name = "week_start"
    s = load_search_weekly(source, verbose=verbose)
    m = tw.reset_index().merge(s, on="week_start", how="inner")
    num = [c for c in m.columns if c != "week_start"]
    m[num] = m[num].round(3)
    if save:
        m.to_csv(PROC / f"merged_{source}_weekly.csv", index=False, encoding="utf-8")
        if verbose:
            print(f"saved data/processed/merged_{source}_weekly.csv ({len(m)} rows)")
    return m


def build_merged_naver_weekly(save: bool = True, verbose: bool = True, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monday-start weeks from merged_naver daily: mean of temperature and search columns,
    n_spike_days per item, share of station-observed days; incomplete weeks dropped."""
    d = daily if daily is not None else build_merged("naver", save=False, verbose=False)
    d = d.set_index("date")
    wk = d.index.to_period("W-SUN").start_time  # Monday
    g = d.groupby(wk)
    num = [c for c in d.columns if pd.api.types.is_float_dtype(d[c])]
    out = g[num].mean()
    for c in [c for c in d.columns if c.endswith("_spike")]:
        out["n_" + c + "_days"] = g[c].sum()
    out["station_share"] = g["temp_source"].apply(lambda x: float((x == "station").mean())).round(3)
    out["n_days"] = g.size()
    out = out[out["n_days"] == 7].drop(columns="n_days")
    out.index.name = "week_start"
    out = out.reset_index()
    out[num] = out[num].round(6)
    if save:
        out.to_csv(PROC / "merged_naver_weekly.csv", index=False, encoding="utf-8")
        if verbose:
            print(f"saved data/processed/merged_naver_weekly.csv ({len(out)} rows, "
                  f"{out.week_start.min().date()}..{out.week_start.max().date()})")
    return out


# ----------------------------------------------------------------- Naver
def _read_naver_excel(path: Path) -> pd.DataFrame | None:
    """Naver DataLab 검색어트렌드 web export (.xlsx/.csv): some title/condition rows,
    then a header row containing '날짜' followed by the group names. Some exports
    repeat a 날짜 column before every group (날짜, 패딩, 날짜, 코트, ...); both
    layouts are handled - each value column takes the nearest 날짜 column to its left.
    A Shopping Insight sheet returns None."""
    raw = (pd.read_excel(path, header=None) if path.suffix.lower() in (".xlsx", ".xls")
           else pd.read_csv(path, header=None, encoding="utf-8-sig"))
    hdr_rows = [i for i in range(len(raw)) if any(str(v).strip() == "날짜" for v in raw.iloc[i].values)]
    if not hdr_rows:
        raise ValueError(f"{path.name}: no header row with '날짜'")
    h = hdr_rows[0]
    if raw.iloc[:h, 0].astype(str).str.contains("쇼핑인사이트", regex=False).any():
        return None
    header = [str(v).strip() for v in raw.iloc[h].values]
    body = raw.iloc[h + 1:].reset_index(drop=True)
    series, date_ci = {}, None
    for ci, name in enumerate(header):
        if name == "날짜":
            date_ci = ci
            continue
        if date_ci is None or name in ("nan", ""):
            continue
        d = pd.to_datetime(body.iloc[:, date_ci], errors="coerce")
        v = pd.to_numeric(body.iloc[:, ci], errors="coerce")
        ok = d.notna()
        series[name] = pd.Series(v[ok].values, index=d[ok].values)
    df = pd.DataFrame(series)
    df.index.name = "date"
    return df


def _load_naver(verbose=True) -> pd.DataFrame:
    ndir = RAW / "naver"
    api = ndir / "api_daily.csv"
    if api.exists():
        df = pd.read_csv(api, parse_dates=["date"]).set_index("date")
        src = "naver_api"
    else:
        files = sorted(p for p in ndir.glob("*") if p.suffix.lower() in (".xlsx", ".xls", ".csv")
                       and not p.name.lower().startswith(("~", "api_", "naver_shopping_insight")))
        exports = []
        for p in files:
            frame = _read_naver_excel(p)
            if frame is not None:
                exports.append((p, frame))
        files = [p for p, _ in exports]
        if not files:
            raise FileNotFoundError(
                "No Naver data. Either set NAVER_CLIENT_ID/NAVER_CLIENT_SECRET and run "
                "src/fetch_naver_api.py, or put DataLab web exports (.xlsx) in data/raw/naver/.")
        df = exports[0][1]
        anchor_ratios = {}
        for p_, f in exports[1:]:
            # each DataLab download is normalised on its own; put it on file 1's scale
            # via the anchor: median of anchor_file1 / anchor_fileN on days where both > 0.05
            if ANCHOR in df and ANCHOR in f:
                ov = df.index.intersection(f.index)
                a, b = df.loc[ov, ANCHOR], f.loc[ov, ANCHOR]
                ok = (a > 0.05) & (b > 0.05)
                r = float((a[ok] / b[ok]).median())
                anchor_ratios[p_.name] = round(r, 6)
                f = f * r
                if verbose:
                    print(f"  naver: {p_.name}: anchor({ANCHOR}) ratio {r:.6f} on {int(ok.sum())} days")
                if abs(r - 1) > 0.02 and verbose:
                    print("  naver NOTE: files were on different scales -> rescaled")
            elif verbose:
                print("  naver WARNING: file without anchor 패딩 -> NOT on a common scale")
            new = [c for c in f.columns if c not in df.columns]
            df = df.join(f[new], how="outer")
            dup_anchor = df.index.intersection(f.index)
            if ANCHOR in f:  # anchor consistency after rescale
                anchor_ratios[p_.name + "__max_abs_diff_after_rescale"] = round(
                    float((df.loc[dup_anchor, ANCHOR] - f.loc[dup_anchor, ANCHOR]).abs().max()), 6)
        src = "naver_excel"
    df = df.sort_index()
    df.index.name = "date"
    out = df.reset_index()
    out.attrs["meta"] = {"source": src, "files": [p.name for p in files] if src == "naver_excel" else ["api_daily.csv"],
                         "anchor_ratios": anchor_ratios if src == "naver_excel" else {}}
    return out


SPIKE_WINDOW, SPIKE_FACTOR = 15, 10.0


def flag_spikes(s: pd.Series) -> pd.Series:
    """True where value > SPIKE_FACTOR x centred SPIKE_WINDOW-day rolling median."""
    med = s.rolling(SPIKE_WINDOW, center=True, min_periods=SPIKE_WINDOW // 2 + 1).median()
    return (s > SPIKE_FACTOR * med) & (med > 0)


def add_naver_index(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add <item>_spike flags and <item>_idx = item / P99(패딩, spike days excluded) * 100."""
    items = [c for c in df.columns if c != "date"]
    spikes = {}
    for c in items:
        f = flag_spikes(df[c])
        df[c + "_spike"] = f
        spikes[c] = [{"date": str(d.date()), "value": round(float(v), 5),
                      "rolling_median": round(float(m), 5)}
                     for d, v, m in zip(df.loc[f, "date"], df.loc[f, c],
                                        df[c].rolling(SPIKE_WINDOW, center=True,
                                                      min_periods=SPIKE_WINDOW // 2 + 1).median()[f])]
    base = float(df.loc[~df[ANCHOR + "_spike"], ANCHOR].quantile(0.99))
    for c in items:
        df[c + "_idx"] = df[c] / base * 100
    df["any_spike"] = df[[c + "_spike" for c in items]].any(axis=1)
    return df, {"index_base_p99_padding_raw": round(base, 6), "spikes": spikes}


# ----------------------------------------------------------------- public API
def load_search(source: str = "naver", verbose: bool = True) -> pd.DataFrame:
    """Daily search interest -> DataFrame[date, padding, coat, ...] (relative index).

    source='google': daily Google Trends calibrated to the weekly backbone (100 = item's peak week)
                     plus <item>__common columns rescaled to 패딩 units (see README).
    source='naver' : Naver API output (data/raw/naver/api_daily.csv) if present,
                     otherwise DataLab web Excel exports in data/raw/naver/.
                     Korean item columns (raw DataLab ratio), <item>_idx (패딩 기준 지수:
                     item / P99 of 패딩 excl. spike days x 100), <item>_spike flags, any_spike."""
    if source == "google":
        df = _load_google(verbose)
    elif source == "naver":
        df = _load_naver(verbose)
    else:
        raise ValueError("source must be 'naver' or 'google'")
    meta = df.attrs.get("meta", {})
    if source == "google":  # Google keeps English names (backwards compatible)
        ren = {}
        for c in df.columns:
            base, _, suf = c.partition("__")
            if base in ITEMS:
                ren[c] = ITEMS[base] + ("_" + suf if suf else "")
        df = df.rename(columns=ren)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = _dedupe_daily(df)
    if source == "naver":
        df, idx_meta = add_naver_index(df)
        meta |= idx_meta
    df.attrs["meta"] = meta
    check_daily(df, f"search/{source}", verbose=verbose)
    return df


def build_merged(source: str = "google", save: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Inner-join temperature and search interest on date ->
    data/processed/merged_<source>.csv  [date, tavg, tmin, tmax, <items>...]."""
    t = load_temperature(verbose=verbose)
    s = load_search(source, verbose=verbose)
    m = t.merge(s, on="date", how="inner").sort_values("date").reset_index(drop=True)
    num = [c for c in m.columns if pd.api.types.is_float_dtype(m[c])]
    m[num] = m[num].round(6 if source == "naver" else 3)
    rep = {
        "temperature": check_daily(t, "temperature", verbose=False) | {"source": t.attrs.get("source")},
        "search": check_daily(s, f"search/{source}", verbose=False),
        "merged": check_daily(m, f"merged/{source}", verbose=verbose),
        "dates_only_in_temperature": int(len(set(t.date) - set(s.date))),
        "dates_only_in_search": int(len(set(s.date) - set(t.date))),
        "temperature_source_days": t["temp_source"].value_counts().to_dict(),
        "temperature_calibration": t.attrs.get("calibration"),
        "share_of_zero_days": {c: round(float((m[c] == 0).mean()), 3) for c in m.columns
                               if c not in ("date", "tavg", "tmin", "tmax", "tavg_openmeteo")
                               and pd.api.types.is_numeric_dtype(m[c]) and not pd.api.types.is_bool_dtype(m[c])},
        "search_meta": s.attrs.get("meta", {}),
    }
    if save:
        PROC.mkdir(parents=True, exist_ok=True)
        m.to_csv(PROC / f"merged_{source}.csv", index=False, encoding="utf-8")
        (PROC / f"quality_{source}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
        if verbose:
            print(f"saved data/processed/merged_{source}.csv ({len(m)} rows)")
    m.attrs["quality"] = rep
    return m


if __name__ == "__main__":
    import sys
    for src in (sys.argv[1:] or ["google", "naver"]):
        if src == "google" and not any((RAW / "google" / "daily").glob("*/*.csv")):
            bundled = [PROC / f"merged_google{suffix}.csv" for suffix in ("", "_weekly")]
            for path in bundled:
                if not path.is_file():
                    raise FileNotFoundError(path)
            print("[google] raw daily windows absent; using existing data/processed/merged_google{,_weekly}.csv")
            continue
        try:
            m = build_merged(src)
            print("  share of zero days:", m.attrs["quality"]["share_of_zero_days"])
            if src == "google":
                build_merged_weekly(src)
            else:
                r = m.attrs["quality"]["search_meta"]["anchor_ratios"]
                for k, v in r.items():
                    if not k.endswith("__max_abs_diff_after_rescale"):
                        assert abs(v - 1) < 0.01, f"anchor ratio {k}={v} not ~1"
                print("  anchor ratios:", r)
                build_merged_naver_weekly(daily=m)
        except FileNotFoundError as ex:
            print(f"[{src}] skipped: {ex}")
