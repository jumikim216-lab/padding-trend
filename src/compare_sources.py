"""Cross-check Naver DataLab vs Google Trends: weekly Pearson r per overlapping item.

Both daily series are averaged into Monday-start weeks (complete weeks only).
Naver: raw DataLab ratio (merged_naver.csv). Google: backbone-calibrated daily
series (merged_google.csv). r is scale-free, so the different normalisations do
not matter. Reported: r on levels, r on log1p levels (less dominated by peaks),
and r after dropping weeks that contain a spike day (same rule as load_data.flag_spikes)
in EITHER source for that item.

Run:  .venv/bin/python -I src/compare_sources.py
Output: data/processed/source_agreement.csv
"""
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import flag_spikes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
PAIRS = {"패딩": "padding", "코트": "coat", "경량패딩": "light_padding",
         "트렌치코트": "trench_coat", "니트": "knit", "머플러": "muffler"}


def weekly(df, cols):
    d = df.set_index("date")
    wk = d.index.to_period("W-SUN").start_time
    g = d[cols].groupby(wk)
    out = g.mean()[g.size() == 7]
    out.index.name = "week_start"
    return out


def main():
    nv = pd.read_csv(PROC / "merged_naver.csv", parse_dates=["date"])
    gg = pd.read_csv(PROC / "merged_google.csv", parse_dates=["date"])
    for e in PAIRS.values():  # same spike rule applied to Google daily
        gg[e + "_spike"] = flag_spikes(gg[e])
    nw = weekly(nv, list(PAIRS) + [k + "_spike" for k in PAIRS])
    gw = weekly(gg, list(PAIRS.values()) + [e + "_spike" for e in PAIRS.values()])
    rows = []
    for k, e in PAIRS.items():
        j = pd.concat([nw[k], nw[k + "_spike"], gw[e], gw[e + "_spike"]], axis=1, join="inner").dropna()
        j.columns = ["naver", "spike", "google", "gspike"]
        clean = j[(j.spike == 0) & (j.gspike == 0)]
        post = j[j.index >= "2021-01-01"]
        rows.append({
            "item": k, "google_col": e, "weeks": len(j),
            "start": j.index.min().date(), "end": j.index.max().date(),
            "pearson_r": round(j.naver.corr(j.google), 3),
            "pearson_r_log1p": round(np.log1p(j.naver).corr(np.log1p(j.google)), 3),
            "pearson_r_excl_spike_weeks": round(clean.naver.corr(clean.google), 3),
            "weeks_excluded": int(len(j) - len(clean)),
            "google_spike_days": ", ".join(str(d.date()) for d in gg.loc[gg[e + "_spike"], "date"]),
            "pearson_r_2021on": round(post.naver.corr(post.google), 3),
        })
    out = pd.DataFrame(rows)
    out.to_csv(PROC / "source_agreement.csv", index=False, encoding="utf-8")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
