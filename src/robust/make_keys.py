"""results/robust 의 요약 JSON → 보고서 자리표시자용 key,value 표(results/robust/robust_keys.csv)."""
import json, pathlib, csv
R = pathlib.Path(__file__).resolve().parents[2] / "results" / "robust"
n = json.loads((R / "asos_national_vs_seoul_summary.json").read_text())
c = json.loads((R / "coat_and_loso_summary.json").read_text())
L = c["loso"]["by_item"]
rows = {
    "nat_onset_diff_mean": n["onset_t7_median"]["diff_mean"],
    "nat_onset_diff_min": n["onset_t7_median"]["diff_min"],
    "nat_onset_diff_max": n["onset_t7_median"]["diff_max"],
    "nat_onset_order_identical": int(n["onset_t7_median"]["order_identical"]),
    "nat_surge_spearman": n["surge_t"]["spearman_seoul_vs_national"],
    "nat_surge_diff_mean": n["surge_t"]["diff_mean"],
    "coat_odd_days": c["coat"]["n_odd_days_total"],
    "coat_odd_days_mar_aug": c["coat"]["n_odd_days_months_3to8"],
    "coat_seasons_onset_changed": c["coat"]["n_seasons_onset_date_changed"],
    "pad_onset_min": L["패딩"]["onset_min"], "pad_onset_max": L["패딩"]["onset_max"],
    "pad_surge_min": L["패딩"]["surge_min"], "pad_surge_max": L["패딩"]["surge_max"],
    "long_surge_min": L["롱패딩"]["surge_min"], "long_surge_max": L["롱패딩"]["surge_max"],
    "loso_onset_order_same": c["loso"]["n_drops_onset_order_same_as_base"],
    "nat_surge_diff_min": n["surge_t"]["diff_min"], "nat_surge_diff_max": n["surge_t"]["diff_max"],
}
with open(R / "robust_keys.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["key", "value"])
    for k, v in rows.items(): w.writerow([k, v])
print("saved", R / "robust_keys.csv", len(rows))
