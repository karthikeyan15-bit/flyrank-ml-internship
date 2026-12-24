from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
import warehouse_utils as wu


def main() -> None:
    out_dir = ROOT / "work" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_path = out_dir / "dev_frame_2026_05.parquet"
    wf_path = out_dir / "wf_frame_2026_04.parquet"

    if dev_path.exists():
        dev_df = wu.load_parquet(dev_path)
        dev_stats = {
            "decision_date": "2026-05-01",
            "final_rows": int(len(dev_df)),
            "final_clients": int(dev_df["client_hash_id"].nunique()),
            "base_rate": float(dev_df["label_declined"].mean()),
        }
    else:
        dev_df, dev_stats = wu.build_decision_frame(
            "2026-05-01", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"]
        )
        wu.save_parquet(dev_df, dev_path)

    if wf_path.exists():
        wf_df = wu.load_parquet(wf_path)
        wf_stats = {
            "decision_date": "2026-04-01",
            "final_rows": int(len(wf_df)),
            "final_clients": int(wf_df["client_hash_id"].nunique()),
            "base_rate": float(wf_df["label_declined"].mean()),
        }
    else:
        wf_df, wf_stats = wu.build_decision_frame(
            "2026-04-01", ["2026-01", "2026-02", "2026-03", "2026-04"]
        )
        wu.save_parquet(wf_df, wf_path)

    print("DEV STATS:", json.dumps(dev_stats, indent=2))
    print("WF  STATS:", json.dumps(wf_stats, indent=2))

    # Signal audit mini-tests on dev_df (2026-05-01)
    y = dev_df["label_declined"]
    base = float(y.mean())

    def bucket_table(col_or_series: pd.Series, name: str) -> list[dict]:
        tmp = pd.DataFrame({"bucket": col_or_series.astype(str), "y": y})
        g = tmp.groupby("bucket", observed=False).agg(n=("y", "size"), decline_rate=("y", "mean")).reset_index()
        return [
            {
                "signal": name,
                "bucket": str(r["bucket"]),
                "n": int(r["n"]),
                "decline_rate": round(float(r["decline_rate"]), 4),
                "lift_vs_base": round(float(r["decline_rate"] - base), 4),
            }
            for _, r in g.iterrows()
        ]

    # 1. Spike / surge momentum (last30 vs first30 clicks)
    spike_ratio = (dev_df["clicks_last30"] + 1.0) / (dev_df["clicks_first30"] + 1.0)
    spike_bins = pd.cut(
        spike_ratio,
        bins=[0, 0.5, 0.8, 1.25, 2.0, 5.0, 1e9],
        labels=["<0.5x (drop)", "0.5-0.8x (dip)", "0.8-1.25x (flat)", "1.25-2x (rise)", "2-5x (surge)", "5x+ (extreme)"],
    )
    t_spike = bucket_table(spike_bins, "click_ratio_last_vs_first")

    # 2. Recent momentum (last30 vs mid30 clicks — testing "already dipping" vs "rising")
    mom_mid = dev_df["click_momentum_last_vs_mid"]
    mom_bins = pd.cut(
        mom_mid,
        bins=[0, 0.6, 0.8, 1.2, 2.0, 1e9],
        labels=["<0.6x (steep_dip)", "0.6-0.8x (dip)", "0.8-1.2x (steady)", "1.2-2x (rising)", "2x+ (spiking)"],
    )
    t_mom = bucket_table(mom_bins, "click_momentum_last_vs_mid")

    # 3. Position bands (weighted avg position 90d)
    pos_bins = pd.cut(
        dev_df["wavg_position_90d"],
        bins=[-0.01, 3.0, 10.0, 20.0, 1e9],
        labels=["0-3 (top_3)", "3-10 (page_1)", "10-20 (striking)", "20+ (deep)"],
    )
    t_pos = bucket_table(pos_bins, "wavg_position_90d")

    # 4. Content age tiers
    age_bins = pd.cut(
        dev_df["content_age_days"],
        bins=[-1, 30, 90, 180, 365, 1e9],
        labels=["0-30d (new)", "31-90d", "91-180d", "181-365d", "365d+"],
    )
    t_age = bucket_table(age_bins, "content_age_days")

    # 5. CTR bands
    ctr_bins = pd.cut(
        dev_df["ctr_90d_pct"],
        bins=[-0.01, 0.5, 1.5, 3.5, 1e9],
        labels=["<0.5%", "0.5-1.5%", "1.5-3.5%", "3.5%+"],
    )
    t_ctr = bucket_table(ctr_bins, "ctr_90d_pct")

    # 6. Word count (where present)
    wc_valid = dev_df[dev_df["has_word_count"] == 1].copy()
    wc_bins = pd.cut(
        wc_valid["word_count"],
        bins=[0, 1000, 2000, 3500, 1e9],
        labels=["<1000", "1000-2000", "2000-3500", "3500+"],
    )
    t_wc = (
        pd.DataFrame({"bucket": wc_bins.astype(str), "y": wc_valid["label_declined"]})
        .groupby("bucket", observed=False)
        .agg(n=("y", "size"), decline_rate=("y", "mean"))
        .reset_index()
    )
    t_wc_list = [
        {
            "signal": "word_count (non-null)",
            "bucket": str(r["bucket"]),
            "n": int(r["n"]),
            "decline_rate": round(float(r["decline_rate"]), 4),
            "lift_vs_base": round(float(r["decline_rate"] - base), 4),
        }
        for _, r in t_wc.iterrows()
    ]

    # 7. Active GSC days
    days_bins = pd.cut(
        dev_df["active_gsc_days_90d"],
        bins=[0, 30, 60, 85, 91],
        labels=["1-30d", "31-60d", "61-85d", "86-90d"],
    )
    t_days = bucket_table(days_bins, "active_gsc_days_90d")

    audit = {
        "dev_stats": dev_stats,
        "wf_stats": wf_stats,
        "tables": {
            "spike_last_vs_first": t_spike,
            "momentum_last_vs_mid": t_mom,
            "position_band": t_pos,
            "content_age": t_age,
            "ctr_band": t_ctr,
            "word_count": t_wc_list,
            "active_gsc_days": t_days,
        },
        "spearman": {
            c: round(float(dev_df[c].corr(y, method="spearman")), 4)
            for c in wu.NUMERIC_FEATURES
        },
    }
    (out_dir / "w04_signal_audit.json").write_text(json.dumps(audit, indent=2))
    for k, rows in audit["tables"].items():
        print(f"\n--- {k} ---")
        print(pd.DataFrame(rows).to_string(index=False))
    print("\nTop Spearman correlations:")
    print(pd.Series(audit["spearman"]).sort_values(key=abs, ascending=False).head(12).to_string())


if __name__ == "__main__":
    main()
