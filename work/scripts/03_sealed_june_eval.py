from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
import warehouse_utils as wu

spec = importlib.util.spec_from_file_location("bm", ROOT / "work" / "scripts" / "02_baseline_and_models.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

KS = (10, 20, 30, 50, 75, 100, 150, 200)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, qs))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_cnt = np.clip(np.histogram(expected, bins=edges)[0] / len(expected), 1e-4, None)
    a_cnt = np.clip(np.histogram(actual, bins=edges)[0] / len(actual), 1e-4, None)
    return float(np.sum((a_cnt - e_cnt) * np.log(a_cnt / e_cnt)))


def main() -> None:
    out_dir = ROOT / "work" / "outputs"
    fig_dir = ROOT / "work" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dev_df = wu.load_parquet(out_dir / "dev_frame_2026_05.parquet")
    sealed_path = out_dir / "sealed_frame_2026_06.parquet"
    if sealed_path.exists():
        sealed_df = wu.load_parquet(sealed_path)
        sealed_stats = {
            "decision_date": "2026-06-01",
            "final_rows": int(len(sealed_df)),
            "final_clients": int(sealed_df["client_hash_id"].nunique()),
            "base_rate": float(sealed_df["label_declined"].mean()),
        }
    else:
        sealed_df, sealed_stats = wu.build_decision_frame(
            "2026-06-01", ["2026-03", "2026-04", "2026-05", "2026-06"]
        )
        wu.save_parquet(sealed_df, sealed_path)

    X_dev, feat_cols = wu.build_feature_matrix(dev_df)
    y_dev = dev_df["label_declined"].astype(int).to_numpy()

    X_sealed, _ = wu.build_feature_matrix(sealed_df, reference_columns=feat_cols)
    y_sealed = sealed_df["label_declined"].astype(int).to_numpy()

    rule_sealed, _, _ = bm.compute_rule_baseline(sealed_df)
    naive_sealed = -sealed_df["click_momentum_last_vs_mid"].to_numpy()

    methods = {
        "audited_rule": wu.eval_ranking_metrics(y_sealed, rule_sealed, KS),
        "naive_dip_watchlist": wu.eval_ranking_metrics(y_sealed, naive_sealed, KS),
    }

    for m_name, model in bm.make_models().items():
        model.fit(X_dev, y_dev)
        p_sealed = model.predict_proba(X_sealed)[:, 1]
        methods[m_name] = wu.eval_ranking_metrics(y_sealed, p_sealed, KS)

    psi_cols = ["ctr_delta_pp", "imp_momentum_last_vs_mid", "click_momentum_last_vs_mid", "active_click_days_90d", "log_impressions_last30"]
    psi_may_to_june = {c: round(compute_psi(dev_df[c].to_numpy(), sealed_df[c].to_numpy()), 4) for c in psi_cols}
    base_shift = float(sealed_stats["base_rate"] - float(y_dev.mean()))
    alarm_triggered = abs(base_shift) > 0.10

    payload = {
        "sealed_decision_date": "2026-06-01",
        "sealed_stats": sealed_stats,
        "dev_base_rate": float(y_dev.mean()),
        "base_rate_shift_may_to_june": round(base_shift, 4),
        "outcome_drift_alarm_triggered": bool(alarm_triggered),
        "psi_may_to_june": psi_may_to_june,
        "methods": methods,
    }
    (out_dir / "capstone_sealed_receipt.json").write_text(json.dumps(payload, indent=2))

    # Render sealed June comparison chart
    labels = [
        "Dev Base Rate (May)",
        "Sealed Base Rate (June)",
        "Naive Dip Watchlist",
        "Audited Rule Baseline",
        "Logistic Regression",
        "HistGradientBoosting",
        "Random Forest (Proposed)",
    ]
    vals = [
        float(y_dev.mean()),
        float(sealed_stats["base_rate"]),
        methods["naive_dip_watchlist"]["p_at_50"],
        methods["audited_rule"]["p_at_50"],
        methods["logistic_regression"]["p_at_50"],
        methods["hist_gradient_boosting"]["p_at_50"],
        methods["random_forest"]["p_at_50"],
    ]
    colors = ["#94a3b8", "#d97706", "#ef4444", "#64748b", "#3b82f6", "#6366f1", "#0d9488"]
    fig, ax = plt.subplots(figsize=(8.4, 4.3), dpi=150)
    bars = ax.barh(labels, vals, color=colors, alpha=0.92)
    for b, v in zip(bars, vals):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max(vals) + 0.14)
    ax.set_xlabel("Precision@50 on Sealed June 2026 (Evaluated Once, Blind)")
    ax.set_title(f"Sealed June 2026 Evaluation ({sealed_stats['final_rows']:,} pages, {sealed_stats['final_clients']} clients)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "sealed_june.svg")
    plt.close(fig)

    print("=== SEALED JUNE 2026 EVALUATION (EVALUATED ONCE, BLIND) ===")
    print(f"Rows={sealed_stats['final_rows']:,} | Clients={sealed_stats['final_clients']} | Base rate={sealed_stats['base_rate']:.4f} (May={y_dev.mean():.4f}, shift={base_shift:+.4f}, alarm={alarm_triggered})")
    for k, v in methods.items():
        print(f"  {k:24} P@20={v['p_at_20']:.4f} | P@50={v['p_at_50']:.4f} | P@100={v['p_at_100']:.4f} | ROC AUC={v['roc_auc']:.4f} | AP={v['average_precision']:.4f}")


if __name__ == "__main__":
    main()
