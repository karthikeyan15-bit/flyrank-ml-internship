from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
import warehouse_utils as wu

KS = (10, 20, 30, 50, 75, 100, 150, 200)


def compute_rule_baseline(df: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Audited transparent rule baseline grounded in the w04 signal audit (frozen before modeling):
      +3 pts: recent surge (click_momentum_last_vs_mid >= 2.0)
      +2 pts: 90d surge >= 5.0x (clicks_last30+1)/(clicks_first30+1) >= 5.0
      +1 pt : mature established page (content_age_days >= 90 and active_gsc_days_90d >= 60)
      +1 pt : low CTR on visible page (ctr_90d_pct < 0.5)
      -2 pts: ramping new page guard (content_age_days <= 30 or active_gsc_days_90d <= 30)
    Tie-breaker: normalized log_clicks_last30 (prioritizes higher click-volume exposure).
    """
    mom = df["click_momentum_last_vs_mid"]
    surge_90 = (df["clicks_last30"] + 1.0) / (df["clicks_first30"] + 1.0)
    is_new = (df["content_age_days"] <= 30) | (df["active_gsc_days_90d"] <= 30)
    is_mature = (df["content_age_days"] >= 90) & (df["active_gsc_days_90d"] >= 60)

    pts = (
        3.0 * (mom >= 2.0).astype(float)
        + 2.0 * (surge_90 >= 5.0).astype(float)
        + 1.0 * is_mature.astype(float)
        + 1.0 * (df["ctr_90d_pct"] < 0.5).astype(float)
        - 2.0 * is_new.astype(float)
    )
    tie = df["log_clicks_last30"].to_numpy() / (df["log_clicks_last30"].max() + 1e-9) * 0.5
    score = pts.to_numpy() + tie

    reasons, actions = [], []
    for i, r in df.iterrows():
        rc = []
        if r["click_momentum_last_vs_mid"] >= 2.0:
            rc.append("mom_spike_2x")
        if (r["clicks_last30"] + 1.0) / (r["clicks_first30"] + 1.0) >= 5.0:
            rc.append("surge_90d_5x")
        if r["content_age_days"] >= 90 and r["active_gsc_days_90d"] >= 60:
            rc.append("mature_established")
        if r["ctr_90d_pct"] < 0.5:
            rc.append("low_ctr_visible")
        if r["content_age_days"] <= 30 or r["active_gsc_days_90d"] <= 30:
            rc.append("ramping_new_guard")
        if not rc:
            rc.append("steady_baseline_review")
        reasons.append("|".join(rc))
        if "ramping_new_guard" in rc:
            actions.append("monitor_only")
        elif "mom_spike_2x" in rc or "surge_90d_5x" in rc:
            actions.append("review_before_revert")
        elif "low_ctr_visible" in rc:
            actions.append("refresh_and_review_ctr")
        else:
            actions.append("refresh_review")
    return score, reasons, actions


def make_models() -> dict[str, object]:
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=wu.RANDOM_STATE)),
        ]),
        "decision_tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=50, random_state=wu.RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=30, n_jobs=-1, random_state=wu.RANDOM_STATE
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=4, max_iter=150, min_samples_leaf=40, learning_rate=0.06, random_state=wu.RANDOM_STATE
        ),
    }


def main() -> None:
    out_dir = ROOT / "work" / "outputs"
    dev_df = wu.load_parquet(out_dir / "dev_frame_2026_05.parquet")
    wf_df = wu.load_parquet(out_dir / "wf_frame_2026_04.parquet")

    X_dev, feat_cols = wu.build_feature_matrix(dev_df)
    y_dev = dev_df["label_declined"].astype(int).to_numpy()
    groups = dev_df["client_hash_id"].to_numpy()

    rule_scores, rule_reasons, rule_actions = compute_rule_baseline(dev_df)
    naive_dip_scores = -dev_df["click_momentum_last_vs_mid"].to_numpy()  # steepest dip first

    gkf = GroupKFold(n_splits=5)
    fold_records: dict[str, list[dict]] = {
        "audited_rule": [],
        "naive_dip_watchlist": [],
        **{m: [] for m in make_models()},
    }
    oof_probs = {m: np.zeros(len(dev_df), dtype=float) for m in make_models()}
    fold_id = np.zeros(len(dev_df), dtype=int)

    for f_idx, (tr, te) in enumerate(gkf.split(X_dev, y_dev, groups)):
        fold_id[te] = f_idx
        fold_records["audited_rule"].append(wu.eval_ranking_metrics(y_dev[te], rule_scores[te], KS))
        fold_records["naive_dip_watchlist"].append(wu.eval_ranking_metrics(y_dev[te], naive_dip_scores[te], KS))
        for m_name, model in make_models().items():
            model.fit(X_dev.iloc[tr], y_dev[tr])
            p = model.predict_proba(X_dev.iloc[te])[:, 1]
            oof_probs[m_name][te] = p
            fold_records[m_name].append(wu.eval_ranking_metrics(y_dev[te], p, KS))

    summary_rows = []
    for name, recs in fold_records.items():
        df_r = pd.DataFrame(recs)
        row = {"method": name}
        for col in ["p_at_10", "p_at_20", "p_at_30", "p_at_50", "p_at_75", "p_at_100", "p_at_150", "p_at_200", "roc_auc", "average_precision"]:
            row[f"{col}_mean"] = round(float(df_r[col].mean()), 4)
            row[f"{col}_sd"] = round(float(df_r[col].std(ddof=1)), 4)
        row["p_at_50_folds"] = [round(float(x), 4) for x in df_r["p_at_50"].tolist()]
        summary_rows.append(row)

    print("=== GroupKFold-5 Comparison on Dev Frame (2026-05-01, base_rate={:.4f}) ===".format(y_dev.mean()))
    disp = pd.DataFrame(summary_rows)[["method", "p_at_10_mean", "p_at_20_mean", "p_at_50_mean", "p_at_50_sd", "p_at_100_mean", "roc_auc_mean", "average_precision_mean"]]
    print(disp.to_string(index=False))
    for r in summary_rows:
        print(f"  {r['method']:24} p@50 folds = {r['p_at_50_folds']}")

    # Boundary experiment: Stratified random 5-fold vs GroupKFold-5 on Random Forest & HistGB
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=wu.RANDOM_STATE)
    rand_records = {m: [] for m in ["random_forest", "hist_gradient_boosting"]}
    for tr, te in skf.split(X_dev, y_dev):
        for m_name in ["random_forest", "hist_gradient_boosting"]:
            model = make_models()[m_name]
            model.fit(X_dev.iloc[tr], y_dev[tr])
            p = model.predict_proba(X_dev.iloc[te])[:, 1]
            rand_records[m_name].append(wu.eval_ranking_metrics(y_dev[te], p, KS))

    boundary = {}
    for m_name, recs in rand_records.items():
        dfr = pd.DataFrame(recs)
        dfg = pd.DataFrame(fold_records[m_name])
        boundary[m_name] = {
            "random_row_p50_mean": round(float(dfr["p_at_50"].mean()), 4),
            "random_row_auc_mean": round(float(dfr["roc_auc"].mean()), 4),
            "client_grouped_p50_mean": round(float(dfg["p_at_50"].mean()), 4),
            "client_grouped_auc_mean": round(float(dfg["roc_auc"].mean()), 4),
        }
    print("\n=== Boundary Experiment (Random Row Split vs Client GroupKFold-5) ===")
    print(json.dumps(boundary, indent=2))

    # Walk-forward: train on 2026-04-01, evaluate unchanged on 2026-05-01
    X_wf, _ = wu.build_feature_matrix(wf_df, reference_columns=feat_cols)
    y_wf = wf_df["label_declined"].astype(int).to_numpy()
    wf_rule, _, _ = compute_rule_baseline(dev_df)
    wf_results = {
        "train_decision_date": "2026-04-01",
        "eval_decision_date": "2026-05-01",
        "train_rows": int(len(wf_df)),
        "eval_rows": int(len(dev_df)),
        "eval_base_rate": float(y_dev.mean()),
        "audited_rule": wu.eval_ranking_metrics(y_dev, wf_rule, KS),
    }
    for m_name, model in make_models().items():
        model.fit(X_wf, y_wf)
        p_eval = model.predict_proba(X_dev)[:, 1]
        wf_results[m_name] = wu.eval_ranking_metrics(y_dev, p_eval, KS)
    print("\n=== Walk-Forward (Train 2026-04-01 -> Eval 2026-05-01) ===")
    for k in ["audited_rule", *make_models().keys()]:
        print(f"  {k:24} p@50={wf_results[k]['p_at_50']:.4f} auc={wf_results[k]['roc_auc']:.4f} ap={wf_results[k]['average_precision']:.4f}")

    # Permutation importance on full dev HistGB + RF (in-fold or last fold for honesty)
    tr0, te0 = next(gkf.split(X_dev, y_dev, groups))
    hgb0 = make_models()["hist_gradient_boosting"].fit(X_dev.iloc[tr0], y_dev[tr0])
    perm = permutation_importance(hgb0, X_dev.iloc[te0], y_dev[te0], n_repeats=10, random_state=wu.RANDOM_STATE, scoring="roc_auc")
    imp_df = pd.DataFrame({"feature": feat_cols, "importance_mean": perm.importances_mean, "importance_sd": perm.importances_std}).sort_values("importance_mean", ascending=False)
    print("\n=== Top 12 Permutation Importances (HistGB held-out fold 0) ===")
    print(imp_df.head(12).round(4).to_string(index=False))

    # Error analysis on OOF HistGB scores (within-fold rank normalized for fair pooled inspection)
    eval_df = dev_df[["client_hash_id", "content_hash_id", "impressions_90d", "clicks_last30", "clicks_mid30", "clicks_first30", "clicks_next_30d", "click_momentum_last_vs_mid", "content_age_days", "wavg_position_90d", "ctr_90d_pct", "label_declined"]].copy()
    eval_df["rule_score"] = rule_scores
    eval_df["rule_reasons"] = rule_reasons
    eval_df["rule_action"] = rule_actions
    eval_df["histgb_oof_prob"] = oof_probs["hist_gradient_boosting"]
    eval_df["rf_oof_prob"] = oof_probs["random_forest"]
    eval_df["fold"] = fold_id
    eval_df["histgb_fold_pct"] = eval_df.groupby("fold")["histgb_oof_prob"].rank(pct=True)

    high_fp = eval_df[(eval_df["histgb_fold_pct"] >= 0.90) & (eval_df["label_declined"] == 0)]
    high_fn = eval_df[(eval_df["histgb_fold_pct"] <= 0.30) & (eval_df["label_declined"] == 1)]
    print(f"\nError analysis: top-decile FPs={len(high_fp)} (med mom_mid={high_fp['click_momentum_last_vs_mid'].median():.2f}, med age={high_fp['content_age_days'].median():.0f}d)")
    print(f"Error analysis: bottom-30% FNs={len(high_fn)} (med mom_mid={high_fn['click_momentum_last_vs_mid'].median():.2f}, med age={high_fn['content_age_days'].median():.0f}d)")

    out_payload = {
        "dev_decision_date": "2026-05-01",
        "dev_rows": int(len(dev_df)),
        "dev_clients": int(dev_df["client_hash_id"].nunique()),
        "dev_base_rate": float(y_dev.mean()),
        "group_kfold_summary": summary_rows,
        "boundary_experiment": boundary,
        "walk_forward": wf_results,
        "top_permutation_importance_fold0": imp_df.head(15).to_dict(orient="records"),
        "error_analysis": {
            "top_decile_fp_count": int(len(high_fp)),
            "top_decile_fp_median_mom_mid": float(high_fp["click_momentum_last_vs_mid"].median()),
            "top_decile_fp_median_age_days": float(high_fp["content_age_days"].median()),
            "bottom_30pct_fn_count": int(len(high_fn)),
            "bottom_30pct_fn_median_mom_mid": float(high_fn["click_momentum_last_vs_mid"].median()),
            "bottom_30pct_fn_median_age_days": float(high_fn["content_age_days"].median()),
        },
    }
    (out_dir / "w05_dev_modeling.json").write_text(json.dumps(out_payload, indent=2))
    wu.save_parquet(eval_df, out_dir / "dev_eval_predictions.parquet")
    print("\nSaved work/outputs/w05_dev_modeling.json")


if __name__ == "__main__":
    main()
