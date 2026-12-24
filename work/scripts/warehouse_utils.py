from __future__ import annotations

import os
import pathlib
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "FlyRank/internship-warehouse"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "log_impressions_90d",
    "log_clicks_90d",
    "log_impressions_last30",
    "log_clicks_last30",
    "ctr_90d_pct",
    "ctr_last30_pct",
    "ctr_delta_pp",
    "wavg_position_90d",
    "wavg_position_last30",
    "pos_delta_last_vs_mid",
    "imp_momentum_last_vs_mid",
    "imp_momentum_last_vs_first",
    "click_momentum_last_vs_mid",
    "click_momentum_last_vs_first",
    "click_ratio_last_to_avg",
    "active_gsc_days_90d",
    "active_click_days_90d",
    "content_age_days",
    "has_word_count",
    "word_count_filled",
    "has_keyword_data",
    "log_search_volume",
    "competition_filled",
    "cpc_filled",
]

CATEGORICAL_FEATURES = [
    "content_type",
    "main_intent",
    "competition_level",
]

EXCLUDED_FIELDS = {
    "client_hash_id": "Pseudonymous client identifier — grouping/splitting only, never a feature.",
    "content_hash_id": "Pseudonymous content identifier — joining/dedup only, never a feature.",
    "keyword_hash_id": "Pseudonymous keyword hash — never a feature.",
    "url_hash_id": "Pseudonymous URL hash — never a feature.",
    "last_optimized_date": "Product decision history (already-chosen intervention), not an observable signal.",
    "optimization_eligible_date": "Product decision eligibility field, not an observable signal.",
    "provider_used": "Internal LLM generation metadata; excluded per data dictionary.",
    "model_used": "Internal LLM generation metadata; excluded per data dictionary.",
    "clicks_next_30d": "Future outcome window metric (strictly after decision_date) — label ingredient only.",
    "impressions_next_30d": "Future outcome window metric (strictly after decision_date).",
    "label_declined": "Target label defined from future-window clicks.",
    "fact_content_query_90d.*": "Fixed 2026-04-02..2026-06-30 query table overlaps May/June windows; excluded from prediction frame.",
}


def resolve_hf_token() -> str | None:
    """Resolve HF read token from env, Colab Secrets, or local HF cache without hardcoding."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    try:
        from google.colab import userdata  # type: ignore

        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok.strip()
    except Exception:
        pass
    cache_tok = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    if cache_tok.exists():
        return cache_tok.read_text().strip()
    return None


def get_warehouse_paths(months: Iterable[str]) -> dict[str, object]:
    """Download/locate cached Parquet paths for dimensions and requested monthly partitions."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import constants

    constants.HF_HUB_DISABLE_XET = True
    constants.HF_HUB_DOWNLOAD_TIMEOUT = 120
    tok = resolve_hf_token()

    def _fetch(rel_path: str) -> str:
        local_override = pathlib.Path.home() / ".cache" / "huggingface" / "flyrank_local" / rel_path
        if local_override.exists() and local_override.stat().st_size > 0:
            return local_override.as_posix()
        try:
            p = hf_hub_download(REPO_ID, rel_path, repo_type="dataset", local_files_only=True)
            return pathlib.Path(p).as_posix()
        except Exception:
            p = hf_hub_download(REPO_ID, rel_path, repo_type="dataset", token=tok)
            return pathlib.Path(p).as_posix()

    return {
        "dim_clients": _fetch("dim_clients.parquet"),
        "dim_content": _fetch("dim_content.parquet"),
        "fact_query_90d": _fetch("fact_content_query_90d.parquet"),
        "fact_months": [_fetch(f"fact_content_daily_performance/month={m}/data_0.parquet") for m in months],
    }


def build_decision_frame(
    decision_date: str,
    months: list[str],
    min_impressions_90d: int = 1000,
    min_clicks_last30: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """
    Build a leakage-controlled per-(client, content) dataframe at `decision_date`.

    Feature window: [decision_date - 90 days, decision_date - 1 day]
      - first_30d: [decision_date - 90d, decision_date - 61d]
      - mid_30d:   [decision_date - 60d, decision_date - 31d]
      - last_30d:  [decision_date - 30d, decision_date - 1d]
    Outcome window:  [decision_date, decision_date + 29d] (30 days, strictly future)
    """
    paths = get_warehouse_paths(months)
    con = duckdb.connect()
    fact_list_sql = "[" + ", ".join(f"'{p}'" for p in paths["fact_months"]) + "]"
    dim_clients_sql = f"read_parquet('{paths['dim_clients']}')"
    dim_content_sql = f"read_parquet('{paths['dim_content']}')"

    # Audit counts before client/outcome filtering
    audit_sql = f"""
    WITH d AS (SELECT DATE '{decision_date}' AS dt),
    eligible_clients AS (
        SELECT client_hash_id
        FROM {dim_clients_sql}, d
        WHERE has_gsc_access IS TRUE
          AND gsc_data_start IS NOT NULL
          AND gsc_data_start <= d.dt - INTERVAL 90 DAY
    ),
    client_out_days AS (
        SELECT f.client_hash_id,
               COUNT(DISTINCT CASE WHEN f.report_date BETWEEN d.dt AND d.dt + INTERVAL 29 DAY
                                    AND f.gsc_data_available IS TRUE THEN f.report_date END) AS outcome_gsc_days
        FROM read_parquet({fact_list_sql}) f, d
        WHERE f.report_date BETWEEN d.dt AND d.dt + INTERVAL 29 DAY
        GROUP BY 1
    )
    SELECT (SELECT COUNT(*) FROM {dim_clients_sql}) AS total_clients,
           (SELECT COUNT(*) FROM eligible_clients) AS history_eligible_clients,
           (SELECT COUNT(*) FROM eligible_clients e JOIN client_out_days o USING (client_hash_id) WHERE o.outcome_gsc_days > 0) AS active_outcome_clients
    """
    total_clients, hist_clients, active_out_clients = con.sql(audit_sql).fetchall()[0]

    query = f"""
    WITH d AS (SELECT DATE '{decision_date}' AS dt),
    eligible_clients AS (
        SELECT c.client_hash_id
        FROM {dim_clients_sql} c, d
        WHERE c.has_gsc_access IS TRUE
          AND c.gsc_data_start IS NOT NULL
          AND c.gsc_data_start <= d.dt - INTERVAL 90 DAY
    ),
    client_outcome_active AS (
        SELECT f.client_hash_id
        FROM read_parquet({fact_list_sql}) f, d
        WHERE f.report_date BETWEEN d.dt AND d.dt + INTERVAL 29 DAY
          AND f.gsc_data_available IS TRUE
        GROUP BY 1
        HAVING COUNT(DISTINCT f.report_date) > 0
    ),
    daily_agg AS (
        SELECT
            f.client_hash_id,
            f.content_hash_id,
            -- Pre-decision 90d totals
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt - INTERVAL 1 DAY THEN f.gsc_impressions ELSE 0 END) AS impressions_90d,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt - INTERVAL 1 DAY THEN f.gsc_clicks ELSE 0 END) AS clicks_90d,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt - INTERVAL 1 DAY AND f.gsc_impressions > 0 THEN 1 ELSE 0 END) AS active_gsc_days_90d,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt - INTERVAL 1 DAY AND f.gsc_clicks > 0 THEN 1 ELSE 0 END) AS active_click_days_90d,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt - INTERVAL 1 DAY AND f.gsc_impressions > 0 THEN f.gsc_sum_position ELSE 0 END) AS sum_pos_90d,
            -- Sub-windows (30d each)
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt - INTERVAL 61 DAY THEN f.gsc_impressions ELSE 0 END) AS impressions_first30,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt - INTERVAL 61 DAY THEN f.gsc_clicks ELSE 0 END) AS clicks_first30,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 60 DAY AND d.dt - INTERVAL 31 DAY THEN f.gsc_impressions ELSE 0 END) AS impressions_mid30,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 60 DAY AND d.dt - INTERVAL 31 DAY THEN f.gsc_clicks ELSE 0 END) AS clicks_mid30,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 60 DAY AND d.dt - INTERVAL 31 DAY AND f.gsc_impressions > 0 THEN f.gsc_sum_position ELSE 0 END) AS sum_pos_mid30,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 30 DAY AND d.dt - INTERVAL 1 DAY THEN f.gsc_impressions ELSE 0 END) AS impressions_last30,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 30 DAY AND d.dt - INTERVAL 1 DAY THEN f.gsc_clicks ELSE 0 END) AS clicks_last30,
            SUM(CASE WHEN f.report_date BETWEEN d.dt - INTERVAL 30 DAY AND d.dt - INTERVAL 1 DAY AND f.gsc_impressions > 0 THEN f.gsc_sum_position ELSE 0 END) AS sum_pos_last30,
            -- Outcome window (strictly future: [decision_date, decision_date + 29d])
            SUM(CASE WHEN f.report_date BETWEEN d.dt AND d.dt + INTERVAL 29 DAY THEN f.gsc_impressions ELSE 0 END) AS impressions_next_30d,
            SUM(CASE WHEN f.report_date BETWEEN d.dt AND d.dt + INTERVAL 29 DAY THEN f.gsc_clicks ELSE 0 END) AS clicks_next_30d
        FROM read_parquet({fact_list_sql}) f
        CROSS JOIN d
        INNER JOIN eligible_clients ec USING (client_hash_id)
        INNER JOIN client_outcome_active coa USING (client_hash_id)
        WHERE f.report_date BETWEEN d.dt - INTERVAL 90 DAY AND d.dt + INTERVAL 29 DAY
          AND f.gsc_data_available IS TRUE
        GROUP BY 1, 2
        HAVING impressions_90d >= {int(min_impressions_90d)}
           AND clicks_last30 >= {int(min_clicks_last30)}
    )
    SELECT
        a.*,
        DATE_DIFF('day', m.content_created_date, d.dt) AS content_age_days,
        m.content_type,
        m.main_intent,
        m.word_count,
        m.search_volume,
        m.competition,
        m.competition_level,
        m.cpc
    FROM daily_agg a
    CROSS JOIN d
    INNER JOIN {dim_content_sql} m
        ON a.content_hash_id = m.content_hash_id
       AND a.client_hash_id = m.client_hash_id
    WHERE m.is_published IS TRUE
      AND m.is_deleted IS NOT TRUE
      AND m.content_created_date IS NOT NULL
      AND m.content_created_date < d.dt
    """
    df = con.sql(query).df()

    # Deterministic feature engineering (pre-decision only)
    df["decision_date"] = decision_date
    df["label_declined"] = (df["clicks_next_30d"] < 0.80 * df["clicks_last30"]).astype(int)

    df["log_impressions_90d"] = np.log1p(df["impressions_90d"].clip(lower=0))
    df["log_clicks_90d"] = np.log1p(df["clicks_90d"].clip(lower=0))
    df["log_impressions_last30"] = np.log1p(df["impressions_last30"].clip(lower=0))
    df["log_clicks_last30"] = np.log1p(df["clicks_last30"].clip(lower=0))

    df["ctr_90d_pct"] = 100.0 * df["clicks_90d"] / df["impressions_90d"].replace(0, np.nan)
    df["ctr_last30_pct"] = 100.0 * df["clicks_last30"] / df["impressions_last30"].replace(0, np.nan)
    ctr_mid30_pct = 100.0 * df["clicks_mid30"] / df["impressions_mid30"].replace(0, np.nan)
    df["ctr_delta_pp"] = (df["ctr_last30_pct"] - ctr_mid30_pct.fillna(df["ctr_last30_pct"])).fillna(0.0)
    df["ctr_90d_pct"] = df["ctr_90d_pct"].fillna(0.0)
    df["ctr_last30_pct"] = df["ctr_last30_pct"].fillna(0.0)

    df["wavg_position_90d"] = (df["sum_pos_90d"] / df["impressions_90d"].replace(0, np.nan)).fillna(0.0)
    df["wavg_position_last30"] = (df["sum_pos_last30"] / df["impressions_last30"].replace(0, np.nan)).fillna(df["wavg_position_90d"])
    wavg_pos_mid30 = (df["sum_pos_mid30"] / df["impressions_mid30"].replace(0, np.nan)).fillna(df["wavg_position_last30"])
    df["pos_delta_last_vs_mid"] = (df["wavg_position_last30"] - wavg_pos_mid30).fillna(0.0)

    df["imp_momentum_last_vs_mid"] = (df["impressions_last30"] + 10.0) / (df["impressions_mid30"] + 10.0)
    df["imp_momentum_last_vs_first"] = (df["impressions_last30"] + 10.0) / (df["impressions_first30"] + 10.0)
    df["click_momentum_last_vs_mid"] = (df["clicks_last30"] + 1.0) / (df["clicks_mid30"] + 1.0)
    df["click_momentum_last_vs_first"] = (df["clicks_last30"] + 1.0) / (df["clicks_first30"] + 1.0)
    df["click_ratio_last_to_avg"] = df["clicks_last30"] / ((df["clicks_90d"] / 3.0) + 1.0)

    df["has_word_count"] = df["word_count"].notna().astype(int)
    df["word_count_filled"] = df["word_count"].fillna(0.0)
    df["has_keyword_data"] = df["search_volume"].notna().astype(int)
    df["log_search_volume"] = np.log1p(df["search_volume"].fillna(0.0).clip(lower=0))
    df["competition_filled"] = df["competition"].fillna(0.0)
    df["cpc_filled"] = df["cpc"].fillna(0.0)

    for cat in CATEGORICAL_FEATURES:
        df[cat] = df[cat].fillna("unknown").astype(str).replace({"": "unknown", "nan": "unknown"})

    stats = {
        "decision_date": decision_date,
        "total_dim_clients": int(total_clients),
        "history_eligible_clients": int(hist_clients),
        "active_outcome_clients": int(active_out_clients),
        "final_rows": int(len(df)),
        "final_clients": int(df["client_hash_id"].nunique()),
        "base_rate": float(df["label_declined"].mean()) if len(df) else 0.0,
    }
    return df, stats


def build_feature_matrix(df: pd.DataFrame, reference_columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Convert pre-decision features into an aligned numeric matrix (one-hot encoding categoricals)."""
    num = df[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cat = pd.get_dummies(df[CATEGORICAL_FEATURES].fillna("unknown").astype(str), prefix=CATEGORICAL_FEATURES, dtype=float)
    X = pd.concat([num.reset_index(drop=True), cat.reset_index(drop=True)], axis=1)
    if reference_columns is not None:
        X = X.reindex(columns=reference_columns, fill_value=0.0)
    return X, list(X.columns)


def save_parquet(df: pd.DataFrame, path: str | pathlib.Path) -> None:
    """Write a DataFrame to Parquet via DuckDB (no pyarrow dependency required)."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("_df_out", df)
    con.execute(f"COPY _df_out TO '{p.as_posix()}' (FORMAT PARQUET)")


def load_parquet(path: str | pathlib.Path) -> pd.DataFrame:
    """Read a Parquet file into a DataFrame via DuckDB (no pyarrow dependency required)."""
    p = pathlib.Path(path)
    return duckdb.connect().sql(f"SELECT * FROM read_parquet('{p.as_posix()}')").df()


def precision_at_k(y_true: Iterable[int], scores: Iterable[float], k: int) -> float:
    y = np.asarray(list(y_true), dtype=float)
    s = np.asarray(list(scores), dtype=float)
    if len(y) == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    return float(y[order[: min(k, len(y))]].mean())


def eval_ranking_metrics(
    y_true: Iterable[int],
    scores: Iterable[float],
    ks: tuple[int, ...] = (10, 20, 30, 50, 75, 100, 150, 200),
) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(list(y_true), dtype=int)
    s = np.asarray(list(scores), dtype=float)
    out = {f"p_at_{k}": precision_at_k(y, s, k) for k in ks}
    out["base_rate"] = float(y.mean()) if len(y) else 0.0
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["average_precision"] = float(average_precision_score(y, s))
    else:
        out["roc_auc"] = 0.0
        out["average_precision"] = 0.0
    return out
