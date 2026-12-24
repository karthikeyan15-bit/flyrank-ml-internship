# Capstone Report — Refresh / Content Opportunity Scoring

- **Author:** Karthikeyan (`karthikeyan15-bit`)
- **Lane:** Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/karthikeyan15-bit/flyrank-ml-internship
- **Date:** 2026-12-24

## 0. Abstract

How should a central content team order a fixed fifty-page monthly review queue to surface search-visible pages at risk of near-term organic click decline? Using `FlyRank/internship-warehouse` (`v20260703`, 78.8M daily rows spanning `2025-01-27` to `2026-06-30`), we built strictly pre-decision 90-day feature frames for established pages (`12,732` dev pages across `21` clients at `2026-05-01`; `17,051` sealed pages across `28` clients at `2026-06-01`) predicting observed next-30-day click drops (`< 0.80x` prior 30d clicks). Under five client-grouped folds (`GroupKFold-5`), a 35-feature Random Forest ranker achieved `0.608 ± 0.084` `Precision@50` (base rate `0.428`), beating a naive "already dipping" watchlist (`0.452 ± 0.073`, `ROC AUC = 0.423`) and delivering nearly 3× lower cross-client variance than an audited rule (`0.580 ± 0.246`). Evaluated once blind on sealed June 2026 (`base rate = 0.668`, `+23.95pp` shift), the frozen Random Forest reached `0.920` `Precision@50` while the frozen rule fell to `0.500`, and both our pre-release PSI check (`0.210`) and post-label outcome-drift alarm tripped for recalibration review. The output provides a decision-support queue (`Model = order, Rule = reason`) with explicit `monitor_only` guardrails for human editors, not automated rewrites or causal claims.

## 1. Problem framing

- **Unit of analysis:** One `(client_hash_id, content_hash_id)` pair at a monthly decision instant (`2026-04-01`, `2026-05-01`, and sealed `2026-06-01`).
- **Decision & output:** Ordering the top `K = 50` eligible pages (`impressions_90d >= 1,000`, `clicks_last30 >= 10`) into a ranked review queue paired with rule-based reason codes.
- **Human action & error cost:** Content strategists inspect top-ranked rows to choose between SERP/intent refresh, CTR metadata refinement, tracking verification, or `monitor_only`. False positives waste editor capacity or disrupt climbing pages; false negatives allow silent click erosion on proven assets.
- **Why ML helps:** Short-term click momentum mean-reverts non-linearly alongside CTR shifts, position, and page maturity—patterns where fixed discrete thresholds pack top picks with single clients (`SD = 0.246`), whereas a tree ensemble smooths risk across heterogeneous sites.

## 2. Data safety

- **Source & slices:** `FlyRank/internship-warehouse` (`v20260703`): `dim_clients` (`104` clients), `dim_content` (`519,606` items), and `fact_content_daily_performance` (`2026-01` through `2026-06`), filtering strictly with `has_gsc_access IS TRUE`, `gsc_data_start <= decision_date - 90d`, and `gsc_data_available IS TRUE`.
- **Excluded fields & leakage controls:**
  - Pseudonymous IDs (`client_hash_id`, `content_hash_id`, `keyword_hash_id`, `url_hash_id`) are used solely for joining/grouping.
  - `last_optimized_date` & `optimization_eligible_date` (prior product decisions), `provider_used` & `model_used`, sparse GA4 columns (`ga4_data_available IS TRUE` on <2% of daily rows), and `fact_content_query_90d` (`2026-04-02..2026-06-30`, overlapping May/June outcome windows) are excluded from modeling.
  - Starter slice label-derived columns (`trend_direction`, `trend_pct`) never appear in warehouse models.
  - Deliberate leakage attack (`w03_feature_leakage_check.ipynb`) confirmed `GroupKFold-5` ROC AUC jumps from `0.6003` (clean) to `0.9995` when `clicks_next_30d` is injected.
- **Public-safety confirmation:** Zero client names, domains, URLs, titles, or raw queries exist in `work/` or `docs/`.

## 3. Baseline

We froze two transparent comparators before modeling (`w04_baseline_score.ipynb`):
1. **Audited Rule (`audited_rule`):** Built from the Week-4 Signal Audit (`+3` for `click_momentum_last_vs_mid >= 2.0`, `+2` for `90d surge >= 5.0x`, `+1` for mature `age >= 90d & active_days >= 60`, `+1` for `ctr < 0.5%`, `-2` ramping guard for `<=30d`, tie-broken by `log_clicks_last30`). On `GroupKFold-5`, `P@50 = 0.580 ± 0.246` (`ROC AUC = 0.576`).
2. **Anti-baseline (`naive_dip_watchlist`):** Sorting steepest recent declines first (`-click_momentum_last_vs_mid`). On `GroupKFold-5`, `P@50 = 0.452 ± 0.073`, `ROC AUC = 0.423` (below random `0.50`).

## 4. Model / analysis

- **Method:** `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=30, random_state=42)` selected for consistent cross-client and walk-forward ranking, compared against `LogisticRegression`, `DecisionTreeClassifier`, and `HistGradientBoostingClassifier`.
- **Target:** `label_declined = (clicks_next_30d < 0.80 * clicks_last30)` measured strictly in `[decision_date, decision_date + 29d]`.
- **Features (35 total):** 24 pre-decision numeric signals (`log_impressions_90d/last30`, `log_clicks_90d/last30`, `ctr_90d_pct/last30`, `ctr_delta_pp`, `wavg_position_90d/last30`, `pos_delta_last_vs_mid`, 4 momentum/ratio terms, `active_gsc_days_90d`, `active_click_days_90d`, `content_age_days`, explicit missingness flags `has_word_count`/`has_keyword_data`, `word_count_filled`, `log_search_volume`, `competition_filled`, `cpc_filled`) plus one-hot `content_type`, `main_intent`, and `competition_level`.

## 5. Evaluation

- **Splits:** `GroupKFold(5)` by `client_hash_id` on `2026-05-01`, random `StratifiedKFold(5)` boundary check, walk-forward (`2026-04-01 -> 2026-05-01`), and once-only sealed June (`2026-06-01`).
- **Results summary:**
  - *Boundary experiment:* Random row split inflates Random Forest `P@50` from `0.608` to `0.992` via client memorization.
  - *GroupKFold-5 (`2026-05-01`, base `0.428`):* `RandomForest P@50 = 0.608 ± 0.084` (`AUC 0.598`), `LogisticRegression P@50 = 0.616 ± 0.054` (`AUC 0.615`), `HistGB P@50 = 0.548 ± 0.036` (`AUC 0.623`), `audited_rule P@50 = 0.580 ± 0.246` (`AUC 0.576`).
  - *Walk-forward (`Apr -> May`, base `0.428`):* `RandomForest P@50 = 0.600` (`AUC 0.639`) vs `LogisticRegression P@50 = 0.500` (`AUC 0.556`).
  - *Sealed June (`2026-06-01`, `17,051` rows, `28` clients, base `0.668`):* `RandomForest P@50 = 0.920` (`P@20 = 0.900`, `AUC 0.547`), `HistGB P@50 = 0.820` (`AUC 0.574`), `LogisticRegression P@50 = 0.620`, `audited_rule P@50 = 0.500` (`AUC 0.498`).
- **Error analysis:** Top-decile FPs (`n=593`, median MoM momentum `1.50`) are durable multi-month risers; bottom-30% FNs (`n=1,154`, median MoM momentum `0.988`) are flat-history pages that dropped without prior volatility or newly active pages whose launch traffic faded.

## 6. Interpretation

- Top permutation drivers (Fold 0 ROC AUC drop): `ctr_delta_pp` (`0.033`), `imp_momentum_last_vs_mid` (`0.025`), `active_click_days_90d` (`0.017`), `click_momentum_last_vs_first` (`0.013`), `click_momentum_last_vs_mid` (`0.010`), `word_count_filled` (`0.009`), and `content_age_days` (`0.008`).
- **Surprises & negative results:**
  1. Steep recent dips (`<0.6x` MoM) declined *below* base rate in May (`39.4%` vs `42.8%`), reversing intuition.
  2. `thin_visible_page` (`word_count < 2000`) declined *less* (`28.0–29.5%`) than `2000–3500` word pages (`44.7%`).
  3. June's `+23.95pp` base-rate shift reversed short-term momentum behavior, proving why post-label drift alarms and recalibration are essential.

## 7. Recommendation

- Route the ranked queue using **`Model = order, Rule = reason`**:
  1. `review_before_revert` (`1,916` pages, `70.9%` observed decline rate): prioritize spike-reversion checks.
  2. `investigate_quiet_risk` (`426` pages, `50.5%` observed decline rate): manual review for subtle CTR/position erosion.
  3. `refresh_and_review_ctr` (`4,850` pages, `38.9%`): inspect title/snippet fit.
  4. `verify_tracking_before_edit` (`1,313` pages, `40.1%`): verify `10x+` spikes before changing copy.
  5. `monitor_only` (`4,227` pages, `34.6%`): protect ramping (`<=30d`) and steady rising (`1.2–1.8x`) pages from unnecessary edits.
- **Limits:** Decision-support only; no auto-edits; requires a controlled pilot to estimate causal recovery.

## 8. Reproducibility

```bash
git clone https://github.com/karthikeyan15-bit/flyrank-ml-internship
cd flyrank-ml-internship
pip install -r requirements.txt
# Provide HF_TOKEN for FlyRank/internship-warehouse, then run:
python work/scripts/01_explore_and_audit.py
python work/scripts/02_baseline_and_models.py
python work/scripts/03_sealed_june_eval.py
# Or execute notebooks in card order: w01 -> w07 -> capstone.ipynb (seed=42)
```

All metric receipts (`work/outputs/*.json`), figures (`work/figures/*.svg`), and executed notebooks (`work/notebooks/*.ipynb`) are committed.

## 9. Acknowledgments & data credit

Built on the **FlyRank ML Internship dataset** — [https://flyrank.ai](https://flyrank.ai/).
