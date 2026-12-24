from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work" / "outputs"
FIG_SRC = ROOT / "work" / "figures"
DOCS = ROOT / "docs"
FIG_DST = DOCS / "figures"


def main() -> None:
    dev = json.loads((OUT / "w05_dev_modeling.json").read_text())
    sealed = json.loads((OUT / "capstone_sealed_receipt.json").read_text())
    leak = json.loads((OUT / "w03_leakage_audit.json").read_text())
    pb = json.loads((OUT / "w07_playbook_receipt.json").read_text())

    FIG_DST.mkdir(parents=True, exist_ok=True)
    for svg in FIG_SRC.glob("*.svg"):
        shutil.copy2(svg, FIG_DST / svg.name)

    gkf_map = {r["method"]: r for r in dev["group_kfold_summary"]}
    rf_g = gkf_map["random_forest"]
    lr_g = gkf_map["logistic_regression"]
    hgb_g = gkf_map["hist_gradient_boosting"]
    dt_g = gkf_map["decision_tree"]
    rule_g = gkf_map["audited_rule"]
    naive_g = gkf_map["naive_dip_watchlist"]

    s_m = sealed["methods"]
    s_stats = sealed["sealed_stats"]
    wf = dev["walk_forward"]
    bnd = dev["boundary_experiment"]
    act_map = {r["playbook_action"]: r for r in pb["action_counts"]}

    repo_url = "https://github.com/karthikeyan15-bit/flyrank-ml-internship"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which Pages Should You Review First? An Early-Warning Queue for Organic Click Decline</title>
<link rel="icon" href="data:,">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Source+Serif+4:ital,wght@0,400;0,600;0,700;1,400&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: #fdfdfb;
    --ink: #161a22;
    --muted: #4b5563;
    --accent: #0f766e;
    --accent-soft: #f0fdfa;
    --navy: #0d2a5e;
    --border: #e5e7eb;
    --warn-bg: #fef3c7;
    --warn-border: #d97706;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: #f3f4f6; color: var(--ink); font-family: Inter, system-ui, sans-serif; line-height: 1.65; }}
  a {{ color: var(--navy); }}
  .topbar {{
    position: sticky; top: 0; z-index: 40;
    background: #0f172a; color: #f1f5f9;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    padding: 10px 24px; display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center;
  }}
  .topbar .brand {{ font: 700 13px 'Space Mono', monospace; color: #5eead4; letter-spacing: 0.06em; }}
  .topbar nav {{ display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 13px; margin-left: auto; }}
  .topbar nav a {{ color: #cbd5e1; text-decoration: none; }}
  .topbar nav a:hover {{ color: #5eead4; }}
  .paper {{
    max-width: 900px; margin: 28px auto 48px; background: var(--bg);
    border: 1px solid var(--border); border-radius: 12px;
    padding: 44px 52px 56px; box-shadow: 0 8px 30px rgba(15,23,42,0.06);
  }}
  .kicker {{ font: 700 12px Inter, sans-serif; letter-spacing: 0.12em; text-transform: uppercase; color: var(--accent); margin: 0 0 10px; }}
  h1 {{ font: 700 clamp(24px, 3.6vw, 34px)/1.2 'Source Serif 4', Georgia, serif; margin: 0 0 12px; color: #0f172a; }}
  .meta {{
    display: flex; flex-wrap: wrap; gap: 8px 20px; font-size: 13.5px; color: var(--muted);
    padding: 10px 0 16px; border-bottom: 2px solid #161a22; margin-bottom: 24px;
  }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin: 20px 0 26px; }}
  .kpi {{ background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }}
  .kpi .val {{ font: 800 28px/1.15 Inter, sans-serif; color: var(--navy); margin: 4px 0; }}
  .kpi .sub {{ font-size: 12.5px; color: var(--muted); }}
  .abstract {{
    background: var(--accent-soft); border-left: 4px solid var(--accent);
    border-radius: 0 10px 10px 0; padding: 18px 22px; margin: 18px 0 28px;
  }}
  .abstract h2 {{ margin: 0 0 8px; font: 700 15px Inter, sans-serif; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent); }}
  .abstract p {{ margin: 0; font-family: 'Source Serif 4', Georgia, serif; font-size: 16.5px; line-height: 1.6; }}
  h2 {{ font: 700 21px/1.3 'Source Serif 4', Georgia, serif; color: var(--navy); margin: 34px 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font: 700 16px/1.35 Inter, sans-serif; color: #1e293b; margin: 20px 0 8px; }}
  p {{ margin: 0 0 12px; }}
  ul, ol {{ margin: 0 0 14px; padding-left: 24px; }}
  li {{ margin-bottom: 6px; }}
  code {{ font: 13.5px 'Space Mono', ui-monospace, monospace; background: #eef1f6; padding: 1px 5px; border-radius: 4px; }}
  pre {{ font: 13px/1.55 'Space Mono', ui-monospace, monospace; background: #0f172a; color: #e2e8f0; padding: 14px 18px; border-radius: 8px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; margin: 14px 0 20px; background: #fff; }}
  th {{ border-top: 2px solid #161a22; border-bottom: 1px solid #161a22; text-align: left; padding: 8px 10px; font-weight: 700; background: #f8fafc; }}
  td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; vertical-align: top; }}
  tr.hl td {{ background: #ecfdf5; font-weight: 600; }}
  figure {{ margin: 18px 0 24px; padding: 14px; border: 1px solid var(--border); border-radius: 10px; background: #fff; }}
  figure img {{ width: 100%; height: auto; display: block; }}
  figcaption {{ font-size: 13.5px; color: var(--muted); margin-top: 10px; line-height: 1.5; }}
  .callout {{ background: var(--warn-bg); border-left: 4px solid var(--warn-border); border-radius: 0 8px 8px 0; padding: 13px 18px; font-size: 14.5px; margin: 16px 0; }}
  .action-card {{ border: 1px solid var(--border); border-left: 4px solid var(--accent); border-radius: 0 10px 10px 0; padding: 14px 18px; margin-bottom: 12px; background: #fff; }}
  .ack {{ margin-top: 32px; padding-top: 16px; border-top: 2px solid #161a22; font-size: 14.5px; }}
  @media (max-width: 720px) {{
    .paper {{ margin: 0; border-radius: 0; padding: 24px 18px 40px; }}
    .topbar {{ position: static; padding: 10px 14px; }}
    table {{ display: block; overflow-x: auto; }}
  }}
</style>
</head>
<body>
<header class="topbar">
  <span class="brand">FLYRANK ML CAPSTONE · RESEARCH PAPER</span>
  <nav aria-label="Sections">
    <a href="#abstract">Abstract</a>
    <a href="#intro">Problem</a>
    <a href="#data">Data</a>
    <a href="#method">Methodology</a>
    <a href="#results">Results</a>
    <a href="#limits">Limitations</a>
    <a href="#recommendations">Recommendations</a>
    <a href="#repro">Reproducibility</a>
  </nav>
</header>

<main class="paper">
  <p class="kicker">Applied Search Intelligence · Refresh / Content Opportunity Scoring</p>
  <h1>Which Pages Should You Review First? Client-Grouped and Sealed-Month Evaluation of a Decision-Support Queue for Organic Click Decline</h1>
  <div class="meta">
    <span><strong>Author:</strong> Karthikeyan (<code>karthikeyan15-bit</code>)</span>
    <span><strong>Dataset:</strong> <code>FlyRank/internship-warehouse</code> (<code>v20260703</code>)</span>
    <span><strong>Validation:</strong> <code>GroupKFold(5)</code> + Walk-Forward + Sealed June 2026</span>
    <span><strong>Repo:</strong> <a href="{repo_url}">GitHub Repository</a></span>
  </div>

  <div class="kpi-row">
    <div class="kpi">
      <div class="label">Client-Grouped P@50</div>
      <div class="val">{rf_g['p_at_50_mean']:.3f} <span style="font-size:15px;font-weight:600;color:#4b5563">± {rf_g['p_at_50_sd']:.3f}</span></div>
      <div class="sub">Random Forest vs {rule_g['p_at_50_mean']:.3f} ± {rule_g['p_at_50_sd']:.3f} rule (base {dev['dev_base_rate']:.3f})</div>
    </div>
    <div class="kpi">
      <div class="label">Sealed June P@50</div>
      <div class="val">{s_m['random_forest']['p_at_50']:.3f}</div>
      <div class="sub">Frozen RF vs {s_m['audited_rule']['p_at_50']:.3f} rule (June base {s_stats['base_rate']:.3f})</div>
    </div>
    <div class="kpi">
      <div class="label">Boundary Leakage Check</div>
      <div class="val">{bnd['random_forest']['random_row_p50_mean']:.3f} → {bnd['random_forest']['client_grouped_p50_mean']:.3f}</div>
      <div class="sub">Random row split vs unseen-client GroupKFold-5</div>
    </div>
    <div class="kpi">
      <div class="label">Walk-Forward AUC</div>
      <div class="val">{wf['random_forest']['roc_auc']:.3f}</div>
      <div class="sub">Apr → May generalization (P@50 = {wf['random_forest']['p_at_50']:.3f})</div>
    </div>
  </div>

  <section id="abstract" class="abstract">
    <h2>Abstract</h2>
    <p>How should a central content team order a fixed fifty-page monthly review queue to surface search-visible pages at risk of near-term organic click decline? Using the pseudonymized FlyRank warehouse release (<code>v20260703</code>, 78.8M daily fact rows spanning Jan 2025–Jun 2026), we constructed strictly pre-decision 90-day feature frames for established pages ({dev['dev_rows']:,} development pages across {dev['dev_clients']} clients at <code>2026-05-01</code>; {s_stats['final_rows']:,} sealed pages across {s_stats['final_clients']} clients at <code>2026-06-01</code>) predicting observed next-30-day click drops (&lt;0.80× prior 30d clicks). Under five client-grouped folds (<code>GroupKFold-5</code>), a 35-feature Random Forest ranker reached {rf_g['p_at_50_mean']:.3f} ± {rf_g['p_at_50_sd']:.3f} <code>Precision@50</code> (base rate {dev['dev_base_rate']:.3f}), outperforming a naive "already dipping" watchlist ({naive_g['p_at_50_mean']:.3f}, ROC AUC {naive_g['roc_auc_mean']:.3f}) and reducing cross-client fold variance nearly 3× relative to an audited heuristic rule ({rule_g['p_at_50_mean']:.3f} ± {rule_g['p_at_50_sd']:.3f}). Evaluated once blind on sealed June 2026 (base rate {s_stats['base_rate']:.3f}, +{sealed['base_rate_shift_may_to_june']:.4f} regime shift), the frozen Random Forest achieved {s_m['random_forest']['p_at_50']:.3f} <code>Precision@50</code> while the frozen rule fell to {s_m['audited_rule']['p_at_50']:.3f}, and both our pre-release PSI check (<code>{sealed['psi_may_to_june']['ctr_delta_pp']:.3f}</code>) and post-label outcome drift alarm tripped for recalibration review. The output provides a decision-support review queue (<code>Model = order, Rule = reason</code>) with explicit <code>monitor_only</code> guardrails for human editors, without claiming causal refresh impact.</p>
  </section>

  <section id="intro">
    <h2>1. Introduction &amp; Problem Statement</h2>
    <p>Search-visible content quietly decays over time, yet editorial bandwidth is tightly constrained. Across thousands of active pages, a central content team can realistically inspect only a small monthly head of the queue—modeled here as a fixed <strong>K = 50 review budget</strong>. The practical decision is therefore an <em>ordering</em> decision: of all established pages, which 50 warrant human inspection first?</p>
    <p>Two common failure modes make intuition unreliable here. First, sorting by "pages already dipping" fails when short-term drops mean-revert: in our development frame, already-dipping pages declined <em>below</em> the portfolio base rate. Second, hand-tuned threshold rules tie high-scoring items into coarse buckets, causing single large clients to dominate the top 50 and producing unstable performance across sites. Wrong calls carry real cost: false positives waste editor hours or risk disrupting climbing pages, while false negatives allow proven traffic assets to erode unchecked.</p>
  </section>

  <section id="data">
    <h2>2. Data</h2>
    <p>All experiments run on the gated, pseudonymized <code>FlyRank/internship-warehouse</code> release (build <code>v20260703</code>; <code>dim_clients</code>: 104 clients; <code>dim_content</code>: 519,606 items; <code>fact_content_daily_performance</code>: 78,835,655 daily rows from <code>2025-01-27</code> to <code>2026-06-30</code>). Using DuckDB over monthly partitions (<code>2026-01</code> through <code>2026-06</code>), we construct three strictly aligned monthly decision snapshots where 90-day pre-decision windows precede 30-day future outcome windows:</p>
    <table>
      <thead><tr><th>Frame Role</th><th>Decision Date</th><th>Pre-Decision Feature Window (90d)</th><th>Future Outcome Window (30d)</th><th>Pages</th><th>Clients</th><th>Decline Base Rate</th></tr></thead>
      <tbody>
        <tr><td>Walk-forward train</td><td><code>2026-04-01</code></td><td><code>2026-01-01 .. 2026-03-31</code></td><td><code>2026-04-01 .. 2026-04-30</code></td><td>{wf['train_rows']:,}</td><td>17</td><td>0.5071</td></tr>
        <tr><td>Development (<code>GroupKFold-5</code>)</td><td><code>2026-05-01</code></td><td><code>2026-01-31 .. 2026-04-30</code></td><td><code>2026-05-01 .. 2026-05-30</code></td><td>{dev['dev_rows']:,}</td><td>{dev['dev_clients']}</td><td>{dev['dev_base_rate']:.4f}</td></tr>
        <tr class="hl"><td>Sealed holdout (once-only)</td><td><code>2026-06-01</code></td><td><code>2026-03-03 .. 2026-05-31</code></td><td><code>2026-06-01 .. 2026-06-30</code></td><td>{s_stats['final_rows']:,}</td><td>{s_stats['final_clients']}</td><td>{s_stats['base_rate']:.4f}</td></tr>
      </tbody>
    </table>
    <h3>Public-Safe Hygiene &amp; Exclusions</h3>
    <ul>
      <li><strong>Three-valued availability flags:</strong> Daily fact rows contain <code>TRUE</code>, <code>FALSE</code>, and <code>NULL</code> flags (e.g., 5.44M <code>NULL</code> GA4 rows in <code>2026-01</code>). We filter strictly with <code>has_gsc_access IS TRUE</code> and <code>gsc_data_available IS TRUE</code>, and require <code>gsc_data_start &lt;= decision_date - 90d</code> to eliminate unbalanced-panel start artifacts.</li>
      <li><strong>Volume &amp; publication floors:</strong> Pages must be published, not deleted, created prior to <code>decision_date</code>, and have <code>impressions_90d &gt;= 1,000</code> and <code>clicks_last30 &gt;= 10</code> so a 20% relative drop is not single-click noise.</li>
      <li><strong>Excluded fields:</strong> All pseudonymous hashes (<code>client_hash_id</code>, <code>content_hash_id</code>, <code>keyword_hash_id</code>, <code>url_hash_id</code>) are strictly grouping/joining keys; <code>last_optimized_date</code> and <code>optimization_eligible_date</code> (prior product decisions), <code>provider_used</code>/<code>model_used</code>, sparse GA4 engagement columns (&lt;2% daily coverage), and <code>fact_content_query_90d</code> (fixed <code>2026-04-02..2026-06-30</code> window overlaps May/June outcomes) are excluded.</li>
    </ul>
  </section>

  <section id="method">
    <h2>3. Methodology</h2>
    <p><strong>Target definition:</strong> <code>label_declined = (clicks_next_30d &lt; 0.80 * clicks_last30)</code>, measured exclusively in the 30 days following <code>decision_date</code>. Equal 30-day sub-windows (<code>first30</code>, <code>mid30</code>, <code>last30</code>, <code>next30</code>) avoid calendar-length distortion between 30-day and 31-day months.</p>
    <p><strong>Features (35 total):</strong> 24 strictly pre-decision numeric signals—log impressions/clicks (90d and last 30d), 90d/30d CTRs and CTR change (<code>ctr_delta_pp</code>), impression-weighted position (<code>gsc_sum_position / gsc_impressions</code>) and position drift, 4 click/impression momentum ratios, active GSC/click days, content age, explicit missingness flags (<code>has_word_count</code>, <code>has_keyword_data</code>), word count, and keyword context—plus one-hot encoded <code>content_type</code>, <code>main_intent</code>, and <code>competition_level</code>.</p>
    <p><strong>Signal audit &amp; frozen baselines:</strong> Before fitting any model, our Week-4 audit surfaced two reversals of common SEO intuition: (i) pages already dipping <code>0.6–0.8×</code> MoM declined at <code>37.1%</code> (below the <code>42.8%</code> base rate), whereas <code>2×+</code> spiking pages declined at <code>58.9%</code>; (ii) shorter pages (<code>word_count &lt; 2,000</code>) declined at <code>28.0–29.5%</code> vs <code>44.7%</code> for <code>2,000–3,500</code> words. We therefore froze two transparent comparators: an <code>audited_rule</code> scoring spike reversion + maturity + low CTR with a <code>-2</code> ramping-page guard, and the naive <code>naive_dip_watchlist</code> anti-baseline.</p>
    <p><strong>Validation &amp; leakage controls:</strong> (1) <code>GroupKFold(5)</code> by <code>client_hash_id</code> (zero client overlap across folds); (2) a boundary experiment comparing random row splits vs client-grouped splits; (3) walk-forward training (<code>2026-04-01</code> → <code>2026-05-01</code>); (4) an automated leakage-injection attack (clean <code>GroupKFold-5</code> ROC AUC <code>{leak['clean_gkf5_roc_auc_mean']:.4f}</code> vs <code>{leak['leaky_gkf5_roc_auc_mean']:.4f}</code> when future clicks are injected); and (5) one-time sealed June evaluation after freezing all modeling choices.</p>
  </section>

  <section id="results">
    <h2>4. Results</h2>
    <h3>4.1 Main Client-Grouped Comparison (Development Frame, <code>2026-05-01</code>)</h3>
    <table>
      <thead><tr><th>Method</th><th>P@10</th><th>P@20</th><th>P@50 (Mean ± SD)</th><th>P@100</th><th>ROC AUC</th><th>Avg Prec</th></tr></thead>
      <tbody>
        <tr><td>Naive "Already Dipping" Rule</td><td>{naive_g['p_at_10_mean']:.3f}</td><td>{naive_g['p_at_20_mean']:.3f}</td><td>{naive_g['p_at_50_mean']:.3f} ± {naive_g['p_at_50_sd']:.3f}</td><td>{naive_g['p_at_100_mean']:.3f}</td><td>{naive_g['roc_auc_mean']:.3f}</td><td>{naive_g['average_precision_mean']:.3f}</td></tr>
        <tr><td>Audited Rule Baseline</td><td>{rule_g['p_at_10_mean']:.3f}</td><td>{rule_g['p_at_20_mean']:.3f}</td><td>{rule_g['p_at_50_mean']:.3f} ± {rule_g['p_at_50_sd']:.3f}</td><td>{rule_g['p_at_100_mean']:.3f}</td><td>{rule_g['roc_auc_mean']:.3f}</td><td>{rule_g['average_precision_mean']:.3f}</td></tr>
        <tr><td>Decision Tree (depth=4)</td><td>{dt_g['p_at_10_mean']:.3f}</td><td>{dt_g['p_at_20_mean']:.3f}</td><td>{dt_g['p_at_50_mean']:.3f} ± {dt_g['p_at_50_sd']:.3f}</td><td>{dt_g['p_at_100_mean']:.3f}</td><td>{dt_g['roc_auc_mean']:.3f}</td><td>{dt_g['average_precision_mean']:.3f}</td></tr>
        <tr><td>Logistic Regression</td><td>{lr_g['p_at_10_mean']:.3f}</td><td>{lr_g['p_at_20_mean']:.3f}</td><td>{lr_g['p_at_50_mean']:.3f} ± {lr_g['p_at_50_sd']:.3f}</td><td>{lr_g['p_at_100_mean']:.3f}</td><td>{lr_g['roc_auc_mean']:.3f}</td><td>{lr_g['average_precision_mean']:.3f}</td></tr>
        <tr><td>HistGradientBoosting</td><td>{hgb_g['p_at_10_mean']:.3f}</td><td>{hgb_g['p_at_20_mean']:.3f}</td><td>{hgb_g['p_at_50_mean']:.3f} ± {hgb_g['p_at_50_sd']:.3f}</td><td>{hgb_g['p_at_100_mean']:.3f}</td><td>{hgb_g['roc_auc_mean']:.3f}</td><td>{hgb_g['average_precision_mean']:.3f}</td></tr>
        <tr class="hl"><td>Random Forest (Proposed)</td><td>{rf_g['p_at_10_mean']:.3f}</td><td>{rf_g['p_at_20_mean']:.3f}</td><td>{rf_g['p_at_50_mean']:.3f} ± {rf_g['p_at_50_sd']:.3f}</td><td>{rf_g['p_at_100_mean']:.3f}</td><td>{rf_g['roc_auc_mean']:.3f}</td><td>{rf_g['average_precision_mean']:.3f}</td></tr>
      </tbody>
    </table>
    <p>Across five unseen-client folds (base rate <code>{dev['dev_base_rate']:.3f}</code>), Random Forest cuts cross-client <code>Precision@50</code> SD nearly 3× vs. the audited rule (<code>0.084</code> vs <code>0.246</code>, where rule folds swing from <code>0.42</code> to <code>1.00</code>), while on walk-forward (<code>2026-04-01</code> → <code>2026-05-01</code>) Random Forest leads learned models at <code>P@50 = {wf['random_forest']['p_at_50']:.3f}</code> and <code>ROC AUC = {wf['random_forest']['roc_auc']:.3f}</code> (vs Logistic Regression <code>P@50 = {wf['logistic_regression']['p_at_50']:.3f}</code>, <code>AUC = {wf['logistic_regression']['roc_auc']:.3f}</code>).</p>

    <figure>
      <img src="figures/precision_at_k.svg" alt="Precision at K curves across five client-grouped folds">
      <figcaption><strong>Takeaway:</strong> Across unseen clients, Random Forest and Logistic Regression remain consistently above both the <code>0.428</code> base rate and the naive dipping watchlist throughout the <code>K = 10..200</code> review range, whereas the naive rule tracks near or below baseline.</figcaption>
    </figure>

    <h3>4.2 Evaluation Boundary &amp; Signal Drivers</h3>
    <figure>
      <img src="figures/boundary_comparison.svg" alt="Random row split vs client GroupKFold-5 Precision at 50">
      <figcaption><strong>Takeaway:</strong> Splitting rows randomly inflates Random Forest <code>Precision@50</code> from <code>{bnd['random_forest']['client_grouped_p50_mean']:.3f}</code> to <code>{bnd['random_forest']['random_row_p50_mean']:.3f}</code> via client memorization—confirming why client grouping is mandatory.</figcaption>
    </figure>

    <figure>
      <img src="figures/feature_importance.svg" alt="Top 10 permutation feature importances on held-out Fold 0">
      <figcaption><strong>Takeaway:</strong> Held-out ranking relies primarily on CTR shift (<code>ctr_delta_pp</code>), impression/click momentum, and active click-day coverage rather than raw keyword metadata.</figcaption>
    </figure>

    <h3>4.3 Sealed June 2026 Evaluation (Evaluated Once, Blind)</h3>
    <table>
      <thead><tr><th>Method (Trained on May Dev Frame)</th><th>Sealed P@20</th><th>Sealed P@50</th><th>Sealed P@100</th><th>ROC AUC</th><th>Avg Prec</th></tr></thead>
      <tbody>
        <tr><td>Audited Rule Baseline (frozen)</td><td>{s_m['audited_rule']['p_at_20']:.3f}</td><td>{s_m['audited_rule']['p_at_50']:.3f}</td><td>{s_m['audited_rule']['p_at_100']:.3f}</td><td>{s_m['audited_rule']['roc_auc']:.4f}</td><td>{s_m['audited_rule']['average_precision']:.4f}</td></tr>
        <tr><td>Naive Dip Watchlist</td><td>{s_m['naive_dip_watchlist']['p_at_20']:.3f}</td><td>{s_m['naive_dip_watchlist']['p_at_50']:.3f}</td><td>{s_m['naive_dip_watchlist']['p_at_100']:.3f}</td><td>{s_m['naive_dip_watchlist']['roc_auc']:.4f}</td><td>{s_m['naive_dip_watchlist']['average_precision']:.4f}</td></tr>
        <tr><td>Logistic Regression</td><td>{s_m['logistic_regression']['p_at_20']:.3f}</td><td>{s_m['logistic_regression']['p_at_50']:.3f}</td><td>{s_m['logistic_regression']['p_at_100']:.3f}</td><td>{s_m['logistic_regression']['roc_auc']:.4f}</td><td>{s_m['logistic_regression']['average_precision']:.4f}</td></tr>
        <tr><td>HistGradientBoosting</td><td>{s_m['hist_gradient_boosting']['p_at_20']:.3f}</td><td>{s_m['hist_gradient_boosting']['p_at_50']:.3f}</td><td>{s_m['hist_gradient_boosting']['p_at_100']:.3f}</td><td>{s_m['hist_gradient_boosting']['roc_auc']:.4f}</td><td>{s_m['hist_gradient_boosting']['average_precision']:.4f}</td></tr>
        <tr class="hl"><td>Random Forest (Proposed)</td><td>{s_m['random_forest']['p_at_20']:.3f}</td><td>{s_m['random_forest']['p_at_50']:.3f}</td><td>{s_m['random_forest']['p_at_100']:.3f}</td><td>{s_m['random_forest']['roc_auc']:.4f}</td><td>{s_m['random_forest']['average_precision']:.4f}</td></tr>
      </tbody>
    </table>
    <figure>
      <img src="figures/sealed_june.svg" alt="Sealed June 2026 Precision at 50 comparison">
      <figcaption><strong>Takeaway:</strong> In sealed June 2026 ({s_stats['final_rows']:,} pages, {s_stats['final_clients']} clients), the portfolio decline rate jumped +{sealed['base_rate_shift_may_to_june']:.4f} (from {dev['dev_base_rate']:.3f} to {s_stats['base_rate']:.3f}); the frozen rule fell below base rate to {s_m['audited_rule']['p_at_50']:.3f} while Random Forest held {s_m['random_forest']['p_at_50']:.3f} <code>Precision@50</code>.</figcaption>
    </figure>
    <div class="callout">
      <strong>Monitoring trigger fired:</strong> Before June labels arrived, <code>ctr_delta_pp</code> PSI reached <code>{sealed['psi_may_to_june']['ctr_delta_pp']:.3f}</code> (above our <code>0.20</code> covariate shift threshold). After labels arrived, the <code>+{sealed['base_rate_shift_may_to_june']:.4f}</code> base-rate jump tripped our <code>|shift| &gt; 0.10</code> outcome-drift alarm, flagging the next cycle for recalibration.
    </div>
  </section>

  <section id="limits">
    <h2>5. Limitations &amp; Honest Framing</h2>
    <ul>
      <li><strong>Observed &amp; decision-support only (non-causal):</strong> All results are observational associations and out-of-sample ranking measurements. Nothing here proves that refreshing a flagged page causes click recovery, nor does it model Google's ranking algorithm.</li>
      <li><strong>Short temporal horizon &amp; regime shifts:</strong> Only one walk-forward step and one sealed month were evaluated; June's <code>+23.95pp</code> base-rate jump reversed short-term momentum behavior, underscoring the need for multi-quarter backtesting.</li>
      <li><strong>Client heterogeneity &amp; survivorship:</strong> Held-out client <code>P@50</code> varies across folds (<code>0.50–0.70</code> for Random Forest), and requiring active outcome-window GSC days censors churned sites.</li>
      <li><strong>Scope floors:</strong> Results apply only to established pages with <code>&gt;=1,000</code> 90d impressions and <code>&gt;=10</code> recent clicks; GA4 engagement signals were excluded due to sparsity.</li>
    </ul>
  </section>

  <section id="recommendations">
    <h2>6. Ranked Recommendations (Action Playbook)</h2>
    <p>In production, we separate ordering from explanation (<strong><code>Model = order, Rule = reason</code></strong>) and enforce strict no-automation gates based on our Week-5 error analysis:</p>
    <div class="action-card">
      <strong>1. <code>review_before_revert</code> ({act_map['review_before_revert']['pages']:,} dev pages · {act_map['review_before_revert']['observed_decline_rate']:.1%} observed decline rate):</strong> Pages with <code>2×+</code> MoM or <code>5×+</code> 90d surges. Inspect SERP intent alignment and seasonality before altering copy.
    </div>
    <div class="action-card">
      <strong>2. <code>investigate_quiet_risk</code> ({act_map['investigate_quiet_risk']['pages']:,} dev pages · {act_map['investigate_quiet_risk']['observed_decline_rate']:.1%} observed decline rate):</strong> Top-quintile model score with no rule flag. Route to manual review for subtle CTR/position erosion.
    </div>
    <div class="action-card">
      <strong>3. <code>refresh_and_review_ctr</code> ({act_map['refresh_and_review_ctr']['pages']:,} dev pages · {act_map['refresh_and_review_ctr']['observed_decline_rate']:.1%} observed decline rate):</strong> Visible pages below <code>0.5%</code> CTR. Audit title/meta relevance and SERP feature competition.
    </div>
    <div class="action-card">
      <strong>4. <code>verify_tracking_before_edit</code> ({act_map['verify_tracking_before_edit']['pages']:,} dev pages · {act_map['verify_tracking_before_edit']['observed_decline_rate']:.1%} observed decline rate):</strong> Extreme <code>10×+</code> spikes. Verify tracking/campaign anomalies before editing content.
    </div>
    <div class="action-card">
      <strong>5. <code>monitor_only</code> ({act_map['monitor_only']['pages']:,} dev pages · {act_map['monitor_only']['observed_decline_rate']:.1%} observed decline rate):</strong> Protects ramping new pages (<code>&lt;=30d</code>) and steady durable risers (<code>1.2–1.8×</code> multi-month climb) from disruptive edits.
    </div>
  </section>

  <section id="repro">
    <h2>7. Reproducibility</h2>
    <p>All executed notebooks, scripts, random seeds (<code>42</code>), and committed JSON receipts live in the public repository:</p>
    <ul>
      <li><strong>Repository:</strong> <a href="{repo_url}">{repo_url}</a></li>
      <li><strong>Notebooks:</strong> <a href="{repo_url}/tree/main/work/notebooks"><code>work/notebooks/</code></a> (<code>w01_research_question</code> through <code>w07_action_playbook</code> + <code>capstone.ipynb</code>)</li>
      <li><strong>Capstone Report:</strong> <a href="{repo_url}/blob/main/work/capstone_report.md"><code>work/capstone_report.md</code></a></li>
      <li><strong>Receipts:</strong> <a href="{repo_url}/tree/main/work/outputs"><code>work/outputs/</code></a> (<code>w03_leakage_audit.json</code>, <code>w04_signal_audit.json</code>, <code>w05_dev_modeling.json</code>, <code>w07_playbook_receipt.json</code>, <code>capstone_sealed_receipt.json</code>)</li>
    </ul>
<pre>git clone {repo_url}.git
cd flyrank-ml-internship
pip install -r requirements.txt
# Provide HF_TOKEN with access to FlyRank/internship-warehouse
python work/scripts/01_explore_and_audit.py
python work/scripts/02_baseline_and_models.py
python work/scripts/03_sealed_june_eval.py</pre>
  </section>

  <section class="ack" id="acknowledgments">
    <h2>8. Acknowledgments &amp; Data Credit</h2>
    <p><strong>Built on the FlyRank ML Internship dataset</strong> — <a href="https://flyrank.ai/">https://flyrank.ai</a>. Data credit is standard research practice and acknowledges the source of the pseudonymized search performance warehouse.</p>
  </section>
</main>
</body>
</html>
"""
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote {DOCS / 'index.html'} and copied {len(list(FIG_DST.glob('*.svg')))} SVG figures.")


if __name__ == "__main__":
    main()
