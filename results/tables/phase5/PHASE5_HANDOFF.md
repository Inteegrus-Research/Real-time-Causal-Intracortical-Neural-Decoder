# Phase 5 research experiment handoff

Protocol: `phase5_tcn_ablation_v1_context_channel_subject_session_holdout`

- Sessions audited: 13 / expected 13
- Context variants completed: 39 / 39
- Channel subset variants completed: 78 / 78
- Total completed: 117 / 117
- Existing Phase-3/4 audit: PASS_CSV_STRUCTURE_METRICS

## Primary tables

- `tables/ablation_metrics.csv`: one row per trained ablation and session/subset seed; physical-unit predictive and temporal metrics, best epoch, training wall time, parameter count.
- `tables/ablation_condition_summary.csv`: across-run summary (use session-level inference below rather than treating subset draws as independent sessions).
- `tables/temporal_context_statistics.csv`: session-level bootstrap CIs and paired tests comparing shorter context with 64 bins.
- `tables/channel_reduction_statistics.csv`: session-level CIs and paired tests versus all-channel 64-bin TCN.
- `tables/channel_subset_seed_variability.csv`: variability across the three random channel subsets.
- `tables/accuracy_latency_parameter_tradeoff.csv`: parameter count and same-Kaggle-device P50/P95/P99 latency by condition (not deployment evidence).
- `tables/session_condition_metrics.csv` and `tables/matrix_*.csv`: per-session values and pivots.
- `tables/baseline_diagnostics.csv`: train-mean baseline and oracle lag-1 diagnostic. The oracle lag-1 metric uses true prior test labels and is explicitly NOT deployable.
- `tables/phase2_artifact_audit.csv`: shape, finite-value, metadata alignment, and trial leakage checks.
- `tables/existing_benchmark_audit.json`: structural audit of prior `all_experiments.csv` if mounted.
- `figures/*.png`: figures for paper analysis.
- `predictions/*.npz`: physical and normalized test targets/predictions per ablation, if enabled.

## Interpretation safeguards

1. The context ablation retrains the TCN separately for each context length; it does not crop inputs from a 64-bin-trained model.
2. Test metrics are computed only after best epoch selection on validation data. No test-set tuning is performed.
3. Confidence intervals and paired tests operate at the session level; overlapping windows are not treated as independent samples.
4. Channel-subset seeds quantify selection sensitivity; subsets are sampled within each session because channel identities/counts differ. This is not cross-session transfer validation.
5. The target persistence diagnostic is an autocorrelation ceiling-style diagnostic, not a deployable decoder.
6. Do not report Kaggle GPU training/inference times as local C++/ONNX deployment latency. Complete the controlled local runtime/stream benchmark separately.
7. DANDI 000070 and additional dataset validation are out of scope here and should be described as future work.

Acceptance: `True`
