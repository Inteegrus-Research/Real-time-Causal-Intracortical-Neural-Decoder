# Limitations

This file summarizes the verified limits of the project. See
`audit/KNOWN_LIMITATIONS.md` for the full Stage-1 list.

## 1. Mixed target units

- Raw NWB cursor unit is `cm` for all 9 `monk_g` sessions and `m` for all 4
  `monk_j` sessions.
- The historical Phase-2 pipeline hard-codes `cm/s` and performs no conversion.
- Derived velocity is therefore `cm/s` for `monk_g` and `m/s` for `monk_j`.
- Pooled physical RMSE and MAE are not comparable across subjects.
- Pearson r, R², and normalized metrics are scale-invariant and remain usable.
- Fix before publishing physical-error claims: convert to a common unit or report
  per subject with explicit units.

## 2. Spike-count scaling

- `rebin_spike_counts` multiplies counts by `native_dt`. Stored values are about
  `true counts / native_rate`.
- The Phase-2 notebook diagnostic printed about 98.33% relative count difference
  for a 60 Hz session and did not assert a failure.
- A constant per-session scale cancels after `sqrt` and z-score, so normalized
  model inputs are not changed by the scale in a simple way, but stored arrays
  and deployment golden inputs are not raw integer counts.
- Deployment expects scaled counts (about 0 to 0.01).

## 3. Target definition

- Velocity comes from cursor position differences, not from `decoder_state`
  velocity.
- In `monk_j/session3`, correlation with the provided velocity is about
  0.54–0.59.
- Do not call the target "the NWB velocity" without qualification.

## 4. Scope of evaluation

- Session-specific models only; no cross-session or cross-subject transfer.
- 13 sessions from 2 monkeys.
- Within-session trial splits; overlapping windows are not independent samples.
- Phase-5 protocol string mentions `subject_session_holdout`, but the code uses
  within-session trial splits.
- Controls (persistence, shuffled input) cover one session and one model.

## 5. Statistical differences

- Phase-5 uses 10,000-rep bootstrap CIs and paired tests.
- Paper Tables 05/06 use t-based CIs from the paper script. The intervals differ.
- Main Phase-5 tables do not apply multiple-comparison correction; a separate
  exploratory report does.

## 6. Mean Velocity baseline

- Constant predictions have zero variance; Pearson r is undefined.
- `safe_r` maps it to `0.0` in raw Phase-3/4 CSV. Report N/A, not `r = 0`.

## 7. Manuscript and engineering defects

- Manuscript TCN text says 64-dim 1×1 projection and dilations `{1,2,4,8,16}`.
  Code has 4 residual blocks, sizes 32/64/64/64, dilations 1/2/4/8.
- Original root `cpp/CMakeLists.txt` is corrupted; cached build trees are stale.
- `scripts/run_phase8.sh` referenced a missing visualizer; historical script is
  archived.
- README in the original repo references missing `configs/`, `docs/`, and
  `requirements/`.

## 8. Deployment and real-time limits

- Single host, single CPU, single session, one model.
- Localhost UDP replay; no neural acquisition hardware, display, or closed loop.
- 30,000 cycles with 0 deadline misses is one load test, not a guarantee.
- Send-to-completion P99 is about 1.596 ms; model-only ONNX P99 is about
  0.383 ms. Do not mix these definitions.
- Golden stream arrays and model weights have unresolved redistribution terms.

## 9. Partial artifacts

- Historical Phase-8 video is 258 bytes; server log is empty;
  `phase8_summary.json` is missing; timestamps are mixed.
- Seven `phase8_live_20261116_*` directories contain only chain metadata.
- Official target-unit audit returned `RAW_ROOT_NOT_FOUND`.
