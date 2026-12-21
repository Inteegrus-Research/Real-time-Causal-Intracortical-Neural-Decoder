# Results and Provenance

## Directory map

| Path | Contents |
|---|---|
| `results/tables/phase3_4/` | 117-run metrics, summaries, controls, acceptance, integrity audit. |
| `results/tables/phase5/` | 117-run ablation metrics, statistics, baseline diagnostics, acceptance. |
| `results/tables/paper/` | Historical paper tables and standardized rows. |
| `results/figures/` | Historical paper figure PDFs. |
| `results/summaries/` | Verification, diagnosis, target-unit, handoff, and benchmark reports. |
| `results/streaming/` | Historical local runtime and streaming benchmark evidence; partial Phase-8 demo logs. |
| `results/deployment/` | Deployment verification summary. |
| `results/manifests/` | Machine-readable artifact manifest and human-readable explanation. |

## Provenance categories

Each manifest entry records one of these categories:

- `HISTORICALLY_EXECUTED_WITH_EVIDENCE`
- `EXISTING_ARTIFACT_EXECUTION_NOT_FULLY_VERIFIED`
- `SOURCE_PRESENT_EXECUTION_UNVERIFIED`
- `PARTIAL_OR_FAILED_EXECUTION`
- `RECONSTRUCTED_OR_INFERRED`
- `PROPOSED_FUTURE_WORK`

The Stage-1 audit uses these categories in detail. The manifest uses the same
categories at file level.

## What was verified in Stage 1

- Phase-3/4 `all_experiments.csv`: 117 rows, all complete; one run recomputed
  from saved arrays; summary means match.
- Phase-5: all 117 prediction NPZs recomputed against `ablation_metrics.csv`
  (max r difference `1.5e-9`, max MAE difference `4.8e-7`).
- Deployment checkpoint hash matches Phase-3/4 session-3 model; stats match
  Phase-2; golden normalization reconstructs.
- Phase-8 demo stream log predictions match stored reference (`2.28e-8`).
- Raw NWB attributes show mixed units (`cm` vs `m`).

## What was not verified

- The new package was not executed end-to-end.
- The full 117-run Phase-3/4 benchmark was not recomputed from scratch.
- The C++ targets were not clean-built or run.
- The paper figures were not visually inspected.
- The demo video and partial live runs were not completed.

## Redacted copies

Six historical files contained local user paths or a Kaggle username. They are
included as clearly labelled redacted copies with placeholders. Numeric values
are unchanged. See `results/REDACTION_NOTE.md` and the manifest `note` fields.

## Artifact manifest

`results/manifests/artifacts.json` records relative path, size, SHA-256,
artifact type, phase, provenance category, original source path, required flag,
and redistribution status. Verify it with:

```bash
python scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json \
  --root .
```

The human-readable explanation is `results/manifests/README.md`.
