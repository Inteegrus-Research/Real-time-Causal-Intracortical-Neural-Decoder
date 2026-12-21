# Dataset Setup

## Source

- Dandiset: **000404**
- Version used by the historical pipeline: **0.230605.2024**
- Official page: `https://dandiarchive.org/dandiset/000404`
- The dataset is not included in this repository.

## Download

Use the official DANDI client in a clean environment:

```bash
dandi download -o data/raw/000404 DANDI:000404/0.230605.2024
```

The code expects NWB files under `<raw_root>/000404/` or `<raw_root>/`.
`sorted(rglob("*.nwb"))` discovers files deterministically.

Expected layout after download:

```text
data/raw/000404/
├── sub-monk-g/
│   ├── sub-monk-g_ses-session0.nwb
│   └── ...
└── sub-monk-j/
    ├── sub-monk-j_ses-session0.nwb
    └── ...
```

The historical parent project has 13 NWB files (9 `monk_g`, 4 `monk_j`).
Do not include these files in Git.

## Required NWB content

The Phase-2 loader reads `nwb.processing["behavior"]` with these interfaces:

| Interface | Used for |
|---|---|
| `spike_counts` | `[T, C]` neural counts, `rate`, `starting_time` |
| `cursor` | `[T, 2]` cursor position, `rate`, `starting_time` |
| `decoder_state` | Loaded but not used as the target |
| `update_bmi` | Loaded for provenance |
| `te_num` | Loaded for provenance |

Trials are read from `nwb.trials.to_dataframe()` and must contain
`start_time` and `stop_time`.

Subject ID comes from `nwb.subject.subject_id`. Session name is the NWB file
stem.

## Important unit warning

The raw NWB cursor units were verified during the Stage-1 audit:

- `monk_g` sessions: cursor unit `cm`, decoder state `cm, cm/sec`.
- `monk_j` sessions: cursor unit `m`, decoder state `m, m/sec`.

The historical Phase-2 pipeline does **not** convert units and hard-codes
`cm/s`. Until a corrected pipeline is implemented and validated, physical
RMSE/MAE are not comparable across subjects. Scale-invariant metrics (`r`,
`R²`, normalized metrics) are unaffected.

## Kaggle mapping

The original notebooks used Kaggle paths such as:

```text
/kaggle/input/neural-decoder-phase2/neural_decoder/artifacts
/kaggle/working/neural_decoder/artifacts
```

For local use, pass `--raw-root` and `--artifact-root` to
`scripts/run_phase2_pipeline.py`, or edit `configs/project_defaults.json`.
No Kaggle path is required by the new package.

## Check that data are present

```bash
python - <<'PY'
from neural_decoder.data.nwb import discover_nwb_files
files = discover_nwb_files("data/raw/000404")
print(len(files))
for p in files:
    print(p)
PY
```

A full Phase-2 run needs 13 NWB files for the historical benchmark.
