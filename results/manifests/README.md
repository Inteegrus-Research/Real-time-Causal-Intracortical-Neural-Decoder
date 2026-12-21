# Artifact Manifest

`artifacts.json` is a machine-readable list of retained files outside `audit/`
and the Stage-2 provenance documents. Each entry records:

- relative path;
- file size in bytes;
- SHA-256 checksum;
- artifact type;
- research phase;
- experiment or configuration identifier, where known;
- provenance category;
- original source path in the parent project or original repo;
- whether the file is required for analysis or deployment;
- whether redistribution is safe and permitted.

## Redistribution status

Most historical evidence files are marked `unresolved` because derived data
from DANDI 000404 may have redistribution limits. Code and documentation are
covered by the MIT license. See `LICENSING_NOTES.md`.

## Verify

```bash
python scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json \
  --root .
```

## Rebuild

`scripts/build_artifact_manifest.py` can rebuild a manifest by walking a root.
For provenance fields, use explicit entries; the Stage-2 manifest was built
with explicit source paths and categories.
