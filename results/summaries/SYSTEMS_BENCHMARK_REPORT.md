# Final local systems benchmark report

- Run directory: `<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/results/system_benchmarks/20261010_121211`
- Generated: 2026-10-10 14:04:19+0530

## Numerical equivalence

- PyTorch vs ONNX max absolute normalized-output error: `7.152557373046875e-07`
- PyTorch vs ONNX normalized-output RMSE: `1.40995922492948e-07`
- Equivalence pass: `True`

## Local single-sample CPU latency

| Mode | P50 (µs) | P95 (µs) | P99 (µs) | P99.9 (µs) | Max (µs) | Throughput (calls/s) |
|---|---:|---:|---:|---:|---:|---:|
| pytorch_model_only | 1294.176 | 1938.711 | 2626.477 | 3537.916 | 5208.002 | 716.928 |
| onnxruntime_model_only | 219.801 | 313.560 | 383.224 | 498.031 | 1084.823 | 4306.501 |
| pytorch_full_pipeline | 1335.027 | 1793.697 | 2949.153 | 3855.879 | 6294.329 | 702.235 |
| onnxruntime_full_pipeline | 292.084 | 585.386 | 814.516 | 2131.761 | 5169.878 | 2863.487 |

## Paced 50-Hz C++/ONNX UDP replay

- Requested/observed inference rows: `30000` / `30000`
- Sequence contiguous / source order exact: `True` / `True`
- Missing outputs / extra outputs: `0` / `0`
- Deadline misses over 20000.0 µs: `0`
- Inference p50/p95/p99/p99.9/max (µs): `710.9375` / `1010.7561999999999` / `1257.8183299999987` / `1984.045881000057` / `5624.878`
- Send-to-inference-completion p50/p95/p99/p99.9/max (µs): `902.7090000000001` / `1262.9062999999999` / `1595.8209899999977` / `2884.508122000039` / `6286.16`
- Observed inferences/s: `48.321345127797485`
- CPU/OS completion-period jitter summary: see `streaming_benchmark_summary.json` and `resource_usage_samples.csv`.

## Interpretation cautions

- CPU timing is hardware/OS/build specific; this report is not a hardware-independent latency guarantee.
- UDP localhost replay is not a remote transport or clinical/implant timing test.
- Repeated replay windows in the 10-minute load test are not independent validation observations.
- External dataset validation and cross-subject/session generalization were not evaluated in this run.
- Report actual latency/deadline misses including failures; do not describe the system as real-time safe solely because mean latency is low.

## Main artifacts

- `runtime/runtime_benchmark_summary.json` and `runtime/latency_samples.csv`
- `streaming/streaming_benchmark_summary.json`
- `streaming/stream_log.csv`, `streaming/sender_timing.csv`, `streaming/resource_usage_samples.csv`
- `paper_ready_runtime_table.csv`, `paper_ready_streaming_table.csv`, `final_benchmark_manifest.json`
- Legacy Phase 8 analyzer output: `streaming/server_workdir/results/phase8/phase8_summary.json`
