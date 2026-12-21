# Phase 8 — Streaming Demonstration

## Scope

Phase 8 runs the exported TCN-V1 model in a C++ ONNX Runtime server, receives
neural samples over localhost UDP, and sends predictions over UDP. It is a
same-host CPU streaming demonstration, not a clinical or hardware-in-the-loop
system.

## Protocol

The wire format is in `src/neural_decoder/streaming/protocol.py`. It matches the
historical `phase8_protocol.py`.

| Packet | Magic | Purpose |
|---|---|---|
| Neural | `NRD1` | One newest neural sample. |
| Seed | `SEED` | 64-bin causal window to seed the ring buffer. |
| Reset | `RSET` | Reset ring buffer between reconstructed trial chains. |
| Truth | `TRTH` | Ground-truth velocity for visualization only. |
| Prediction | `PRED` | Decoded velocity and timing. |
| Done | `DONE` | End of stream. |

The server maintains a 64-bin causal ring buffer. The replay sender reconstructs
exact-overlap chains and never joins across trial boundaries.

## Historical streaming benchmark

- Host: Intel Core i3-1005G1, Arch Linux, 4 logical CPUs, single thread.
- 30,000 paced cycles at 50 Hz; 345 reset gaps.
- 0 missing/extra packets; 0 deadline misses at 20 ms.
- Inference p50/p99: `710.9 / 1257.8 µs`.
- Send-to-completion p50/p99: `902.7 / 1595.8 µs`.
- Observed rate: about `48.32` inferences/s.
- Source:
  `results/streaming/system_benchmarks_20261010_121211/streaming/streaming_benchmark_summary.json`.

## Historical Phase-8 demo

- `stream_log.csv` has 1500 rows.
- Predictions match stored reference predictions with max abs difference
  `2.28e-8`; correlation with truth `0.9904`.
- Source: `results/streaming/phase8_demo/`.
- The historical demo video is 258 bytes and is excluded. The server log is
  empty, and `phase8_summary.json` is missing. Treat the demo as partial.

## Timing definitions

- **Model-only latency:** one forward call of the model on one window.
- **Full pipeline latency:** input transform + model inference + output
  transform.
- **Send-to-completion:** from UDP send timestamp to prediction received; it
  includes localhost transport, server processing, and inference.
- It does **not** include neural acquisition, implant hardware, display, or
  closed-loop control.

## Limits

- One host, one CPU, one model, one session.
- Repeated cycles are a load test, not independent test samples.
- 0 misses in one run does not prove general real-time safety.
- Golden stream arrays are derived from DANDI data and redistribution terms are
  unresolved. The large `stream_windows_counts.npy` is omitted.

## Run

See `docs/deployment.md` and `docs/reproducing_experiments.md`. No C++ build or
streaming run was performed in Stage 2.
