# C++ Source

- `phase8/stream_server.cpp`: UDP streaming server with ONNX Runtime.
- `phase8/CMakeLists.txt`: valid historical Phase-8 CMake.
- `include/neural_decoder.hpp`, `src/main.cpp`: main golden/latency smoke target.
- `CMakeLists.txt`: corrected main-target CMake, reconstructed and **not
  compiled** in Stage 2.

The original root CMake was corrupted at lines 25–26. The corrupt original is
preserved at `experiments/phase8/historical_cpp_CMakeLists.txt`.

Build commands are in `docs/deployment.md`. No compile or hardware run was
performed in Stage 2.
