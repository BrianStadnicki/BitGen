# Tech Stack
- **Python**: 3.13 (`bitgen-py313` conda env at `/opt/conda/envs/bitgen-py313`).
- **GPU / CUDA**: CUDA Toolkit 13.2 (`nvcc`, `cuda-bindings`/`cuda-python` 13.5 with `nvjitlink`, `cuda-core` 1.2.2), PyTorch 2.11, Triton 3.9.
- **Target Arch**: `setup.py` auto-detects active GPU compute capability via `cuda.core.Device()` (e.g., `sm_120`); `cuda_kernel.py` compiles per-group `.cu` files to `.cubin` with `-rdc=true` and links via `nvjitlink`.
- **Parser & Tooling**: `lark` 1.3.1 (`icgrep2.lark`), `icgrep` (`parabix-devel/build/bin/icgrep`), `mypy` 2.4.1, `numpy` 2.5.2.
- **C++/CUDA Extension**: `bitgen.cudabitgen` built from `bitgen/template/cuda/pybind.cpp` and `kernel.cu` (`-std=c++20`).
