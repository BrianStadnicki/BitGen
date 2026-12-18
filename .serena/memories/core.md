# BitGen

GPU bitstream regex compiler: compiles PCRE regex groups via `icgrep` Pablo IR into fused CUDA kernels.

## Source Map
- `scripts/run_bitgen.py`: CLI entrypoint (`run_bitgen`, `run_bitgen_group_list`), input loading/splitting, transpose, validation.
- `bitgen/from_icgrep.py`: Orchestrates `pcre2pablo` -> `bitstream_parser` -> `run_passes` -> `CudaGenerator` -> `init_kernel` -> `validation` against `icgrep`.
- `bitgen/bitparser/`: `icgrep2.lark` + `bitstream_parser.py` parse `icgrep --ShowOptimizedPablo` IR into `BsInst` lists.
- `bitgen/inst/`: Bitstream IR classes (`BsInst`, `BsAdvance`, `BsMatchStar`, `BsBlockWhile`, `BsWhile`, `BsStreamStore`, etc.) and CUDA lowering.
- `bitgen/passes/`: Optimization/lowering passes (`remove_alias.py`, `cc_advance.py`, `short_circuit.py`, `graph_break.py`).
- `bitgen/codegen/gen_cuda.py`: Emits `kernel_0.py`, `kernel_0.cu` (`KernelGenerated`, `ComputeUTF8Index`), and per-group `kernel_regex_i.cu`.
- `bitgen/backend/cuda/`: `cuda_kernel.py` (`nvcc` -> cubin + `nvjitlink` linking) and `template/` (`template.cu`, `template.py`).

## Project-Wide Invariants
- 8-bit transposed input uses **MSB-first** bit order per `uint32_t` word (byte 0 = bit 31, byte 31 = bit 0).
- `mIndexing_0` (UTF-8 start index) is computed once in `ComputeUTF8Index` into `tmp_streams`, avoiding inline UTF-8 state machines in every regex kernel.
- Result buffers (`result_shape` in `template.py`, `bs_result_stream` stride in `gen_cuda.py`) allocate `n_unit_basic + 1` words (`idx <= n_unit_basic`) so `Advance(..., 1)` on `n_char % 32 == 0` inputs is not truncated; `BSAdvanceLeftStream` returns `0x80000000U` at `idx + unit_offset + 1 == n_unit_basic`.
- `ms_carry` for `bs_match_star` is hoisted as a single `__shared__ uint32_t ms_carry[max_num_ms]` in `KernelGenerated` and passed to each `regex_i(...)` to stay within the 48 KB per-block static shared memory limit.

## Related Memories
- Environment, CUDA toolchain, and Python dependencies: `mem:tech_stack`
- Running benchmarks, `env.sh`, and CLI flag caveats: `mem:suggested_commands`
- IR/CUDA codegen conventions and fused-loop invariants: `mem:conventions`
- End-to-end verification commands for coding tasks: `mem:task_completion`
