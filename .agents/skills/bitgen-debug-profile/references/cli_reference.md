# `scripts/bitgen_diag.py` Reference

All subcommands default `target` to the `generated_code` symlink (falling back to the latest `.cache_bitgen/bitgen_code_*/code`) and support `--json`.

## `run_meta.json` Schema

Written automatically into `<cache_code_dir>/run_meta.json` during compile/run:

- `cache_code_dir`, `timestamp`
- `config`: snapshot of backend, input, pass, and CUDA flags
- `input`: `input_path`, `basic_shape`, `n_unit_basic`, `n_char`, `input_mb`, `regex_group_count`, `group_sizes`, `group_previews`
- `kernel`: `regex_func_num`, `tmp_streams_num`, `uses_utf8_index`, `grid_size`, `block_size`, `utf8_grid_size`, `utf8_block_size`
- `timings`: `pcre2pablo_s`, `parse_passes_s`, `codegen_s`, `nvcc_s`, `nvjitlink_s`, `run_regex_ms`, `throughput_mb_s`
- `nvcc`: `cubin_size`, `use_lto`, `compute_capability`, `resources` (`min_regs`, `median_regs`, `max_regs`, `max_smem`, `spill_count`, `top_spills`)
- `validation`: `passed`, `bs_count`, `icgrep_count`, `cached`, `mismatches` (up to 20 entries with `id`, `bs_count`, `icgrep_count`, `delta`, `preview`)

## Subcommands

### `cache`
```bash
python scripts/bitgen_diag.py cache [--limit 15] [--json]
python scripts/bitgen_diag.py cache --inspect [target] [--limit 15] [--json]
```
Lists recent runs (groups, block size, `run_regex_ms`, PASS/FAIL) or inspects a single run's `run_meta.json`, cubin count, and `cmd_err.txt` error/spill lines.

### `resources`
```bash
python scripts/bitgen_diag.py resources [target] [--top 15] [--only-spills] [--json]
```
Runs `cuobjdump --dump-resource-usage` across `kernels/cubin/*.cubin`. Reports min/median/p95/max registers, max shared memory, and count of functions with `stack > 0` or `local > 0`.

### `diff`
```bash
python scripts/bitgen_diag.py diff [left] [right] [--group N | --file rel/path] [--context 3] [--stats-only] [--max-lines 120] [--json]
```
Diffs `kernels/kernel_0.cu` (default), `kernels/kernel_regex_<N>.cu` (`--group`), or any relative path between two cache dirs (defaults to previous vs latest).

### `profile`
```bash
python scripts/bitgen_diag.py profile [--target dir] [--mode run|nsys|ncu] [--output path]
    [--input path] [--input-size N] [--repeat-input N] [--groups N] [--tmp-streams N]
    [--grid G] [--block B] [--warmup 4] [--iters 8]
    [--kernel-name KernelGenerated] [--launch-skip 0] [--launch-count 1] [--ncu-set full] [--json]
```
Relinks cached cubins via `nvjitlink` using `run_meta.json` launch metadata, runs warmup + NVTX-tagged timed iterations wrapped in `cuProfilerStart/Stop`, and verifies match count against `run_meta.json`.

### `nsys`
```bash
python scripts/bitgen_diag.py nsys <report.nsys-rep|report.sqlite> [--top 15] [--json]
```
Exports `.nsys-rep` to a temporary SQLite file when needed and summarizes `CUPTI_ACTIVITY_KIND_KERNEL` durations and `NVTX_EVENTS` ranges.

### `ncu`
```bash
python scripts/bitgen_diag.py ncu <report.ncu-rep|raw.csv> [--top 5] [--json]
```
Extracts SOL throughput, launch config, occupancy, local memory spill requests, and top warp stall reasons (`smsp__average_warps_issue_stalled_*`).

### `pablo`
```bash
python scripts/bitgen_diag.py pablo (--pablo-file f | --regex-file f | --regex r) [--run-passes] [--backend cuda] [--show-insts] [--limit 80] [--keep] [--json]
```
Parses Pablo IR via `BitstreamParser`, optionally runs `run_passes` (use `LOG=DEBUG` for per-pass IR deltas), and prints op counts / instructions.

### `bisect`
```bash
python scripts/bitgen_diag.py bisect -f <regex_file> -i <input_file> [--max-patterns 0] [--max-steps 20] [--timeout 60] [--emit-case] [--json] -- <run_bitgen args>
```
Binary-searches a failing subset of patterns against `icgrep`. With `--emit-case`, prints a snippet ready for `tests/count_cases.json`.
