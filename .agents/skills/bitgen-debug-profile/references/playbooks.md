# BitGen Playbooks

## 1. Correctness / Match-Count Regression

1. Run the regression suite:
   ```bash
   source env.sh && python scripts/check_counts.py
   ```
   *Verify*: Check which cases report `REGRESSION`, `FAIL`, or `ERROR`.
2. Reproduce with debug logging to get per-pass IR deltas and per-group mismatch previews:
   ```bash
   LOG=DEBUG python scripts/run_bitgen.py -f=<regex> -i=<input> <args> --check 1
   ```
   *Verify*: Inspect `generated_code/run_meta.json` under `validation.mismatches`.
3. Narrow down to a minimal failing regex subset:
   ```bash
   python scripts/bitgen_diag.py bisect -f <regex> -i <input> --emit-case -- <args>
   ```
   *Verify*: Confirm the returned subset still fails with the same mismatch signature; add it to `tests/count_cases.json`.
4. Inspect Pablo IR and diff generated CUDA against a known-good cache dir:
   ```bash
   LOG=DEBUG python scripts/bitgen_diag.py pablo --regex-file <minimal.regex> --run-passes --show-insts
   python scripts/bitgen_diag.py diff <good_cache_dir> generated_code --group 0
   ```
5. After fixing, re-run `python scripts/check_counts.py` and verify exit code `0`.

## 2. Performance Profiling (Fast Cubin Replay)

1. Compile once normally with `scripts/run_bitgen.py` so `generated_code/run_meta.json` and `kernels/cubin/*.cubin` exist.
2. Capture an Nsight Systems timeline without recompiling:
   ```bash
   python scripts/bitgen_diag.py profile --mode nsys --output /tmp/bitgen_run
   python scripts/bitgen_diag.py nsys /tmp/bitgen_run.nsys-rep
   ```
   *Verify*: `profile` prints the match count matching `run_meta.json`; `nsys` shows `KernelGenerated` (and `ComputeUTF8Index` if used).
3. Capture Nsight Compute metrics for `KernelGenerated`:
   ```bash
   python scripts/bitgen_diag.py profile --mode ncu --output /tmp/bitgen_kg --launch-skip 1 --launch-count 1
   python scripts/bitgen_diag.py ncu /tmp/bitgen_kg.ncu-rep
   ```
   *Verify*: Check `sm_throughput_pct`, `achieved_occ_pct`, `local_spill_req_*`, and `stall_long_scoreboard`.
4. For deep SQL queries on `.nsys-rep`, switch to `.agents/skills/nsight-systems/SKILL.md`.

## 3. Codegen & Register-Spill Investigation

1. Inspect the latest run's summary and compiler errors/spills:
   ```bash
   python scripts/bitgen_diag.py cache --inspect
   ```
2. Rank cubin kernels by stack/local spills and register count:
   ```bash
   python scripts/bitgen_diag.py resources --only-spills --top 20
   ```
   *Verify*: Confirm the inspected `code_dir` matches the latest `generated_code` symlink target.
3. Compare generated CUDA before and after an optimization pass:
   ```bash
   python scripts/bitgen_diag.py diff --group <idx>
   ```
