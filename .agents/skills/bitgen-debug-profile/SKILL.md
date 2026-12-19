---
name: bitgen-debug-profile
description: >-
  Use this skill when debugging BitGen correctness/match-count regressions,
  inspecting `.cache_bitgen` / `cmd_err.txt` / `run_meta.json`, checking cubin
  register/spill usage via `cuobjdump`, diffing generated CUDA/Python kernels,
  inspecting Pablo IR, bisecting failing regexes against `icgrep`, or running
  fast cached-cubin replay and `nsys`/`ncu` summary analysis via
  `scripts/bitgen_diag.py`. For deep Nsight Systems SQL analysis, use
  `nsight-systems`; for CUDA memory errors, races, or sync bugs, use
  `compute-sanitizer-diagnose-cuda-bugs`.
---

# BitGen Debug & Profile Workflow

Run from the repo root after initializing the environment:

```bash
source env.sh
```

Useful env vars: `LOG=DEBUG` (per-pass IR deltas & top `nvcc` spills), `LOG_TIME=1` (timestamps), `NO_COLOR=1` (auto-disabled when piped).

> `--matchstar` in `scripts/run_bitgen.py` uses `action='store_true'` (`default=False`); omit it to disable matchstar.

## Decision Table

| Goal | Command |
|---|---|
| Check count regressions | `python scripts/check_counts.py` |
| List recent `.cache_bitgen` runs | `python scripts/bitgen_diag.py cache` |
| Inspect `run_meta.json` & `cmd_err.txt` | `python scripts/bitgen_diag.py cache --inspect [dir]` |
| Summarize cubin regs / smem / spills | `python scripts/bitgen_diag.py resources [dir] [--only-spills]` |
| Diff generated code across runs | `python scripts/bitgen_diag.py diff [old] [new] [--group i]` |
| Replay cached cubins (no recompile) | `python scripts/bitgen_diag.py profile --mode run [--target dir]` |
| Capture `nsys` / `ncu` on cached cubins | `python scripts/bitgen_diag.py profile --mode {nsys,ncu} -o <out>` |
| Summarize `.nsys-rep` / `.sqlite` | `python scripts/bitgen_diag.py nsys <report>` |
| Summarize `.ncu-rep` / raw CSV | `python scripts/bitgen_diag.py ncu <report>` |
| Inspect Pablo IR & pass transforms | `python scripts/bitgen_diag.py pablo --regex-file <f> --run-passes` |
| Bisect failing regex vs `icgrep` | `python scripts/bitgen_diag.py bisect -f <regex> -i <input> --emit-case -- <args>` |

Add `--json` to any `bitgen_diag.py` subcommand for machine-readable output.

## Quick Workflows

1. **Count mismatch / regression**: `check_counts.py` -> `bitgen_diag.py bisect --emit-case` -> `bitgen_diag.py pablo` -> `bitgen_diag.py diff`. Verify `check_counts.py` exits `0` and add any minimal reproducer to `tests/count_cases.json`.
2. **Performance profiling**: `bitgen_diag.py profile --mode nsys` -> `bitgen_diag.py nsys` -> `bitgen_diag.py profile --mode ncu` -> `bitgen_diag.py ncu` -> `bitgen_diag.py resources`. Verify `profile` prints a match count matching `run_meta.json`.
3. **Register spills / codegen**: `bitgen_diag.py cache --inspect` -> `bitgen_diag.py resources --only-spills` -> `bitgen_diag.py diff`.

## References & Sibling Skills

- Detailed flags & `run_meta.json` schema: [cli_reference.md](./references/cli_reference.md)
- Step-by-step runbooks with verification checks: [playbooks.md](./references/playbooks.md)
- Deep `.nsys-rep` / SQL analysis: `.agents/skills/nsight-systems/SKILL.md`
- CUDA memory/race/sync errors: `.agents/skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md`
