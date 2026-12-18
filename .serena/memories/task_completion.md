# Task Completion Checks
Run the relevant validation commands from repo root after `source env.sh`:
1. **Snort 200-group 1MB (`--matchstar=true --check 1`)**:
   Expect `Validation Passed: count 247099`.
2. **Brill 200-group 1MB (`--matchstar=true --check 1`)**:
   Expect `Validation Passed: count 452788`.
3. **Brill 200-group 1MB (`matchstar=False`, omit `--matchstar`, `--check 1`)** (when touching `BsWhile`, `cc_advance`, `remove_alias`, or `BsStreamStore`):
   Expect `Validation Passed: count 452788`.
4. **Type check** (when touching Python signatures/types):
   `mypy bitgen`
