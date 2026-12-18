# Suggested Commands
- **Initialize environment** (run from repo root before any benchmark):
  `source env.sh` (sets `BITGEN_ROOT` and prepends `parabix-devel/build/bin` for `icgrep`, `hscompile`, `ngap`, `VASim`).
- **Rebuild `cudabitgen` extension** (if `bitgen/template/cuda/*` changes):
  `pip install -e . --no-build-isolation`
- **Run Snort 200-group 1MB benchmark (`--matchstar=true`)**:
  `python ${BITGEN_ROOT}/scripts/run_bitgen.py -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input --input-size=10000 --repeat-input=100 --multi-input=1 --split-input=1 --regex_num_from_file=-1 --regex_group_number=200 --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0 --check 1 --pass-graph-break=-1 --pass-cc-advanced=1 --pass-cc-advanced-max=8 --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1 --pass-zbs-skipping=syncthreads_or --funnelshift-r=true --matchstar=true`
- **Run Brill 200-group 1MB benchmark**:
  Same flags with `-f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_1MB.input` (with `--matchstar=true`, or **omit** `--matchstar` to disable it).
- **CLI caveat**: `scripts/run_bitgen.py` defines `--matchstar` with `type=bool`, so `--matchstar=false` parses as `True`; omit `--matchstar` for `matchstar=False`.
