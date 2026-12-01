#    --pass-zbs-syncthreads-or=true
## True

```bash
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py \
    -f=${BITGEN_ROOT}/datasets_small/snort_small.regex \
    -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input \
    --input-size=10000 --repeat-input=100000 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=2 \
    --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0 \
    --check 1 \
    --pass-graph-break=-1 \
    --pass-cc-advanced=1 --pass-cc-advanced-max=8 \
    --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1 \
    --pass-zbs-syncthreads-or=true
```

----- Timing Data -----
  group   exe   app       name  exec_num     duration  avg_duration  input_size     throughput      count  ref_count check
0  None  None  None  transpose         8    49.477710      6.184714  953.674316  157899.385372        NaN        NaN   NaN
1  None  None  None  run_regex         8  1740.278405    217.534801  953.674316    4489.224240  1600000.0  1600000.0  True
Total count: 1600000.0
Total count ref: 1600000.0
True count: 1
False count: 0

-----------------------

Data saved to /BitGen/raw_results/ac/20261130-174951.csv

## False

```bash
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py \
    -f=${BITGEN_ROOT}/datasets_small/snort_small.regex \
    -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input \
    --input-size=10000 --repeat-input=100000 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=2 \
    --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0 \
    --check 1 \
    --pass-graph-break=-1 \
    --pass-cc-advanced=1 --pass-cc-advanced-max=8 \
    --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1 \
    --pass-zbs-syncthreads-or=false
```

----- Timing Data -----
  group   exe   app       name  exec_num     duration  avg_duration  input_size     throughput      count  ref_count check
0  None  None  None  transpose         8    51.799614      6.474952  953.674316  150821.587189        NaN        NaN   NaN
1  None  None  None  run_regex         8  1782.400841    222.800105  953.674316    4383.133031  1600000.0  1600000.0  True
Total count: 1600000.0
Total count ref: 1600000.0
True count: 1
False count: 0

-----------------------

Data saved to /BitGen/raw_results/ac/20261130-175119.csv

## Conclusion

Currently no perf difference

## broken

```bash
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/testing/testing.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100000 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=2     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=false

LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=false
```

/workspaces/BitGen/.cache_bitgen/bitgen_code_2026_1130_180922/code/kernels/kernel_regex_0.cu

known working:

/workspaces/BitGen/.cache_bitgen/bitgen_code_2026_1130_181735/code/kernels/kernel_regex_0.cu

-        uint32_t alt = bs_or(CC__a, CC__26); // alt:0
+        uint32_t alt = bs_or(CC__a, advance1); // alt:0


# wrong count

```bash
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=false
```

DEBUG: Execute: icgrep -f=/tmp/regex_group.txt -c -d=100 -s=10000 /BitGen/datasets_small/snort_10KB.input
Validation Failed: bs_count: 675900, icgrep_count: 675700

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput     count  ref_count  check
0  None  None  None  transpose         8   0.124069      0.015509    0.953674  62968.996067       NaN        NaN    NaN
1  None  None  None  run_regex         8  47.190465      5.898808    0.953674    165.552512  675900.0   675700.0  False
Total count: 675900.0
Total count ref: 675700.0
True count: 0
False count: 1

-----------------------

Data saved to /BitGen/raw_results/ac/20261130-194921.csv

```bash
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/testing/testing2.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=1 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=false
```

# Perf testing

```bash
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_config.py --app configs/app/full/app_full.yaml --exec configs/exec/exec_tune_best_arpg_1input.yaml
```