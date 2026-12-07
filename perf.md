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
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_config.py --app configs/app/full/app_one.yaml --exec configs/exec/exec_tune_best_arpg_1input.yaml --profile
```

```bash
ncu --kernel-name "KernelGenerated" --launch-skip 5 --launch-count 1 python /BitGen/scripts/run_bitgen.py -f=/BitGen/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=/BitGen/datasets/ANMLZoo/Brill/inputs/brill_1MB.input --input-size=1000000 --repeat-input=1 --multi-input=1 --split-input=1 --regex_num_from_file=100 --regex_group_number=10 --parallel_compile_parabix=1 --parallel_compile_cuda_lto=0 --warmup_iters=8 --exec_iters=8 --backend=cuda --parallel_compile_cuda=1 --regex_group_number=512 --cuda-register-num=64 --cuda_block_size=256 --pass-cc-advanced=1 --pass-cc-advanced-max=16 --pass-short-circuit=1 --pass-short-circuit-interval=4 --pass-short-circuit-syncpoint=1 --pass-graph-break=-1
```

```
Timer: run_regex took 16.5096 ms

----- Timing Data -----
  group                  exe    app       name  exec_num    duration  avg_duration  input_size    throughput
0  None  ac_cuda_fuse_all_o3  Brill  transpose         8    0.123807      0.015476    0.953674  63102.248093
1  None  ac_cuda_fuse_all_o3  Brill  run_regex         8  128.459391     16.057424    0.953674     60.816885

-----------------------


----- Timing Data -----
  group                  exe    app       name  exec_num    duration  avg_duration  input_size    throughput
0  None  ac_cuda_fuse_all_o3  Brill  transpose         8    0.123807      0.015476    0.953674  63102.248093
1  None  ac_cuda_fuse_all_o3  Brill  run_regex         8  128.459391     16.057424    0.953674     60.816885

-----------------------

execs: <StringArray>
['ac_cuda_fuse_all_o3']
Length: 1, dtype: str
apps: <StringArray>
['Brill']
Length: 1, dtype: str
  group                  exe    app       name  exec_num    duration  avg_duration  input_size  throughput
1  None  ac_cuda_fuse_all_o3  Brill  run_regex         8  128.583198       16.0729    0.953674   59.334304
```

zbs:

```
----- Timing Data -----
  group                  exe    app       name  exec_num   duration  avg_duration  input_size    throughput
0  None  ac_cuda_fuse_all_o3  Brill  transpose         8   0.111761      0.013970    0.953674  69903.633205
1  None  ac_cuda_fuse_all_o3  Brill  run_regex         8  87.205903     10.900738    0.953674     89.586825

-----------------------


----- Timing Data -----
  group                  exe    app       name  exec_num   duration  avg_duration  input_size    throughput
0  None  ac_cuda_fuse_all_o3  Brill  transpose         8   0.111761      0.013970    0.953674  69903.633205
1  None  ac_cuda_fuse_all_o3  Brill  run_regex         8  87.205903     10.900738    0.953674     89.586825

-----------------------

execs: <StringArray>
['ac_cuda_fuse_all_o3']
Length: 1, dtype: str
apps: <StringArray>
['Brill']
Length: 1, dtype: str
  group                  exe    app       name  exec_num   duration  avg_duration  input_size  throughput
1  None  ac_cuda_fuse_all_o3  Brill  run_regex         8  87.317664     10.914708    0.953674   87.375156
```
```
    ID  Process ID Process Name  Host Name      Kernel Name  Context  Stream  ...      Metric Unit  Metric Value             Rule Name Rule Type                                   Rule Description Estimated Speedup Type  Estimated Speedup
0    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...               hz  1.198995e+10                   NaN       NaN                                                NaN                    NaN                NaN
1    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...               hz  1.558553e+09                   NaN       NaN                                                NaN                    NaN                NaN
2    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  2.788766e+07                   NaN       NaN                                                NaN                    NaN                NaN
3    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  5.720000e+01                   NaN       NaN                                                NaN                    NaN                NaN
4    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  2.610000e+00                   NaN       NaN                                                NaN                    NaN                NaN
5    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...               ns  1.788550e+07                   NaN       NaN                                                NaN                    NaN                NaN
6    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  6.147000e+01                   NaN       NaN                                                NaN                    NaN                NaN
7    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  1.115000e+01                   NaN       NaN                                                NaN                    NaN                NaN
8    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  2.593649e+07                   NaN       NaN                                                NaN                    NaN                NaN
9    0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  5.885000e+01                   NaN       NaN                                                NaN                    NaN                NaN
10   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN         SOLBottleneck       OPT  This workload exhibits low compute throughput ...                    NaN                NaN
11   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  2.560000e+02                   NaN       NaN                                                NaN                    NaN                NaN
12   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN                   NaN       NaN                                                NaN                    NaN                NaN
13   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  0.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
14   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN                   NaN       NaN                                                NaN                    NaN                NaN
15   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  5.120000e+02                   NaN       NaN                                                NaN                    NaN                NaN
16   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  0.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
17   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...  register/thread  6.400000e+01                   NaN       NaN                                                NaN                    NaN                NaN
18   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...             byte  1.024000e+05                   NaN       NaN                                                NaN                    NaN                NaN
19   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...       byte/block  1.024000e+03                   NaN       NaN                                                NaN                    NaN                NaN
20   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...       byte/block  0.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
21   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...       byte/block  1.945600e+04                   NaN       NaN                                                NaN                    NaN                NaN
22   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...               SM  2.600000e+01                   NaN       NaN                                                NaN                    NaN                NaN
23   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  1.024000e+03                   NaN       NaN                                                NaN                    NaN                NaN
24   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...           thread  1.310720e+05                   NaN       NaN                                                NaN                    NaN                NaN
25   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  1.300000e+01                   NaN       NaN                                                NaN                    NaN                NaN
26   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN                   NaN       NaN                                                NaN                    NaN                NaN
27   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  0.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
28   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN  4.920000e+00                   NaN       NaN                                                NaN                    NaN                NaN
29   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN   LaunchConfiguration       OPT  A wave of thread blocks is defined as the maxi...                 global             20.000
30   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...          cluster  0.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
31   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            block  8.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
32   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  0.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
33   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  0.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
34   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            block  2.400000e+01                   NaN       NaN                                                NaN                    NaN                NaN
35   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            block  2.400000e+01                   NaN       NaN                                                NaN                    NaN                NaN
36   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            block  4.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
37   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            block  5.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
38   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            block  6.000000e+00                   NaN       NaN                                                NaN                    NaN                NaN
39   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...             warp  3.200000e+01                   NaN       NaN                                                NaN                    NaN                NaN
40   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  6.667000e+01                   NaN       NaN                                                NaN                    NaN                NaN
41   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...                %  6.390000e+01                   NaN       NaN                                                NaN                    NaN                NaN
42   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...             warp  3.067000e+01                   NaN       NaN                                                NaN                    NaN                NaN
43   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN  TheoreticalOccupancy       OPT  The 8.00 theoretical warps per scheduler this ...                  local             33.330
44   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  5.607704e+06                   NaN       NaN                                                NaN                    NaN                NaN
45   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  8.577853e+08                   NaN       NaN                                                NaN                    NaN                NaN
46   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  2.593649e+07                   NaN       NaN                                                NaN                    NaN                NaN
47   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  7.247874e+08                   NaN       NaN                                                NaN                    NaN                NaN
48   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  1.979712e+07                   NaN       NaN                                                NaN                    NaN                NaN
49   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  4.371806e+08                   NaN       NaN                                                NaN                    NaN                NaN
50   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  2.593649e+07                   NaN       NaN                                                NaN                    NaN                NaN
51   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  7.247874e+08                   NaN       NaN                                                NaN                    NaN                NaN
52   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  2.593647e+07                   NaN       NaN                                                NaN                    NaN                NaN
53   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...            cycle  2.899150e+09                   NaN       NaN                                                NaN                    NaN                NaN
54   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN     WorkloadImbalance       OPT  One or more SMs have a much higher number of a...                 global              7.598
55   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN     WorkloadImbalance       OPT  One or more SMSPs have a much higher number of...                 global              7.598
56   0       42106   python3.13  127.0.0.1  KernelGenerated        1      13  ...              NaN           NaN     WorkloadImbalance       OPT  One or more L1 Slices have a much higher numbe...                 global              7.598

```

# Larger perf tests


```
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_10MB.input     --input-size=10000 --repeat-input=10000 --multi-input=1  --split-input=1 --regex_num_from_file=1000 --regex_group_number=100     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=true
```

----- Timing Data -----
  group   exe   app       name  exec_num      duration  avg_duration  input_size     throughput       count   ref_count  check
0  None  None  None  transpose         8     4.909874      0.613734   95.367432  159118.136237         NaN         NaN    NaN
1  None  None  None  run_regex         8  9934.977995   1241.872249   95.367432      78.636309  39909989.0  11559997.0  False


```
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_10MB.input     --input-size=10000 --repeat-input=10000 --multi-input=1  --split-input=1 --regex_num_from_file=1000 --regex_group_number=100     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=true --balance_regex_groups=k-means

  group   exe   app       name  exec_num      duration  avg_duration  input_size     throughput       count   ref_count  check
0  None  None  None  transpose         8      4.751886      0.593986   95.367432  164408.405423         NaN         NaN    NaN
1  None  None  None  run_regex         8  10296.446542   1287.055818   95.367432      75.875691  29139991.0  11559997.0  False
```

change regex group number:

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_10MB.input     --input-size=10000 --repeat-input=10000 --multi-input=1  --split-input=1 --regex_num_from_file=1000 --regex_group_number=300 --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0 --check 1--pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=true

  group   exe   app       name  exec_num     duration  avg_duration  input_size     throughput
0  None  None  None  transpose         8     4.821447      0.602681   95.367432  162036.417576
1  None  None  None  run_regex         8  9069.777021   1133.722128   95.367432      86.137730
```

```
 python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_10MB.input     --input-size=10000 --repeat-input=10000 --multi-input=1  --split-input=1 --regex_num_from_file=1000 --regex_group_number=300 --balance_regex_groups=k-means

```


```
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=true

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput     count  ref_count  check
0  None  None  None  transpose         8   0.119511      0.014939    0.953674  65370.551221       NaN        NaN    NaN
1  None  None  None  run_regex         8  45.694336      5.711792    0.953674    170.973050  675900.0   675700.0  False
```

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=true --balance_regex_groups=k-means

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput     count  ref_count check
0  None  None  None  transpose         8   0.121533      0.015192    0.953674  64282.952495       NaN        NaN   NaN
1  None  None  None  run_regex         8  44.201663      5.525208    0.953674    176.746744  675700.0   675700.0  True

python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=true 

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput     count  ref_count  check
0  None  None  None  transpose         8   0.116082      0.014510    0.953674  67301.563992       NaN        NaN    NaN
1  None  None  None  run_regex         8  44.847304      5.605913    0.953674    174.202222  675900.0   675700.0  False
```