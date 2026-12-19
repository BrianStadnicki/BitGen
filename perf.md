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
    --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1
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
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/testing/testing.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100000 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=2     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1  

LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1    
```

/workspaces/BitGen/.cache_bitgen/bitgen_code_2026_1130_180922/code/kernels/kernel_regex_0.cu

known working:

/workspaces/BitGen/.cache_bitgen/bitgen_code_2026_1130_181735/code/kernels/kernel_regex_0.cu

-        uint32_t alt = bs_or(CC__a, CC__26); // alt:0
+        uint32_t alt = bs_or(CC__a, advance1); // alt:0


# wrong count

```bash
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1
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
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/testing/testing2.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=1 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1  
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

# Regex grouping prob don't matter too much
# Profiling more?
```
ncu --kernel-name "KernelGenerated" --launch-skip 5 --launch-count 1 python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/inputs/snort_10MB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 0     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-syncthreads-or=true

----- Timing Data -----
  group   exe   app       name  exec_num     duration  avg_duration  input_size    throughput     count  ref_count  check
0  None  None  None  transpose         8     0.328361      0.041045    0.953674  23792.411203       NaN        NaN    NaN
1  None  None  None  run_regex         8  1103.304513    137.913064    0.953674      7.081001  464100.0   463900.0  False
Total count: 464100.0
Total count ref: 463900.0
True count: 0
False count: 1

-----------------------

Data saved to /BitGen/raw_results/ac/20261207-225126.csv
Empty DataFrame
Columns: [inst, count]
Index: []
==PROF== Disconnected from process 136895
[136895] python3.13@127.0.0.1
  KernelGenerated (200, 1, 1)x(512, 1, 1), Context 1, Stream 13, Device 0, CC 12.0
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        11.99
    SM Frequency                    Ghz         1.56
    Elapsed Cycles                cycle     14009179
    Memory Throughput                 %        42.96
    DRAM Throughput                   %         2.83
    Duration                         ms         8.99
    L1/TEX Cache Throughput           %        45.37
    L2 Cache Throughput               %         7.85
    SM Active Cycles              cycle  13250866.73
    Compute (SM) Throughput           %        42.96
    ----------------------- ----------- ------------

    OPT   This workload exhibits low compute throughput and memory bandwidth utilization relative to the peak           
          performance of this device. Achieved compute throughput and/or memory bandwidth below 60.0% of peak           
          typically indicate latency issues. Look at Scheduler Statistics and Warp State Statistics for potential       
          reasons.                                                                                                      

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   512
    Cluster Scheduling Policy                           PolicySpread
    Cluster Size                                                   0
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                    200
    Preferred Cluster Size                                         0
    Registers Per Thread             register/thread             128
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block       Kbyte/block           19.23
    # SMs                                         SM              26
    Stack Size                                                  1024
    Threads                                   thread          102400
    # TPCs                                                        13
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                7.69
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Max Active Clusters                 cluster            0
    Max Cluster Size                      block            8
    Overall GPU Occupancy                     %            0
    Cluster Occupancy                         %            0
    Block Limit Barriers                  block           24
    Block Limit SM                        block           24
    Block Limit Registers                 block            1
    Block Limit Shared Mem                block            1
    Block Limit Warps                     block            3
    Theoretical Active Warps per SM        warp           16
    Theoretical Occupancy                     %        33.33
    Achieved Occupancy                        %        33.33
    Achieved Active Warps Per SM           warp        16.00
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 66.67%                                                                                    
          The 4.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the       
          hardware maximum of 12. This kernel's theoretical occupancy (33.3%) is limited by the number of required      
          registers, and the required amount of shared memory.                                                          

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle      3052528
    Total DRAM Elapsed Cycles        cycle    430960640
    Average L1 Active Cycles         cycle  13250866.73
    Total L1 Elapsed Cycles          cycle    363859354
    Average L2 Active Cycles         cycle   8697856.81
    Total L2 Elapsed Cycles          cycle    218873456
    Average SM Active Cycles         cycle  13250866.73
    Total SM Elapsed Cycles          cycle    363859354
    Average SMSP Active Cycles       cycle  13250648.36
    Total SMSP Elapsed Cycles        cycle   1455437416
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 5.163%                                                                                          
          One or more SMs have a much higher number of active cycles than the average number of active cycles.          
          Additionally, other SMs have a much lower number of active cycles than the average number of active cycles.   
          Maximum instance value is 5.45% above the average, while the minimum instance value is 7.39% below the        
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.163%                                                                                          
          One or more SMSPs have a much higher number of active cycles than the average number of active cycles.        
          Additionally, other SMSPs have a much lower number of active cycles than the average number of active         
          cycles. Maximum instance value is 5.45% above the average, while the minimum instance value is 7.39% below    
          the average.                                                                                                  
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.163%                                                                                          
          One or more L1 Slices have a much higher number of active cycles than the average number of active cycles.    
          Additionally, other L1 Slices have a much lower number of active cycles than the average number of active     
          cycles. Maximum instance value is 5.45% above the average, while the minimum instance value is 7.39% below    
          the average.      
```

```
ncu --kernel-name "KernelGenerated" --launch-skip 5 --launch-count 1 -o profilebrill1  python /BitGen/scripts/run_bitgen.py -f=/BitGen/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=/BitGen/datasets/ANMLZoo/Brill/inputs/brill_1MB.input --input-size=1000000 --repeat-input=1 --multi-input=1 --split-input=1 --regex_num_from_file=-1 --regex_group_number=100 --parallel_compile_parabix=1 --parallel_compile_cuda_lto=0 --warmup_iters=8 --exec_iters=8 --backend=cuda --parallel_compile_cuda=1 --regex_group_number=512 --cuda-register-num=64 --cuda_block_size=256 --pass-cc-advanced=1 --pass-cc-advanced-max=16 --pass-short-circuit=1 --pass-short-circuit-interval=4 --pass-short-circuit-syncpoint=1 --pass-graph-break=-1 --pass-zbs-syncthreads-or=true


```

```
ncu --kernel-name "KernelGenerated" --launch-skip 5 --set full --launch-count 1 -f -o profilebrill1  python /BitGen/scripts/run_bitgen.py -f=/BitGen/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=/BitGen/datasets/ANMLZoo/Brill/inputs/brill_1MB.input --input-size=1000000 --repeat-input=1 --multi-input=1 --split-input=1 --regex_num_from_file=-1 --regex_group_number=100 --parallel_compile_parabix=1 --parallel_compile_cuda_lto=0 --warmup_iters=8 --exec_iters=8 --backend=cuda --parallel_compile_cuda=1 --regex_group_number=512 --cuda-register-num=64 --cuda_block_size=256 --pass-cc-advanced=1 --pass-cc-advanced-max=16 --pass-short-circuit=1 --pass-short-circuit-interval=4 --pass-short-circuit-syncpoint=1 --pass-graph-break=-1 --pass-zbs-syncthreads-or=true

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput
0  None  None  None  transpose         8   0.307010      0.038376    0.953674  25447.054875
1  None  None  None  run_regex         8  83.842903     10.480363    0.953674     93.180218
```

### improve occupency by reducing instructions, 8 theoretical warps out of 12, limited by required registers

```
ncu --kernel-name "KernelGenerated" --launch-skip 5 --set full --launch-count 1 -f -o profilebrill2  python /BitGen/scripts/run_bitgen.py -f=/BitGen/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=/BitGen/datasets/ANMLZoo/Brill/inputs/brill_1MB.input --input-size=1000000 --repeat-input=1 --multi-input=1 --split-input=1 --regex_num_from_file=-1 --regex_group_number=100 --parallel_compile_parabix=1 --parallel_compile_cuda_lto=0 --warmup_iters=8 --exec_iters=8 --backend=cuda --parallel_compile_cuda=1 --regex_group_number=512 --cuda-register-num=48 --cuda_block_size=256 --pass-cc-advanced=1 --pass-cc-advanced-max=16 --pass-short-circuit=1 --pass-short-circuit-interval=4 --pass-short-circuit-syncpoint=1 --pass-graph-break=-1 --pass-zbs-syncthreads-or=true

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput
0  None  None  None  transpose         8   0.325697      0.040712    0.953674  23987.017982
1  None  None  None  run_regex         8  76.487330      9.560916    0.953674    102.141100
```

Improved but much more spillover

Local Memory Spilling Requests	5,494,700

```
ncu --kernel-name "KernelGenerated" --launch-skip 5 --set full --launch-count 1 -f -o profilebrill3  python /BitGen/scripts/run_bitgen.py -f=/BitGen/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex -i=/BitGen/datasets/ANMLZoo/Brill/inputs/brill_1MB.input --input-size=1000000 --repeat-input=1 --multi-input=1 --split-input=1 --regex_num_from_file=-1 --regex_group_number=100 --parallel_compile_parabix=1 --parallel_compile_cuda_lto=0 --warmup_iters=8 --exec_iters=8 --backend=cuda --parallel_compile_cuda=1 --regex_group_number=512 --cuda-register-num=48 --cuda_block_size=256 --pass-cc-advanced=1 --pass-cc-advanced-max=16 --pass-short-circuit=1 --pass-short-circuit-interval=4 --pass-short-circuit-syncpoint=1 --pass-graph-break=-1 --pass-zbs-syncthreads-or=true --cuda_register_usage_level=true

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput
0  None  None  None  transpose         8   0.324560      0.040570    0.953674  24071.049926
1  None  None  None  run_regex         8  81.809771     10.226221    0.953674     95.495928
```

Optimising cuda register usage level more aggressively makes no good change, still spillover

# __funnelshift_r

Only slight improvement:

```
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets_small/snort_small.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100000 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=2     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or

----- Timing Data -----
  group   exe   app       name  exec_num     duration  avg_duration  input_size     throughput      count  ref_count check
0  None  None  None  transpose         8    55.736492      6.967062  953.674316  140168.491404        NaN        NaN   NaN
1  None  None  None  run_regex         8  1707.107885    213.388486  953.674316    4576.453585  1600000.0  1600000.0  True
```

```
LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets_small/snort_small.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100000 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=2     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r

----- Timing Data -----
  group   exe   app       name  exec_num     duration  avg_duration  input_size     throughput      count  ref_count check
0  None  None  None  transpose         8    51.319841      6.414980  953.674316  152231.570631        NaN        NaN   NaN
1  None  None  None  run_regex         8  1704.224091    213.028011  953.674316    4584.197607  1600000.0  1600000.0  True
```

# Matchstar

```
 LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r


Validation Failed: bs_count: 675900, icgrep_count: 675700

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput     count  ref_count  check
0  None  None  None  transpose         8   0.119757      0.014970    0.953674  65236.270046       NaN        NaN    NaN
1  None  None  None  run_regex         8  38.843784      4.855473    0.953674    201.126131  675900.0   675700.0  False
Total count: 675900.0
Total count ref: 675700.0
```

```
 LOG=DEBUG python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Snort/regex/snort.1chip.fix.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets_small/snort_10KB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r --matchstar

Validation Failed: bs_count: 676150, icgrep_count: 675700

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput     count  ref_count  check
0  None  None  None  transpose         8   0.117763      0.014720    0.953674  66340.871029       NaN        NaN    NaN
1  None  None  None  run_regex         8  34.619172      4.327397    0.953674    225.669753  676150.0   675700.0  False
```

Improved throughput by a bit, but count wrong still

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_1MB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r

Validation Failed: bs_count: 452788, icgrep_count: 116897

----- Timing Data -----
  group   exe   app       name  exec_num    duration  avg_duration  input_size    throughput     count  ref_count  check
0  None  None  None  transpose         8    0.114431      0.014304    0.953674  68272.583429       NaN        NaN    NaN
1  None  None  None  run_regex         8  158.366855     19.795857    0.953674     49.331661  452788.0   116897.0  False
```

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_1MB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r --matchstar

Validation Failed: bs_count: 29300, icgrep_count: 116897

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput    count  ref_count  check
0  None  None  None  transpose         8   0.121881      0.015235    0.953674  64099.408685      NaN        NaN    NaN
1  None  None  None  run_regex         8  38.028036      4.753504    0.953674    205.440533  29300.0   116897.0  False
```

4x throughput improvement but very wrong match count

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_1MB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r --matchstar

----- Timing Data -----
  group   exe   app       name  exec_num    duration  avg_duration  input_size    throughput     count  ref_count check
0  None  None  None  transpose         8    0.123248      0.015406    0.953674  63388.454622       NaN        NaN   NaN
1  None  None  None  run_regex         8  115.719224     14.464903    0.953674     67.512551  452788.0   452788.0  True
Total count: 452788.0
Total count ref: 452788.0
True count: 1
False count: 0
```

Fixed

# icgrep pablo options

``` normal
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_1MB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1     --pass-cc-advanced=1 --pass-cc-advanced-max=8     --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r --matchstar

----- Timing Data -----
  group   exe   app       name  exec_num    duration  avg_duration  input_size    throughput     count  ref_count check
0  None  None  None  transpose         8    0.164148      0.020518    0.953674  47594.244334       NaN        NaN   NaN
1  None  None  None  run_regex         8  139.655366     17.456921    0.953674     55.941280  452788.0   452788.0  True
Total count: 452788.0
Total count ref: 452788.0
True count: 1
False count: 0
```

pablo --BitMovement=Advance        -- 55.933557         -- same 
pablo --CarryMode=Compressed       -- 55.834542         -- same
pablo --EnableDistribution         -- 60.529817         -- improved perf
pablo --BitMovement=Advance --EnableDistribution -- 60.529817   -- same
pablo --BitMovement=Advance --EnableDistribution --Flatten -- 60.529817   -- same

Distribution law optimisation is good but fails on Snort cases cos of Ternary statements

# Disable CC advance

Big perf improvement 55mbps vs 81mbps

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/regex/brill.1chip.icgrep.anml.unique.regex     -i=${BITGEN_ROOT}/datasets/ANMLZoo/Brill/inputs/brill_1MB.input     --input-size=10000 --repeat-input=100 --multi-input=1  --split-input=1 --regex_num_from_file=-1 --regex_group_number=200     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1         --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=1 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r --matchstar

----- Timing Data -----
  group   exe   app       name  exec_num   duration  avg_duration  input_size    throughput     count  ref_count check
0  None  None  None  transpose         8   0.132919      0.016615    0.953674  58776.396216       NaN        NaN   NaN
1  None  None  None  run_regex         8  95.671389     11.958924    0.953674     81.659732  452788.0   452788.0  True
```

# Protomota

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/ANMLZoo/Protomata/regex/2340sigs.1chip.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets/ANMLZoo/Protomata/inputs/uniprot_fasta_10MB.input     --input-size=10000 --repeat-input=10000 --multi-input=1  --split-input=1 --regex_num_from_file=1000 --regex_group_number=100     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1       --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=2 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r --matchstar

----- Timing Data -----
  group   exe   app       name  exec_num     duration  avg_duration  input_size     throughput      count  ref_count check
0  None  None  None  transpose         8     4.771049      0.596381   95.367432  163748.056234        NaN        NaN   NaN
1  None  None  None  run_regex         8  1875.184552    234.398069   95.367432     416.625659  6360000.0  6360000.0  True
```

# ExactMatch

```
python ${BITGEN_ROOT}/scripts/run_bitgen.py     -f=${BITGEN_ROOT}/datasets/Regex/Bro217/regex/bro217.re.icgrep.anml.unique.regex -i=${BITGEN_ROOT}/datasets/Regex/Bro217/inputs/bro217_depth_s0_p0.75.trace.input     --input-size=10000 --repeat-input=10000 --multi-input=1  --split-input=1 --regex_num_from_file=1000 --regex_group_number=100     --parallel_compile_parabix=1 --backend=cuda --parallel_compile_cuda=1 --parallel_compile_cuda_lto=0     --check 1     --pass-graph-break=-1       --pass-short-circuit=1 --pass-short-circuit-start=2 --pass-short-circuit-interval=2 --pass-short-circuit-syncpoint=1     --pass-zbs-skipping=syncthreads_or --funnelshift-r --matchstar

----- Timing Data -----
  group   exe   app       name  exec_num    duration  avg_duration  input_size     throughput      count  ref_count check
0  None  None  None  transpose         8    4.766666      0.595833   95.367432  163898.624489        NaN        NaN   NaN
1  None  None  None  run_regex         8  367.482229     45.935279   95.367432    2125.953144  1520000.0  1520000.0  True
```