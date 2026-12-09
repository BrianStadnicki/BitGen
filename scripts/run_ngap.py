import argparse
import os
import re
import subprocess

from bitgen.tool.timer import global_timer
from bitgen.tool import exe_command
from bitgen.tool.pcre2anml import pcre2anml


def convert_regex_file_to_anml(regex_file: str, regex_num: int = -1) -> str:
    return pcre2anml(regex_file, None, regex_num=regex_num, random_select=False)


def check_regex_file(file: str, regex_num: int = -1) -> str:
    if not os.path.isfile(file):
        print(f"Input file '{file}' does not exist.")
        raise FileNotFoundError
    file = convert_regex_file_to_anml(file, regex_num=regex_num)
    assert file.endswith(".anml")
    return file


def gen_command(
    regex_file: str,
    corpus_file: str,
    multi_input: int = 1,
    input_size: int = -1,
    precompute_depth: int = 3,
) -> str:
    # OA
    group_num = 256 // multi_input  # 256 for 3090
    if group_num < 1:
        group_num = 1
    chunk_size = -1
    if multi_input > 1:
        chunk_size = input_size
    command = (
        f"ngap -a {regex_file} -i {corpus_file} "
        "--app-name=regex --algorithm=nonblockingallgroups --input-start-pos=0 "
        f"--input-len={input_size} --split-entire-inputstream-to-chunk-size={chunk_size} --group-num={group_num} "
        f"--duplicate-input-stream={multi_input} --unique=false --unique-frequency=10 --use-soa=false "
        "--result-capacity=54619400 --use-uvm=false --data-buffer-fetch-size=25600 "
        "--add-aan-start=1000000 --add-aas-interval=256 --active-threshold=16 "
        f"--precompute-cutoff=-1 --precompute-depth={precompute_depth} --compress-prec-table=true "
        "--pc-use-uvm=false --report-off=false --remove-degree=false "
        "--quit-degree=false --max-nfa-size=-1 --adaptive-aas=true "
        "--quick-validation=1 --validation=false "
    )

    return command


def run_ngap(cmd: str) -> subprocess.CompletedProcess[str]:
    result = exe_command(cmd, check=False, shell=False)
    return result


def get_count(output: str) -> int:
    match = re.search(r"Results number:\s*([\d.]+)", output)
    if match:
        count_str = match.group(1)
    else:
        raise Exception("Failed to get count.")
    return int(count_str)


def get_throughput(output: str) -> float:
    match = re.search(r"throughput\s*=\s*([\d.]+)\s*MB/s", output)
    if match:
        throughput_str = match.group(1)
    else:
        raise Exception("Failed to get throughput.")
    return float(throughput_str)


def get_time(output: str) -> float:
    match = re.search(r"ngap elapsed time:\s*([\d.]+)\s*seconds", output)
    if match:
        time_str = match.group(1)
    else:
        raise Exception("Failed to get throughput.")
    return float(time_str) * 1000  # ms


def run_regex_file(
    regex_file: str,
    input_path: str,
    input_size: int,
    multi_input: int = 1,
    regex_num: int = -1,
    precompute_depth: int = 3,
) -> int:
    warmup_iters = 2
    exec_iters = 3
    re_file = check_regex_file(regex_file, regex_num=regex_num)

    cmd = gen_command(
        re_file,
        input_path,
        multi_input=multi_input,
        input_size=input_size,
        precompute_depth=precompute_depth,
    )
    # warmup
    for _ in range(warmup_iters):
        _ = run_ngap(cmd)
    # run
    ngap_output: subprocess.CompletedProcess[str] | None = None
    for _ in range(exec_iters):
        ngap_output = run_ngap(cmd)
        ngap_time = get_time(ngap_output.stdout)
        global_timer.add_timing("run_regex", ngap_time)  # ms

    assert ngap_output is not None
    ngap_count = get_count(ngap_output.stdout)
    input_size_mb = multi_input * input_size / 1024 / 1024  # MB
    global_timer.append_data("run_regex", "input_size", input_size_mb)
    avg_duration = global_timer.get_value("run_regex", "avg_duration")
    throughput = input_size_mb / avg_duration * 1024  # MB/s
    global_timer.append_data("run_regex", "throughput", throughput)
    return ngap_count


def main() -> None:
    args_parser = argparse.ArgumentParser(description="Benchmark ngAP.")
    # parser.add_argument(
    #     "-e",
    #     type=str,
    #     metavar="STRING",
    #     help="regex.",
    # )
    args_parser.add_argument(
        "-f",
        "--regex_file",
        default="",
        type=str,
        required=True,
        help="Regex file path.",
    )
    args_parser.add_argument(
        "-i",
        "--input_file",
        default="",
        type=str,
        required=True,
        help="Input file path.",
    )
    args_parser.add_argument(
        "--input-size",
        default=1000000,
        type=int,
        help="Input size in Byte.",
    )
    args_parser.add_argument(
        "--multi-input",
        default=1,
        type=int,
        help="Number of input stream.",
    )
    args_parser.add_argument(
        "--precompute-depth",
        default=3,
        type=int,
        help="Precompute depth.",
    )
    args_parser.add_argument(
        "--regex_num_from_file",
        default=-1,
        type=int,
        help="Number of regexes. Only used for regex file.",
    )
    args = args_parser.parse_args()
    run_regex_file(
        args.regex_file,
        args.input_file,
        args.input_size,
        multi_input=args.multi_input,
        regex_num=args.regex_num_from_file,
        precompute_depth=args.precompute_depth,
    )


if __name__ == "__main__":
    try:
        global_timer.reset_timings()
        main()
    finally:
        global_timer.display_timings()
        global_timer.reset_timings()
