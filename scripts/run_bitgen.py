
from collections.abc import Iterable
from typing import Any, get_args
import pandas as pd
import re._parser
import os
import torch
import argparse
import re
import random
import math
from k_means_constrained import KMeansConstrained
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from numpy.typing import NDArray

from bitgen.from_icgrep import (
    init_cached_module_path,
    init_cached_path,
    run_regex_kernel,
    compile_regex,
    compile_regex_group_list,
    compile_xml,
    load_input_stream,
)
from bitgen.bitstream import transpose_bytestream_to_bitstream
from bitgen.tool.timer import global_timer
from bitgen.tool.pcre import read_regex_from_pcre_file
import bitgen.config as cfg
from bitgen.log import MyLogger


def _identity_analyzer(features: list[str]) -> list[str]:
    return features


def split_input(input_stream_tensor: torch.Tensor, split_input_num: int) -> torch.Tensor:
    if split_input_num < 1:
        return input_stream_tensor
    if split_input_num == 1:
        return input_stream_tensor.unsqueeze(0)
    raise NotImplementedError


def select_regex(regexes: list[str], regex_num: int = -1, random_select: bool = False) -> list[str]:
    if regex_num > 0:
        if random_select:
            print(
                f"Random select {regex_num} regexes from file ({len(regexes)} regexes)"
            )
            random.seed(42)
            regexes = random.sample(regexes, regex_num)
        else:
            print(f"Select {regex_num} regexes from file ({len(regexes)} regexes)")
            regexes = regexes[:regex_num]
    return regexes


def select_regex_from_file(
    regex_file: str, regex_num: int = -1, random_select: bool = False
) -> list[str]:
    regexes = read_regex_from_pcre_file(regex_file)
    regexes = select_regex(regexes, regex_num, random_select)
    return regexes


def extract_regex_features(pattern: str) -> set[str]:
    if not pattern.startswith("/"):
        pattern = "/" + pattern
    if not pattern.endswith("/"):
        pattern = pattern + "/"

    pattern = pattern.replace("\\h", r"\\h")
    pattern = re.sub(r"\\x([A-Z0-9])[^A-Z0-9]", r"\\x0\1", pattern)
    pattern = re.sub(r"\(\?([^:].*)\)", r"\(\?:\1\)", pattern)
    matches: list[tuple[str, str]] = re.findall(r"\\x(\d{2})-\\x(\d{2})", pattern)
    for match in matches:
        if match[0] > match[1]:
            pattern = pattern.replace(
                f"\\x{match[0]}-\\x{match[1]}", f"\\x{match[1]}-\\x{match[0]}"
            )

    re_parser: Any = re._parser
    try:
        parsed: Iterable[tuple[Any, Any]] = re_parser.parse(pattern)
    except re.error:
        raise Exception(f"failed to parse regex{pattern}")

    features: set[str] = set()

    def walk(sub_pattern: Iterable[tuple[Any, Any]], depth: int = 0) -> None:
        current_literals: list[str] = []

        for op, av in sub_pattern:
            if op == re_parser.LITERAL:
                current_literals.append(chr(int(av)))
                continue

            if len(current_literals) > 0:
                features.add("".join(current_literals))
                current_literals = []

            if op == re_parser.SUBPATTERN:
                # av is (group_id, add_flags, del_flags, subpattern)
                _, _, _, sub_nodes = av
                walk(sub_nodes, depth + 1)

            elif op == re_parser.IN:
                # Character class like [0-9] or \d
                features.add(f"CHARCLASS:{av}")

            elif op in (re_parser.MAX_REPEAT, re_parser.MIN_REPEAT):
                _, _, sub_nodes = av
                walk(sub_nodes, depth)

            elif op == re_parser.BRANCH:
                for branch in av[1]:
                    walk(branch, depth + 1)

        if len(current_literals) > 0:
            features.add("".join(current_literals))

    walk(parsed)

    return features


def group_regex_in_list(regex_list: list[str], regex_group_number: int) -> list[list[str]]:
    assert isinstance(regex_list, list)
    if regex_group_number >= 1:
        if regex_group_number > len(regex_list):
            regex_group_number = len(regex_list)
        regex_group_list = balance_regex_groups(regex_list, regex_group_number)
    else:
        regex_group_list = [[regex] for regex in regex_list]
    regex_group_list = [
        regex_group for regex_group in regex_group_list if len(regex_group) > 0
    ]
    return regex_group_list


def regex_custom_length(regex: str) -> int:
    regex = re.sub(r'\\x[0-9A-Fa-f]{2}', 'X', regex)
    regex = re.sub(r'\[[^\]]+\]', 'Y', regex)
    return len(regex)


def balance_regex_groups(regex_list: list[str], regex_group_number: int) -> list[list[str]]:
    regex_group_list: list[list[str]]
    if cfg.GLOBAL_CONFIG["balance_regex_groups"] == "k-means":
        regex_list.sort(key=regex_custom_length)
        regexes_features = [list(extract_regex_features(reg)) for reg in regex_list]
        vectoriser = TfidfVectorizer(analyzer=_identity_analyzer)
        tfidf_matrix: Any = vectoriser.fit_transform(regexes_features)
        X: NDArray[np.float64] = np.asarray(tfidf_matrix.toarray(), dtype=np.float64)

        clf = KMeansConstrained(
            n_clusters=regex_group_number,
            size_min=math.floor(len(regex_list) / regex_group_number),
            size_max=math.ceil(len(regex_list) / regex_group_number),
            random_state=42,
        )
        labels: NDArray[Any] = np.asarray(clf.fit_predict(X))

        regex_group_list = [[] for _ in range(regex_group_number)]
        for rx, label in zip(regex_list, labels):
            regex_group_list[int(label)].append(rx)
    elif cfg.GLOBAL_CONFIG["balance_regex_groups"] == "lpt":
        # Longest Processing Time first packs heavy regexes before filling gaps with short ones.
        regex_list.sort(key=regex_custom_length, reverse=True)
        regex_group_list = [[] for _ in range(regex_group_number)]
        group_lengths = [0] * regex_group_number
        for regex in regex_list:
            length = regex_custom_length(regex)
            min_index = group_lengths.index(min(group_lengths))
            regex_group_list[min_index].append(regex)
            group_lengths[min_index] += length
    else:
        regex_list.sort(key=regex_custom_length)
        regex_group_list = [[] for _ in range(regex_group_number)]
        group_lengths = [0] * regex_group_number
        for regex in regex_list:
            length = regex_custom_length(regex)
            min_index = group_lengths.index(min(group_lengths))
            regex_group_list[min_index].append(regex)
            group_lengths[min_index] += length

    return regex_group_list

# def balance_regex_groups(regex_list, regex_group_number):
#     regex_list.sort(key=len, reverse=False)
#     regex_group_size = math.ceil(len(regex_list) / regex_group_number)
#     regex_group_list = [[] for _ in range(regex_group_number)]
#     remain_regex_num = regex_group_size * regex_group_number - len(regex_list)
#     compeleted_group = regex_group_number - remain_regex_num
#     compeleted_regex_start = compeleted_group * regex_group_size
#     for group_id in range(regex_group_number):
#         if group_id < compeleted_group:
#             regex_group_list[group_id] = regex_list[
#                 group_id * regex_group_size : (group_id + 1) * regex_group_size
#             ]
#         else:
#             regex_group_list[group_id] = regex_list[
#                 compeleted_regex_start
#                 + (group_id - compeleted_group)
#                 * (regex_group_size - 1) : compeleted_regex_start
#                 + (group_id - compeleted_group + 1) * (regex_group_size - 1)
#             ]
#     return regex_group_list


def run_bitgen_group_list(
    regex_group_list: list[list[str]],
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor,
) -> None:
    assert isinstance(regex_group_list, list)
    assert isinstance(regex_group_list[0], list)

    print(
        f"Regex group list info: regex_num={sum([len(group) for group in regex_group_list])}, list_size = {len(regex_group_list)}, group_size = {len(regex_group_list[0])}"
    )

    init_cached_path()
    init_cached_module_path()

    if cfg.GLOBAL_CONFIG["regex_group_serial"]:
        for regex_group_id, regex_group in enumerate(regex_group_list):
            global_timer.set_group("regex_group_" + str(regex_group_id))
            single_group_list: list[list[str]] = [regex_group]
            kernel_path = compile_regex_group_list(
                single_group_list,
                input_path,
                input_stream_tensor,
                basic_stream_tensor,
            )
            if not cfg.GLOBAL_CONFIG["dry_run"] and kernel_path is not None:
                print(f"Run regex group {regex_group_id}")
                run_regex_kernel(
                    kernel_path,
                    single_group_list,
                    input_path,
                    input_stream_tensor,
                    basic_stream_tensor,
                )
    else:
        kernel_path = compile_regex_group_list(
            regex_group_list,
            input_path,
            input_stream_tensor,
            basic_stream_tensor,
        )
        if not cfg.GLOBAL_CONFIG["dry_run"] and kernel_path is not None:
            run_regex_kernel(
                kernel_path,
                regex_group_list,
                input_path,
                input_stream_tensor,
                basic_stream_tensor,
            )


def run_bitgen_str(
    regex: str,
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor,
) -> None:
    assert isinstance(regex, str)
    kernel_path = compile_regex(
        regex,
        input_path,
        input_stream_tensor,
        basic_stream_tensor,
    )
    if not cfg.GLOBAL_CONFIG["dry_run"]:
        run_regex_kernel(
            kernel_path,
            regex,
            input_path,
            input_stream_tensor,
            basic_stream_tensor,
        )


def run_xml(
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor,
) -> None:
    kernel_path = compile_xml(
        "xml_parser",
        input_path,
        input_stream_tensor,
        basic_stream_tensor,
    )
    if not cfg.GLOBAL_CONFIG["dry_run"]:
        run_regex_kernel(
            kernel_path,
            "xml_parser",
            input_path,
            input_stream_tensor,
            basic_stream_tensor,
        )


def run_bitgen(
    input_path: str,
    regex: str,
    regex_from_file: bool = False,
    is_xml: bool = False,
) -> None:
    # Load input stream
    input_stream = load_input_stream(input_path)

    # Limit input stream length
    input_size = cfg.GLOBAL_CONFIG["input_size"]
    if input_size:
        MyLogger.info(f"[Inputstream]: Limit input stream length to {input_size} bytes")
        input_stream = input_stream[:input_size]
    input_stream_tensor: torch.Tensor = torch.ByteTensor(list(input_stream))

    # Replicate input stream
    repeat_input_num = cfg.GLOBAL_CONFIG["repeat_input"]
    if repeat_input_num > 1:
        original_shape = input_stream_tensor.size()
        input_stream_tensor = input_stream_tensor.repeat(repeat_input_num)
        new_shape = input_stream_tensor.size()
        MyLogger.info(
            f"[Inputstream]: Repeat input stream tensor {repeat_input_num} times: from {original_shape} to {new_shape}"
        )

    # Simulate multiple input streams
    multi_input = cfg.GLOBAL_CONFIG["multi_input"]
    if multi_input >= 1:
        input_stream_tensor = input_stream_tensor.repeat(multi_input, 1)
        MyLogger.info(
            f"[Inputstream]: Multiple input_stream_tensor shape: {input_stream_tensor.shape}"
        )

    # Split input stream
    split_input_num = cfg.GLOBAL_CONFIG["split_input"]
    if split_input_num:
        input_stream_tensor = split_input(input_stream_tensor, split_input_num)
        MyLogger.info(
            f"[Inputstream]: Split input_stream_tensor shape: {input_stream_tensor.shape}"
        )

    # Transpose input stream to bitstream
    print("Transpose")
    basic_stream_tensor = transpose_bytestream_to_bitstream(input_stream_tensor)
    basic_stream_tensor = basic_stream_tensor.cuda()
    print("basic_stream_tensor shape:", basic_stream_tensor.shape)
    # Shape meaning: (split_input_num, multi_input, 8, bitstream_size)

    if is_xml:
        print("XML parsing")
        run_xml(input_path, input_stream_tensor, basic_stream_tensor)
    elif regex_from_file:
        # List of regex from regex file
        regex_list = select_regex_from_file(
            regex,
            regex_num=cfg.GLOBAL_CONFIG["regex_num"],
            random_select=False,
        )
        regex_group_list = group_regex_in_list(
            regex_list,
            regex_group_number=cfg.GLOBAL_CONFIG["regex_group_number"],
        )
        run_bitgen_group_list(
            regex_group_list, input_path, input_stream_tensor, basic_stream_tensor
        )
    else:
        # Regex string
        print("Regex string")
        run_bitgen_str(
            regex,
            input_path,
            input_stream_tensor,
            basic_stream_tensor,
        )


def main() -> None:
    args_parser = argparse.ArgumentParser(
        description="Benchmarking automata-compiler",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    args_parser.add_argument(
        "--backend",
        default="cuda",
        type=str,
        choices=["cuda", "torch"],
        help="Backend.",
    )

    # Execution config
    args_parser.add_argument(
        "--warmup_iters",
        default=4,
        type=int,
        help="Number of warmup iterations.",
    )
    args_parser.add_argument(
        "--exec_iters",
        default=8,
        type=int,
        help="Number of execution iterations.",
    )
    args_parser.add_argument(
        "--dry_run",
        default=0,
        type=int,
        help="Dry run. Only compile the regex.",
    )
    args_parser.add_argument(
        "--only_output_groupings",
        default=False,
        type=bool,
        help="Even more dry run. Only group the regexes together"
    )
        

    # Regex config
    args_group = args_parser.add_mutually_exclusive_group(required=True)
    args_group.add_argument("-e", "--regex", default="", type=str, help="Regex string.")
    args_group.add_argument(
        "-f", "--regex_file", default="", type=str, help="Regex file path."
    )
    args_group.add_argument(
        "--xml",
        default=False,
        action="store_true",
        help="xml parsing",
    )
    args_parser.add_argument(
        "--regex_num_from_file",
        default=-1,
        type=int,
        help="Number of regexes. Only used for regex file.",
    )
    args_parser.add_argument(
        "--regex_group_number",
        default=1,
        type=int,
        help="Number of regex groups.",
    )
    args_parser.add_argument(
        "--regex_group_serial",
        default=0,
        type=int,
        help="Run regex group in serial. (for bug)",
    )
    args_parser.add_argument(
        "--balance_regex_groups",
        default="",
        type=str,
        help="Balance regex groups: '' (ascending length), 'lpt' (descending length), or 'k-means'",
    )
    args_parser.add_argument(
        "--sort-groups-by-cost",
        action="store_true",
        default=False,
        help="Order KernelGenerated blockIdx.x dispatch heaviest-first using static IR cost",
    )
    args_parser.add_argument(
        "--input-chunks",
        default=1,
        type=int,
        help="Split input uniformly into K chunks per regex group along blockIdx.z",
    )
    args_parser.add_argument(
        "--input-chunk-halo",
        default=0,
        type=int,
        help="Lookback halo in 32-bit words (32 chars/word) before each chunk start when --input-chunks > 1",
    )

    # Input config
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
        default=-1,
        type=int,
        help="Limit the input size in bytes.",
    )
    args_parser.add_argument(
        "--repeat-input",
        default=1,
        type=int,
        help="Repeat the input stream.",
    )
    args_parser.add_argument(
        "--multi-input",
        default=1,
        type=int,
        help="Number of input streams.",
    )
    args_parser.add_argument(
        "--split-input",
        default=1,
        type=int,
        help="Split the input stream into several parts and launch the kernel multiple times.",
    )

    # Compilation config
    args_parser.add_argument(
        "--parallel_compile_parabix",
        default=1,
        type=int,
        help="Compile parabix in parallel.",
    )
    args_parser.add_argument(
        "--parallel_compile_cuda",
        default=1,
        type=int,
        help="Compile cuda in parallel.",
    )
    args_parser.add_argument(
        "--parallel_compile_cuda_lto",
        default=0,
        type=int,
        help="Enable LTO for cuda parallel compilation.",
    )
    args_parser.add_argument(
        "--pass-cc-advanced",
        default=0,
        type=int,
        help="Enable advanced CC pass.",
    )
    args_parser.add_argument(
        "--pass-cc-advanced-max",
        default=1,
        type=int,
        help="Max number of block to be stored in shared memory in advanced CC pass. 0: no limit with glabal memory",
    )
    args_parser.add_argument(
        "--pass-cc-advanced-merge-cc",
        default=1,
        type=int,
        help="Merge CC in advanced CC pass.",
    )
    args_parser.add_argument(
        "--pass-short-circuit",
        default=0,
        type=int,
        help="Enable short circuit pass.",
    )
    args_parser.add_argument(
        "--pass-short-circuit-start",
        default=2,
        type=int,
        help="Position to start inserting short circuit.",
    )
    args_parser.add_argument(
        "--pass-short-circuit-interval",
        default=2,
        type=int,
        help="Interval to insert short circuit.",
    )
    args_parser.add_argument(
        "--pass-zbs-skipping",
        default="default",
        type=str,
        choices=list(get_args(cfg.zbs_config.__value__)),
        help="Set ZBS check type",
    )
    args_parser.add_argument(
        "--pass-short-circuit-interval-disable",
        default=0,
        type=int,
        help="Interval to insert short circuit.",
    )
    args_parser.add_argument(
        "--pass-short-circuit-syncpoint",
        default=1,
        type=int,
        help="Insert sync point in short circuit pass",
    )
    # args_parser.add_argument(
    #     "--pass-loop-peeling",
    #     default=0,
    #     type=int,
    #     help="Enable loop peeling pass.",
    # )
    args_parser.add_argument(
        "--pass-graph-break",
        default=0,
        choices=[-1, 0, 1, 2],
        type=int,
        help="Insert graph break in insts. -1: dynamic adv offset to fuse while loop, 0: not insert, 1: insert between insts, 2: insert between adv, scanthru, and while.",
    )
    args_parser.add_argument(
        "--pass-print-graph",
        default=0,
        type=int,
        help="Print graph.",
    )
    args_parser.add_argument(
        "--pass-inst-stats",
        default=0,
        type=int,
        help="Print inst stats.",
    )
    args_parser.add_argument(
        "--pass-inst-stats-dyn",
        default=0,
        type=int,
        help="Print inst stats.",
    )

    args_parser.add_argument(
        "--cuda-register-num",
        default=128,
        type=int,
        help="Number of registers per thread.",
    )
    
    args_parser.add_argument(
        "--cuda_block_size",
        default=512,
        type=int,
        help="Number of threads per block.",
    )

    args_parser.add_argument(
        "--cuda_register_usage_level",
        default=False,
        action='store_true',
        help="Enable more aggressive register usage optimisations"
    )

    args_parser.add_argument(
        "--funnelshift-r",
        default=False,
        action='store_true',
        help="Use __funnelshift_r for get_value_with_bit_offset_right"
    )

    args_parser.add_argument(
        "--shfl-sync-advance",
        default=False,
        action='store_true',
        help="Use warp shuffle + double-buffered 1-bit cross-warp carry for BSAdvanceRight(..., 1)"
    )

    args_parser.add_argument(
        "--warp-halo-advance",
        default=False,
        action='store_true',
        help="Use barrier-free overlapping warps with __shfl_up_sync for eligible fixed-length kernels (max depth < 32)"
    )

    args_parser.add_argument(
        "--prefetch-basis",
        default=False,
        action='store_true',
        help="Software-pipeline basis/tmp_streams global loads one iteration ahead inside warp-halo loops"
    )

    args_parser.add_argument(
        "--matchstar",
        default=False,
        action='store_true',
        help="Use matchstar instead of a bit program"
    )

    args_parser.add_argument(
        "--pass-remat-bitwise",
        default=False,
        action='store_true',
        help="Rematerialize pure-bitwise intermediates once per segment across advance/sync boundaries"
    )

    
    # Debug config
    args_parser.add_argument(
        "-c", "--check", default=0, type=int, help="Validate the result."
    )
    args_parser.add_argument(
        "-r",
        "--reuse_cache",
        default=False,
        action="store_true",
        help="Reuse cached code.",
    )
    args_parser.add_argument(
        "--scanto-impl",
        default="bitwise_inline",
        choices=["iter", "bitwise", "bitwise_inline"],
        help="CUDA implementation for ScanTo/AdvanceThenScanTo (default: bitwise_inline).",
    )
    args_parser.add_argument(
        "--no-pablo-cache",
        default=False,
        action="store_true",
        help="Disable caching of icgrep pcre2pablo/pcrefile2pablo output.",
    )

    # Torch
    args_parser.add_argument(
        "--torch-compile",
        default=0,
        type=int,
        help="Compile regex with pytorch.",
    )

    args = args_parser.parse_args()

    # Execution config
    cfg.GLOBAL_CONFIG["warmup_iters"] = args.warmup_iters
    cfg.GLOBAL_CONFIG["exec_iters"] = args.exec_iters
    cfg.GLOBAL_CONFIG["dry_run"] = bool(args.dry_run)
    cfg.GLOBAL_CONFIG["only_output_groupings"] = args.only_output_groupings

    # Regex config
    cfg.GLOBAL_CONFIG["regex_num"] = args.regex_num_from_file
    cfg.GLOBAL_CONFIG["regex_group_number"] = args.regex_group_number
    cfg.GLOBAL_CONFIG["regex_group_serial"] = args.regex_group_serial
    cfg.GLOBAL_CONFIG["balance_regex_groups"] = args.balance_regex_groups
    cfg.GLOBAL_CONFIG["sort_groups_by_cost"] = args.sort_groups_by_cost
    cfg.GLOBAL_CONFIG["input_chunks"] = max(1, int(args.input_chunks))
    cfg.GLOBAL_CONFIG["input_chunk_halo"] = max(0, int(args.input_chunk_halo))
    cfg.GLOBAL_CONFIG["scanto_impl"] = args.scanto_impl

    # Input config
    cfg.GLOBAL_CONFIG["input_size"] = args.input_size
    cfg.GLOBAL_CONFIG["repeat_input"] = args.repeat_input
    cfg.GLOBAL_CONFIG["multi_input"] = args.multi_input
    cfg.GLOBAL_CONFIG["split_input"] = args.split_input

    #  Compilation config
    cfg.GLOBAL_CONFIG["pass_cc_advanced"] = args.pass_cc_advanced
    cfg.GLOBAL_CONFIG["pass_cc_advanced_max"] = args.pass_cc_advanced_max
    cfg.GLOBAL_CONFIG["pass_cc_advanced_merge_cc"] = args.pass_cc_advanced_merge_cc
    cfg.GLOBAL_CONFIG["pass_short_circuit"] = args.pass_short_circuit
    cfg.GLOBAL_CONFIG["pass_short_circuit_start"] = args.pass_short_circuit_start
    cfg.GLOBAL_CONFIG["pass_short_circuit_interval"] = args.pass_short_circuit_interval
    cfg.GLOBAL_CONFIG["pass_short_circuit_interval_disable"] = args.pass_short_circuit_interval_disable
    cfg.GLOBAL_CONFIG["pass_short_circuit_syncpoint"] = args.pass_short_circuit_syncpoint
    # cfg.GLOBAL_CONFIG["pass_loop_peeling", args.pass_loop_peeling)
    cfg.GLOBAL_CONFIG["pass_graph_break"] = args.pass_graph_break
    cfg.GLOBAL_CONFIG["pass_print_graph"] = args.pass_print_graph
    cfg.GLOBAL_CONFIG["pass_inst_stats"] = args.pass_inst_stats
    cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"] = args.pass_inst_stats_dyn
    cfg.GLOBAL_CONFIG["parallel_compile_parabix"] = args.parallel_compile_parabix
    cfg.GLOBAL_CONFIG["parallel_compile_cuda"] = args.parallel_compile_cuda
    cfg.GLOBAL_CONFIG["parallel_compile_cuda_lto"] = args.parallel_compile_cuda_lto
    cfg.GLOBAL_CONFIG["pass_zbs_skipping"] = args.pass_zbs_skipping
    cfg.GLOBAL_CONFIG["funnelshift_r"] = args.funnelshift_r
    cfg.GLOBAL_CONFIG["shfl_sync_advance"] = args.shfl_sync_advance
    cfg.GLOBAL_CONFIG["warp_halo_advance"] = args.warp_halo_advance
    cfg.GLOBAL_CONFIG["prefetch_basis"] = args.prefetch_basis
    cfg.GLOBAL_CONFIG["matchstar"] = args.matchstar
    cfg.GLOBAL_CONFIG["pass_remat_bitwise"] = args.pass_remat_bitwise

    cfg.GLOBAL_CONFIG["backend"] = args.backend

    # Backend config: CUDA
    cfg.GLOBAL_CONFIG["block_size"] = args.cuda_block_size, 1, 1
    cfg.GLOBAL_CONFIG["grid_size"] = args.cuda_register_num, args.multi_input, 1
    cfg.GLOBAL_CONFIG["cuda_register_num"] = args.cuda_register_num

    # Backend config: Torch
    cfg.GLOBAL_CONFIG["torch_compile"] = args.torch_compile
    cfg.GLOBAL_CONFIG["debug_torch"] = 0

    # Debug config
    # cfg.GLOBAL_CONFIG["profile", True)
    # cfg.GLOBAL_CONFIG["print_bitstream", True)
    # cfg.GLOBAL_CONFIG["print_bit_start", 0)
    # cfg.GLOBAL_CONFIG["print_zeros", True)
    cfg.GLOBAL_CONFIG["validation"] = args.check
    cfg.GLOBAL_CONFIG["use_cached_code"] = args.reuse_cache
    cfg.GLOBAL_CONFIG["use_pablo_cache"] = not args.no_pablo_cache
    # cfg.GLOBAL_CONFIG["cached_code_dir", ".cache_bitgen")

    print(cfg.GLOBAL_CONFIG)

    regex = args.regex if args.regex else args.regex_file
    input_file = args.input_file
    run_bitgen(input_file, regex, regex_from_file=bool(args.regex_file), is_xml = args.xml)


if __name__ == "__main__":
    try:
        global_timer.reset_timings()
        main()
    finally:
        global_timer.display_timings()
        result_path = os.path.join(os.environ["BITGEN_ROOT"], "raw_results/ac")
        global_timer.save_to_file(result_path)
        global_timer.reset_timings()
        if hasattr(global_timer, "inst_result"):
            df = pd.DataFrame(global_timer.inst_result.items(), columns=["inst", "count"])
            print(df)
