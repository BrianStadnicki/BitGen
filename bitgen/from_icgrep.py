import json
from typing import Any, Callable, Sequence

from .bitparser import BitstreamParser
from .codegen import create_generator
from .bitstream import Bitstream
from .inst import BsInst, VarNameMap
from .passes import (
    PassManager,
    ascii_advscanto_pass,
    cc_advance_pass,
    graph_break_pass,
    inst_stats_pass,
    print_computation_graph_pass,
    remat_bitwise_pass,
    remove_alias_pass,
    short_circuit_pass,
)
from . import config as cfg
from .tool.pcre2pablo import (
    get_pablo_cache_stats,
    pcre2pablo,
    pcrefile2pablo,
    reset_pablo_cache_stats,
    run_icgrep,
    run_icgrep_from_file,
)
from .tool import global_timer
from .log import MyLogger, update_run_meta

import argparse
from colorama import Fore, Style
import hashlib
import multiprocessing
import os
from pathlib import Path
import re
import importlib
import sys
import time
import torch
from datetime import datetime
from tqdm import tqdm
import concurrent.futures
import shutil


def load_input_stream(input_path: str) -> bytes:
    with open(input_path, "rb") as f:
        input_stream = f.read()
        return input_stream


def get_icgrep_time(output: str) -> float:
    match = re.search(r"Time:\s*([\d.]+)\s*ms", output)
    if match:
        time_str = match.group(1)
    else:
        raise Exception("Failed to get icgrep time.")
    return float(time_str)


def get_icgrep_count(output: str) -> int:
    match = re.search(r"match_count\s*:\s*(\d+)", output)
    if match:
        return int(match.group(1))
    stripped = output.strip()
    if stripped.isdigit():
        return int(stripped)
    lines = [line.strip() for line in stripped.splitlines() if line.strip().isdigit()]
    if lines:
        return int(lines[-1])
    raise Exception(f"Failed to get icgrep count.\noutput: {output}")


def get_throughput(output: str) -> str:
    match = re.search(r"Throughput:\s*([\d.]+)\s*MB/s", output)
    if match:
        throughput = match.group(1)
    else:
        raise Exception("Failed to get throughput.")
    return throughput



_META_CONFIG_KEYS = (
    "backend",
    "input_size",
    "repeat_input",
    "multi_input",
    "split_input",
    "regex_num_from_file",
    "regex_group_number",
    "parallel_compile_parabix",
    "parallel_compile_cuda",
    "parallel_compile_cuda_lto",
    "cuda_block_size",
    "cuda_register_num",
    "cuda_register_usage_level",
    "pass_graph_break",
    "pass_cc_advanced",
    "pass_cc_advanced_max",
    "pass_short_circuit",
    "pass_short_circuit_start",
    "pass_short_circuit_interval",
    "pass_short_circuit_syncpoint",
    "pass_zbs_skipping",
    "pass_remat_bitwise",
    "funnelshift_r",
    "prefetch_basis",
    "matchstar",
    "warmup_iters",
    "exec_iters",
    "balance_regex_groups",
)


def _current_code_dir() -> str | None:
    rel = cfg.GLOBAL_CONFIG.get("__cached_module_path")
    if not rel:
        return None
    return os.path.join(os.getcwd(), str(rel))


def _config_snapshot() -> dict[str, Any]:
    return {k: cfg.GLOBAL_CONFIG.get(k) for k in _META_CONFIG_KEYS if k in cfg.GLOBAL_CONFIG}


def _preview_regex_group(group: Any, limit: int = 96) -> str:
    if isinstance(group, list):
        text = f"({len(group)} regexes) " + " | ".join(str(r) for r in group[:3])
    else:
        text = str(group)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _record_validation_result(
    regex: str | list[list[str]],
    bs_count: int,
    ref_count: int,
    bs_array: Sequence[int],
    ref_array: Sequence[int],
    cached: bool,
) -> None:
    passed = bs_count == ref_count
    mismatches: list[dict[str, Any]] = []
    if not passed:
        for nz_id, nz in enumerate(bs_array):
            expected = ref_array[nz_id] if nz_id < len(ref_array) else -1
            if nz != expected:
                preview = _preview_regex_group(regex[nz_id] if isinstance(regex, list) and nz_id < len(regex) else regex)
                mismatches.append(
                    {
                        "id": nz_id,
                        "bs_count": int(nz),
                        "icgrep_count": int(expected),
                        "delta": int(nz - expected),
                        "preview": preview,
                    }
                )
        MyLogger.stage(
            "validation",
            f"FAILED bs={bs_count} ref={ref_count} delta={bs_count - ref_count:+d} "
            f"mismatched_groups={len(mismatches)}",
            level="ERROR",
        )
        for m in mismatches[:10]:
            MyLogger.error(
                f"  group[{m['id']}]: bs={m['bs_count']} ref={m['icgrep_count']} "
                f"delta={m['delta']:+d} :: {m['preview']}"
            )
    else:
        tag = " (cached)" if cached else ""
        MyLogger.stage("validation", f"PASSED count={bs_count}{tag}")

    code_dir = _current_code_dir()
    if code_dir is not None:
        update_run_meta(
            code_dir,
            {
                "validation": {
                    "passed": passed,
                    "bs_count": int(bs_count),
                    "icgrep_count": int(ref_count),
                    "cached": cached,
                    "mismatches": mismatches[:20],
                }
            },
        )


def validation(
    regex: str | list[list[str]],
    input_path: str,
    result: Bitstream,
    as_one_group: bool = False,
) -> bool:

    def validation_with_icgrep(
        regex_arg: str, input_path_arg: str, regex_from_file: bool = False
    ) -> int:
        runner = run_icgrep_from_file if regex_from_file else run_icgrep
        icgrep_output = runner(
            regex_arg,
            input_path_arg,
            repeat=cfg.GLOBAL_CONFIG["repeat_input"],
            input_size=cfg.GLOBAL_CONFIG["input_size"],
        )
        if icgrep_output.returncode < 0:
            MyLogger.warning(
                f"icgrep crashed with signal {-icgrep_output.returncode}, retrying once..."
            )
            icgrep_output = runner(
                regex_arg,
                input_path_arg,
                repeat=cfg.GLOBAL_CONFIG["repeat_input"],
                input_size=cfg.GLOBAL_CONFIG["input_size"],
            )
        icgrep_count = get_icgrep_count(icgrep_output.stdout)
        return icgrep_count

    multi_input = cfg.GLOBAL_CONFIG["multi_input"]
    repeat_input = cfg.GLOBAL_CONFIG["repeat_input"]
    input_size = cfg.GLOBAL_CONFIG["input_size"]

    cache_file: Path | None = None
    if not os.environ.get("BITGEN_NO_ICGREP_CACHE"):
        input_stat = os.stat(input_path)
        key_payload = json.dumps(
            {
                "regex": regex,
                "input_path": os.path.abspath(input_path),
                "input_size": input_size,
                "input_mtime_ns": input_stat.st_mtime_ns,
                "input_file_size": input_stat.st_size,
                "repeat_input": repeat_input,
                "multi_input": multi_input,
                "as_one_group": as_one_group,
            },
            sort_keys=True,
        ).encode("utf-8")
        cache_key = hashlib.sha256(key_payload).hexdigest()
        cache_dir = Path(".cache_bitgen") / "icgrep_counts"
        cache_file = cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            validation_count = cached["validation_count"]
            validation_array = cached["validation_array"]
            global_timer.append_data("run_regex", "ref_count", validation_count)
            bs_count = result.get_count()
            bs_array = result.get_count_array()
            if validation_count != bs_count:
                print(
                    f"{Fore.RED}Validation Failed: bs_count: {bs_count}, icgrep_count: {validation_count}{Style.RESET_ALL}"
                )
                print(validation_array)
                for nz_id, nz in enumerate(bs_array):
                    if nz != validation_array[nz_id]:
                        print(f"Count array {nz_id}: {nz} Expected: {validation_array[nz_id]}")
                        print(f"    {regex[nz_id]}") # pyright: ignore[reportPossiblyUnboundVariable]
                _record_validation_result(regex, bs_count, validation_count, bs_array, validation_array, cached=True)
                return False
            print(f"Validation Passed: count {bs_count} (cached)")
            _record_validation_result(regex, bs_count, validation_count, bs_array, validation_array, cached=True)
            return True

    validation_count = 0
    validation_array: list[int] = []

    if isinstance(regex, list):
        # Regex group list
        if as_one_group:
            flattened_regex = [r for regex_group in regex for r in regex_group]
            regex_file_path = "/tmp/regex_group.txt"
            with open(regex_file_path, "w") as f:
                f.write("\n".join(flattened_regex))
            for _ in range(multi_input):
                matches = validation_with_icgrep(
                    regex_file_path, input_path, regex_from_file=True
                )
                validation_count += matches
                validation_array.append(matches)
        else:
            for _ in range(multi_input):
                for regex_group in regex:
                    regex_file_path = "/tmp/regex_group.txt"
                    with open(regex_file_path, "w") as f:
                        f.write("\n".join(regex_group))
                    matches = validation_with_icgrep(
                        regex_file_path, input_path, regex_from_file=True
                    )
                    validation_count += matches
                    validation_array.append(matches)
    else:
        # Regex string
        for _ in range(multi_input):
            matches = validation_with_icgrep(
                regex, input_path, regex_from_file=False
            )
            validation_count += matches
            validation_array.append(matches)

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "validation_count": validation_count,
                    "validation_array": validation_array,
                }
            ),
            encoding="utf-8",
        )

    global_timer.append_data("run_regex", "ref_count", validation_count)
    bs_count = result.get_count()
    bs_array = result.get_count_array()
    if validation_count != bs_count:
        print(
            f"{Fore.RED}Validation Failed: bs_count: {bs_count}, icgrep_count: {validation_count}{Style.RESET_ALL}"
        )
        print(validation_array)
        for nz_id, nz in enumerate(bs_array):
            if nz != validation_array[nz_id]:
                print(f"Count array {nz_id}: {nz} Expected: {validation_array[nz_id]}")
                print(f"    {regex[nz_id]}") # pyright: ignore[reportPossiblyUnboundVariable]
        _record_validation_result(regex, bs_count, validation_count, bs_array, validation_array, cached=False)
        return False
    else:
        print(f"Validation Passed: count {bs_count}")
        _record_validation_result(regex, bs_count, validation_count, bs_array, validation_array, cached=False)
        return True


def run_passes(insts: list[BsInst], var_name_map: VarNameMap) -> list[BsInst]:
    pm = PassManager()
    pm.add_pass(
        print_computation_graph_pass(save_path="computation_graph_0.pdf"),
        enabled=bool(cfg.GLOBAL_CONFIG["pass_print_graph"]),
    )
    pm.add_pass(
        cc_advance_pass(),
        enabled=bool(cfg.GLOBAL_CONFIG["pass_cc_advanced"]),
    )
    pm.add_pass(
        remove_alias_pass(),
        enabled=True,
    )
    pm.add_pass(
        ascii_advscanto_pass(),
        enabled=True,
    )
    pm.add_pass(
        remat_bitwise_pass(),
        enabled=bool(cfg.GLOBAL_CONFIG["pass_remat_bitwise"]),
    )
    pm.add_pass(
        print_computation_graph_pass(save_path="computation_graph_1.pdf"),
        enabled=bool(cfg.GLOBAL_CONFIG["pass_print_graph"]),
    )
    pm.add_pass(
        short_circuit_pass(profile=False),
        enabled=bool(cfg.GLOBAL_CONFIG["pass_short_circuit"]),
    )
    if cfg.GLOBAL_CONFIG["backend"] == "cuda":
        pm.add_pass(
            graph_break_pass(graph_break_type=cfg.GLOBAL_CONFIG["pass_graph_break"]),
            enabled=True,
        )
    pm.add_pass(
        inst_stats_pass(),
        enabled=bool(cfg.GLOBAL_CONFIG["pass_inst_stats"]),
    )

    # pm.print_passes()
    insts, var_name_map = pm.run(insts, var_name_map)
    return insts


def init_kernel(
    regex_func_num: int,
    kernel_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, Any, Callable[..., Any], torch.Tensor | None]:
    def get_attr(func_name: str, module: Any) -> Any:
        attr_list = func_name.split(".")
        curr: Any = module
        for attr in attr_list:
            curr = getattr(curr, attr)
            if curr is None:
                raise Exception(f"Attribute {attr} not found in {func_name}")
        return curr

    module_path = os.path.dirname(kernel_path)
    module_path = os.path.dirname(module_path)
    sys.path.insert(0, module_path)
    if "kernels" in sys.modules:
        del sys.modules["kernels"]
    kernels = importlib.import_module("kernels")
    importlib.reload(kernels)
    kernel_name = os.path.basename(kernel_path).split(".")[0]
    importlib.reload(get_attr(kernel_name, kernels))
    print(f"Inited kernel: {kernel_name}")
    kernel_init_func_name = f"{kernel_name}.init_kernel"
    kernel_init_func: Callable[
        [int, torch.Tensor, torch.Tensor | None, cfg.Config],
        tuple[torch.Tensor | None, torch.Tensor | None, Any, Callable[..., Any], torch.Tensor | None],
    ] = get_attr(kernel_init_func_name, kernels)

    result, tmp_streams, kernel_handle, kernel, dyn_stats = kernel_init_func(
        regex_func_num, input_stream_tensor, basic_stream_tensor, cfg.GLOBAL_CONFIG
    )
    return result, tmp_streams, kernel_handle, kernel, dyn_stats


def create_symbolic_link_to_code() -> None:
    symlink_name = "generated_code"
    if os.path.islink(symlink_name):
        os.unlink(symlink_name)
    elif os.path.exists(symlink_name):
        raise FileExistsError(
            f"Cannot create symbolic link because '{symlink_name}' is a regular file or directory."
        )
    __cached_module_path = cfg.GLOBAL_CONFIG["__cached_module_path"]
    os.symlink(__cached_module_path, symlink_name)


def run_kernels(
    kernels: Sequence[Callable[[torch.Tensor | None, torch.Tensor], Any]],
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
    results: Sequence[torch.Tensor] | None = None,
    cuda_streams: Sequence[torch.cuda.Stream] | None = None,
) -> None:
    assert results is not None
    assert cuda_streams is not None
    with torch.no_grad():
        for idx in range(len(kernels)):
            with torch.cuda.stream(cuda_streams[idx]):
                kernels[idx](basic_stream_tensor, results[idx])


def pablo2kernel(
    pablo_regex: str,
    pablo_path: str,
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
) -> str:
    # Parse Pablo to instruction
    parser = BitstreamParser()
    insts = parser.parse_file(pablo_path)
    insts = run_passes(insts, parser.var_name_map)

    # Generate kernel code from instruction
    backend_type = cfg.GLOBAL_CONFIG["backend"]
    print(f"Backend: {backend_type}")
    Gen = create_generator(backend_type)
    gen = Gen([insts], [parser.var_name_map], regex_list=[[pablo_regex]])
    kernel_path = gen.lower(input_path=input_path)
    gen.close()

    # For debug, create symbolic link to the cache file
    create_symbolic_link_to_code()
    return kernel_path


def _compile_pablo_worker(
    pablo_id: int,
    pablo_path: str,
    pablo_regex: list[str] | None,
    global_config: cfg.Config,
) -> tuple[list[BsInst], VarNameMap]:
    """Compile a single Pablo file to IR instructions and run optimization passes."""
    cfg.GLOBAL_CONFIG.update(global_config)
    try:
        MyLogger.debug(f"[Compilation] Parse Pablo {pablo_id}: {pablo_path}")
        parser = BitstreamParser()
        insts = parser.parse_file(pablo_path)
        insts = run_passes(insts, parser.var_name_map)
    except Exception as e:
        MyLogger.error(f"Failed to parse Pablo: {pablo_id}: {pablo_path}")
        MyLogger.error(f"Regex: {pablo_regex}")
        raise e
    return insts, parser.var_name_map


def pablo_list2kernel(
    pablo_regexes: list[list[str] | None],
    pablo_paths: list[str | None],
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
) -> str:
    # pablo to IR
    t_parse_start = time.time()
    insts_list: list[list[BsInst]] = [[] for _ in range(len(pablo_paths))]
    var_name_map_list: list[VarNameMap] = [{} for _ in range(len(pablo_paths))]
    parallel_pablo2kernel = bool(cfg.GLOBAL_CONFIG.get("parallel_compile_parabix", 1))
    if not cfg.GLOBAL_CONFIG["use_cached_code"]:
        if parallel_pablo2kernel:
            with concurrent.futures.ProcessPoolExecutor(
                mp_context=multiprocessing.get_context("spawn")
            ) as executor:
                futures = {
                    executor.submit(
                        _compile_pablo_worker,
                        pablo_id,
                        pablo_path,
                        pablo_regexes[pablo_id],
                        cfg.GLOBAL_CONFIG,
                    ): pablo_id
                    for pablo_id, pablo_path in enumerate(pablo_paths)
                    if pablo_path is not None
                }
                for future in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc="Compiling",
                ):
                    pablo_id = futures[future]
                    insts_res, var_map_res = future.result()
                    insts_list[pablo_id] = insts_res
                    var_name_map_list[pablo_id] = var_map_res
        else:
            insts_list = []
            var_name_map_list = []
            for pablo_id, pablo_path in tqdm(
                enumerate(pablo_paths),
                total=len(pablo_paths),
                desc="Compiling",
            ):
                assert pablo_path is not None
                result = _compile_pablo_worker(
                    pablo_id, pablo_path, pablo_regexes[pablo_id], cfg.GLOBAL_CONFIG
                )
                insts_list.append(result[0])
                var_name_map_list.append(result[1])

    parse_passes_s = time.time() - t_parse_start
    MyLogger.stage("parse+passes", f"completed in {parse_passes_s:.2f}s ({len(pablo_paths)} groups)")

    # Lower IR to kernel code
    t_codegen_start = time.time()
    backend_type = cfg.GLOBAL_CONFIG["backend"]
    print(f"Backend: {backend_type}")
    Gen = create_generator(backend_type)
    regex_groups: list[list[str]] = [rg for rg in pablo_regexes if rg is not None]
    gen = Gen(
        insts_list,
        var_name_map_list,
        regex_list=regex_groups if regex_groups else None,
    )
    create_symbolic_link_to_code()
    kernel_path = gen.lower(input_path=input_path)
    codegen_s = time.time() - t_codegen_start
    MyLogger.stage("codegen", f"backend={backend_type} completed in {codegen_s:.2f}s")
    code_dir = _current_code_dir()
    if code_dir is not None:
        update_run_meta(
            code_dir,
            {
                "timings": {
                    "parse_passes_s": round(parse_passes_s, 4),
                    "codegen_s": round(codegen_s, 4),
                },
                "kernel": {
                    "tmp_streams_num": int(getattr(gen, "tmp_streams_num", 0)),
                    "uses_utf8_index": bool(getattr(gen, "uses_utf8_index", False)),
                },
            },
        )
    return kernel_path


def init_cached_path() -> None:
    # Same cached path in one run
    # e.g. .cache_bitgen/bitgen_code_2021_0713_123456
    if cfg.GLOBAL_CONFIG["__cached_path"] == "":
        if cfg.GLOBAL_CONFIG["use_cached_code"]:
            # select last one
            cached_dirs = os.listdir(
                os.path.join(cfg.GLOBAL_CONFIG["cache_dir"])
            )
            cached_name = sorted(cached_dirs)[-1]
        else:
            format_date = datetime.now().strftime("%Y_%m%d_%H%M%S")
            cached_name = f"bitgen_code_{format_date}"
        __cached_path = os.path.join(
            cfg.GLOBAL_CONFIG["cache_dir"], cached_name
        )
        cfg.GLOBAL_CONFIG["__cached_path"] = __cached_path


def init_cached_module_path() -> None:
    # Different cached module path for different regex in one run
    # e.g. .cache_bitgen/bitgen_code_2021_0713_123456/code, .cache_bitgen/bitgen_code_2021_0713_123456/code_1
    __cached_path = cfg.GLOBAL_CONFIG["__cached_path"]
    __cached_module_path = os.path.join(__cached_path, "code")
    if cfg.GLOBAL_CONFIG["use_cached_code"]:
        assert os.path.exists(os.path.join(os.getcwd(), __cached_module_path))
    else:
        if os.path.exists(os.path.join(os.getcwd(), __cached_module_path)):
            i = 1
            while os.path.exists(
                os.path.join(os.getcwd(), f"{__cached_module_path}_{i}")
            ):
                i += 1
            __cached_module_path = f"{__cached_module_path}_{i}"
    cfg.GLOBAL_CONFIG["__cached_module_path"] = __cached_module_path


def compile_regex(
    regex_str: str,
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
) -> str:
    # Code will generate in $cache_dir/$__cached_path/$__cached_module_path/kernels/
    # for example: .cache_bitgen/bitgen_code_2021_0713_123456/code/kernels_1/kernel_0.py
    init_cached_path()
    init_cached_module_path()

    # Compile regex
    print("pcre2pablo")
    pablo_path = pcre2pablo(regex_str, "/tmp/code.pablo")
    print("pablo2kernel")
    kernel_path = pablo2kernel(
        regex_str,
        pablo_path,
        input_path,
        input_stream_tensor,
        basic_stream_tensor,
    )

    # Cache pablo file
    cache_pablo_path = os.path.join(
        os.getcwd(), cfg.GLOBAL_CONFIG["__cached_module_path"]
    )
    os.makedirs(
        cache_pablo_path,
        exist_ok=True,
    )
    shutil.copy(
        pablo_path,
        os.path.join(cache_pablo_path, os.path.basename(pablo_path), "kernels/pablo"),
    )

    print(f"Kernel path: {kernel_path}")
    return kernel_path


def compile_xml(
    regex_str: str,
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
) -> str:
    init_cached_path()
    init_cached_module_path()

    # Compile regex
    print("pcre2pablo")
    pablo_path = os.path.join(os.path.dirname(__file__), "bitparser/xml_lexical_parsing.pablo")
    print("pablo2kernel")
    kernel_path = pablo2kernel(
        "xml_parser",
        pablo_path,
        input_path,
        input_stream_tensor,
        basic_stream_tensor,
    )

    # Cache pablo file
    cache_pablo_path = os.path.join(
        os.getcwd(), cfg.GLOBAL_CONFIG["__cached_module_path"]
    )
    os.makedirs(
        cache_pablo_path,
        exist_ok=True,
    )
    shutil.copy(
        pablo_path,
        os.path.join(cache_pablo_path, os.path.basename(pablo_path)),
    )

    print(f"Kernel path: {kernel_path}")
    return kernel_path


def compile_regex_group(regex_group_id: int, regex_group: list[str]) -> str | None:
    # MyLogger.debug(f"Compile regex group: {regex_group_id}")
    pablo_path = f"/tmp/code_{regex_group_id}.pablo"
    regex_group_file = f"/tmp/regex_group_{regex_group_id}.txt"

    # Write the regex group to a file
    with open(regex_group_file, "w") as f:
        f.write("\n".join(regex_group))

    # Call pcrefile2pablo for this regex group
    if os.path.exists(pablo_path):
        os.remove(pablo_path)
    output = pcrefile2pablo(regex_group_file, pablo_path)
    if (output.returncode != 0 and output.returncode != 1) or not os.path.exists(pablo_path):
        MyLogger.warning(
            f"Failed to compile regex group {regex_group_id} (rc={output.returncode}). stdout\n: {output.stdout}\n  stderr\n: {output.stderr}"
        )
        return None
    return pablo_path


def compile_regex_group_list(
    regex_group_list: list[list[str]],
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
) -> str | None:
    # Code will generate in $cache_dir/$__cached_path/$__cached_module_path/kernels/
    # for example: .cache_bitgen/bitgen_code_2021_0713_123456/code/kernels_1/kernel_0.py
    init_cached_path()
    init_cached_module_path()

    os.makedirs(
        os.path.join(os.getcwd(), cfg.GLOBAL_CONFIG["__cached_module_path"]),
        exist_ok=True,
    )
    regex_file = os.path.join(
        os.getcwd(), cfg.GLOBAL_CONFIG["__cached_module_path"], "regex_groups.json"
    )
    with open(regex_file, "w", encoding="utf-8") as f:
        json.dump(regex_group_list, f, ensure_ascii=False, indent=4)

    if cfg.GLOBAL_CONFIG["only_output_groupings"] is True:
        return None

    #  Compile regex group list
    pablo_paths: list[str | None] = [None] * len(regex_group_list)
    pablo_regexes: list[list[str] | None] = [None] * len(regex_group_list)
    print("pcrefile2pablo")

    t_pablo_start = time.time()
    parallel = cfg.GLOBAL_CONFIG["parallel_compile_parabix"]
    if not cfg.GLOBAL_CONFIG["use_cached_code"]:
        reset_pablo_cache_stats()
        if parallel:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                # Submit tasks to the executor
                futures = {
                    executor.submit(
                        compile_regex_group, regex_group_id, regex_group
                    ): regex_group_id
                    for regex_group_id, regex_group in enumerate(regex_group_list)
                }
                for future in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc="Compiling",
                ):
                    regex_group_id = futures[future]
                    result = future.result()
                    if result:
                        pablo_paths[regex_group_id] = result
                        pablo_regexes[regex_group_id] = regex_group_list[regex_group_id]

        else:
            for regex_group_id, regex_group in tqdm(
                enumerate(regex_group_list),
                total=len(regex_group_list),
                desc="Compiling",
            ):
                pablo_path = compile_regex_group(regex_group_id, regex_group)
                if pablo_path:
                    pablo_paths[regex_group_id] = pablo_path
                    pablo_regexes[regex_group_id] = regex_group

        cache_hits, cache_misses = get_pablo_cache_stats()
        MyLogger.info(
            f"[pablo-cache] {cache_hits} hits, {cache_misses} misses."
        )
        MyLogger.info(f"[pcre2pablo] Compiled {len(pablo_paths)} regex groups.")
        if len(pablo_paths) < len(regex_group_list):
            MyLogger.warning(
                f"[pcre2pablo] Summary: Failed to compile {len(regex_group_list) - len(pablo_paths)} regex groups."
            )

    pcre2pablo_s = time.time() - t_pablo_start
    MyLogger.stage("pcre2pablo", f"completed in {pcre2pablo_s:.2f}s ({len(regex_group_list)} groups)")
    code_dir = _current_code_dir()
    if code_dir is not None:
        update_run_meta(
            code_dir,
            {
                "cache_code_dir": code_dir,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "config": _config_snapshot(),
                "input": {
                    "input_path": os.path.abspath(input_path),
                    "regex_group_count": len(regex_group_list),
                    "group_sizes": [len(g) for g in regex_group_list],
                    "group_previews": [_preview_regex_group(g) for g in regex_group_list[:20]],
                },
                "timings": {
                    "pcre2pablo_s": round(pcre2pablo_s, 4),
                },
            },
        )
    print("pablo2kernel")
    kernel_path = pablo_list2kernel(
        pablo_regexes,
        pablo_paths,
        input_path,
        input_stream_tensor,
        basic_stream_tensor,
    )
    if not cfg.GLOBAL_CONFIG["use_cached_code"]:
        # Cache pablo file
        cache_pablo_path = os.path.join(
            os.getcwd(), cfg.GLOBAL_CONFIG["__cached_module_path"], "kernels/pablo"
        )
        os.makedirs(
            cache_pablo_path,
            exist_ok=True,
        )
        for pablo_path in pablo_paths:
            if pablo_path is not None:
                shutil.copy(
                    pablo_path,
                    os.path.join(cache_pablo_path, os.path.basename(pablo_path)),
                )

    print(f"Kernel path: {kernel_path}")
    return kernel_path


def run_regex_kernel(
    kernel_path: str,
    regex: str | list[list[str]],
    input_path: str,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
) -> None:
    # Get kernel
    if isinstance(regex, list):
        regex_func_num = len(regex)
    else:
        regex_func_num = 1
    result, tmp_streams, kernel_handle, kernel, dyn_stats = init_kernel(
        regex_func_num, kernel_path, input_stream_tensor, basic_stream_tensor
    )

    def reset_tensor(
        res: torch.Tensor | None, tmp: torch.Tensor | None
    ) -> None:
        if res is not None:
            res.zero_()
        if tmp is not None:
            tmp.zero_()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Warm up
    warmup_iters = cfg.GLOBAL_CONFIG["warmup_iters"]
    exec_iters = cfg.GLOBAL_CONFIG["exec_iters"]
    print(f"Warm up: {warmup_iters} iters")
    print(f"Run: {exec_iters} iters")
    with torch.no_grad():
        for exe_iter in range(warmup_iters + exec_iters):
            reset_tensor(result, tmp_streams)
            if exe_iter < warmup_iters:
                _ = kernel(basic_stream_tensor)
            else:
                with global_timer.time("run_regex"):
                    _ = kernel(basic_stream_tensor)

    assert basic_stream_tensor is not None
    input_size = (
        basic_stream_tensor.numel() * basic_stream_tensor.element_size() / 1024 / 1024
    )  # MB
    global_timer.append_data("run_regex", "input_size", input_size)
    avg_duration = global_timer.get_value("run_regex", "avg_duration")
    throughput = input_size / avg_duration * 1024  # MB/s
    global_timer.append_data("run_regex", "throughput", throughput)
    code_dir = _current_code_dir()
    if code_dir is not None:
        n_unit_basic = int(basic_stream_tensor.size(-1))
        n_char = int(n_unit_basic * basic_stream_tensor.element_size() * 8)
        kernel_meta: dict[str, Any] = {
            "regex_func_num": int(regex_func_num),
            "tmp_streams_num": int(tmp_streams.size(2)) if tmp_streams is not None and tmp_streams.dim() >= 3 else 0,
        }
        if kernel_handle is not None:
            for attr in ("grid_size", "block_size", "utf8_grid_size", "utf8_block_size"):
                val = getattr(kernel_handle, attr, None)
                if val is not None:
                    kernel_meta[attr] = list(val)
        update_run_meta(
            code_dir,
            {
                "input": {
                    "input_path": os.path.abspath(input_path),
                    "basic_shape": list(basic_stream_tensor.shape),
                    "n_unit_basic": n_unit_basic,
                    "n_char": n_char,
                    "input_mb": round(float(input_size), 4),
                },
                "kernel": kernel_meta,
                "timings": {
                    "run_regex_ms": round(float(avg_duration), 4),
                    "throughput_mb_s": round(float(throughput), 2),
                },
            },
        )
    MyLogger.stage(
        "summary",
        f"run_regex avg={avg_duration:.3f}ms throughput={throughput:.1f}MB/s "
        f"groups={regex_func_num} input={input_size:.2f}MB cache={code_dir or '-'}",
    )
    # Validation
    if cfg.GLOBAL_CONFIG["validation"]:
        print("Validation")
        # Result
        reset_tensor(result, tmp_streams)
        if cfg.GLOBAL_CONFIG["backend"] == "cuda":
            kernel(basic_stream_tensor)
        else:
            result = kernel(basic_stream_tensor)
        assert result is not None
        bs_result = Bitstream(result.cpu().numpy())
        result_count = bs_result.get_count()

        print("{:<32}{}".format("Result_bs: ", bs_result))
        print(f"Count bs: {result_count}")
        
        global_timer.append_data("run_regex", "count", result_count)
        if regex == "xml_parser":
            pass
        else:
            pass_check = validation(regex, input_path, bs_result, as_one_group=False)
            global_timer.append_data("run_regex", "check", pass_check)
    if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
        assert dyn_stats is not None
        iter_num = dyn_stats[..., :1]
        dyn_offset_num = dyn_stats[..., 1:]
        print("iter_num:", iter_num.shape, iter_num.sum().item())
        print("dyn_offset_num:", dyn_offset_num.shape, dyn_offset_num.sum().item())
        global_timer.inst_result["iter_num_total"] = (
            global_timer.inst_result.get("iter_num_total", 0) + iter_num.sum().item()
        )
        global_timer.inst_result["dyn_offset_num_max"] = (
            global_timer.inst_result.get("dyn_offset_num_max", 0)
            + dyn_offset_num.to(torch.float32).max().item()
        )
        global_timer.inst_result["dyn_offset_num_std"] = (
            dyn_offset_num.to(torch.float32).std().item()
        )
        global_timer.inst_result["dyn_offset_num_total"] = (
            global_timer.inst_result.get("dyn_offset_num_total", 0)
            + dyn_stats.sum().item()
        )

        print(dyn_stats.shape)
        print(dyn_stats)
        print(global_timer.inst_result)
    torch.cuda.synchronize()
    result = None
    tmp_streams = None
    torch.cuda.empty_cache()
    if kernel_handle is not None:
        kernel_handle.free()


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Automata compiler")
    arg_parser.add_argument(
        "-r", default=False, action="store_true", help="Use cached code."
    )
    args = arg_parser.parse_args()

    # input_path = "/home/tge/workspace/bitstream-project/datasets/ANMLZoo/Snort/inputs/snort_1MB.input"
    input_path = "/home/tge/workspace/automata-compiler/datasets/small/input/apple.txt"
    input_stream = load_input_stream(input_path)

    # regexes_file = "/home/tge/workspace/bitstream-project/datasets/ANMLZoo/Snort/regex/snort.1chip.filter.regex"
    # run_regex_file(regexes_file, input_path,,input_stream, args.r)

    regex = "apple"
    input_tensor = torch.frombuffer(bytearray(input_stream), dtype=torch.uint8)
    compiled_kernel_path = compile_regex(regex, input_path, input_tensor)
    run_regex_kernel(compiled_kernel_path, regex, input_path, input_tensor)
