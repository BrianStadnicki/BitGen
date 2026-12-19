#!/usr/bin/env python3
"""Unified debugging and profiling CLI for BitGen.

Subcommands:
  cache      List recent .cache_bitgen runs or inspect a run's cmd_err.txt and run_meta.json
  resources  Summarize cubin register/smem/stack/spill usage via cuobjdump
  diff       Diff generated CUDA/Python files between two cache directories
  profile    Relink and replay cached cubins with NVTX + cuProfilerStart/Stop (or run nsys/ncu)
  nsys       Summarize kernel durations and NVTX ranges from .nsys-rep or .sqlite
  ncu        Summarize key metrics from .ncu-rep or raw CSV export
  pablo      Inspect Pablo IR stats/instructions from a regex, regex file, or .pablo file
  bisect     Binary-search failing regex group(s)/patterns against icgrep
"""

from __future__ import annotations

import argparse
import csv
import difflib
import glob
import io
import json
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_ROOT = ROOT / ".cache_bitgen"
GENERATED_LINK = ROOT / "generated_code"

PASS_RE = re.compile(r"Validation Passed:\s+count\s+(\d+)")
FAIL_RE = re.compile(r"Validation Failed:\s+bs_count:\s+(\d+),\s+icgrep_count:\s+(\d+)")
REG_RE = re.compile(r"REG:(\d+)")
STACK_RE = re.compile(r"STACK:(\d+)")
SHARED_RE = re.compile(r"SHARED:(\d+)")
LOCAL_RE = re.compile(r"LOCAL:(\d+)")
FUNC_HDR_RE = re.compile(r"Function\s+([^\s:]+):")
ERR_LINE_RE = re.compile(r"\berror\b|nvcc fatal", re.IGNORECASE)
PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads")


def _emit(payload: Any, as_json: bool, render_text: Any) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        render_text(payload)


def _list_cache_code_dirs() -> list[Path]:
    if not CACHE_ROOT.exists():
        return []
    dirs = [p / "code" for p in CACHE_ROOT.glob("bitgen_code_*") if (p / "code").is_dir()]
    return sorted(dirs, key=lambda p: p.parent.name, reverse=True)


def _resolve_code_dir(target: str | None) -> Path:
    if target:
        p = Path(target)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if (p / "code").is_dir() and not (p / "kernels").is_dir():
            return p / "code"
        if p.is_dir():
            return p
        raise FileNotFoundError(f"Cache directory not found: {target}")
    if GENERATED_LINK.exists():
        resolved = GENERATED_LINK.resolve()
        if resolved.is_dir():
            return resolved
    dirs = _list_cache_code_dirs()
    if not dirs:
        raise FileNotFoundError(f"No bitgen_code_* directories found under {CACHE_ROOT}")
    return dirs[0]


def _load_meta(code_dir: Path) -> dict[str, Any]:
    meta_path = code_dir / "run_meta.json"
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _find_tool(name: str, fallbacks: list[str] | None = None) -> str:
    found = shutil.which(name)
    if found:
        return found
    for fb in fallbacks or []:
        if Path(fb).is_file() and os.access(fb, os.X_OK):
            return fb
    raise FileNotFoundError(f"Required tool not found on PATH: {name}")


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------

def cmd_cache(args: argparse.Namespace) -> int:
    if args.inspect or args.target:
        code_dir = _resolve_code_dir(args.target)
        meta = _load_meta(code_dir)
        cmd_err = code_dir / "cmd_err.txt"
        errors: list[str] = []
        spills: list[str] = []
        if cmd_err.exists():
            for line in cmd_err.read_text(encoding="utf-8", errors="replace").splitlines():
                if ERR_LINE_RE.search(line):
                    errors.append(line)
                elif PTXAS_SPILL_RE.search(line) and not line.strip().startswith("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"):
                    spills.append(line)
        cubin_dir = code_dir / "kernels" / "cubin"
        cubin_count = len(list(cubin_dir.glob("*.cubin"))) if cubin_dir.is_dir() else 0
        payload = {
            "code_dir": str(code_dir),
            "cubin_count": cubin_count,
            "has_run_meta": bool(meta),
            "meta": meta,
            "error_lines": errors[: args.limit],
            "spill_lines": spills[: args.limit],
        }

        def render(d: dict[str, Any]) -> None:
            print(f"Code dir : {d['code_dir']}")
            print(f"Cubins   : {d['cubin_count']}")
            print(f"run_meta : {'present' if d['has_run_meta'] else 'missing'}")
            m = d["meta"]
            if m:
                timings = m.get("timings", {})
                val = m.get("validation", {})
                kern = m.get("kernel", {})
                if kern:
                    print(f"Kernel   : grid={kern.get('grid_size')} block={kern.get('block_size')} groups={kern.get('regex_func_num')} tmp={kern.get('tmp_streams_num')}")
                if timings:
                    print("Timings  : " + ", ".join(f"{k}={v}" for k, v in sorted(timings.items())))
                if val:
                    print(f"Validate : passed={val.get('passed')} bs={val.get('bs_count')} ref={val.get('icgrep_count')}")
                res = m.get("nvcc", {}).get("resources", {})
                if res.get("functions", 0) > 0:
                    print(f"nvcc     : regs={res.get('min_regs')}/{res.get('median_regs')}/{res.get('max_regs')} spills={res.get('spill_count')}/{res.get('functions')} max_smem={res.get('max_smem')}B")
            if d["error_lines"]:
                print(f"\nErrors ({len(d['error_lines'])} shown):")
                for line in d["error_lines"]:
                    print(f"  {line}")
            if d["spill_lines"]:
                print(f"\nSpills ({len(d['spill_lines'])} shown):")
                for line in d["spill_lines"]:
                    print(f"  {line}")

        _emit(payload, args.json, render)
        return 0

    dirs = _list_cache_code_dirs()[: args.limit]
    rows: list[dict[str, Any]] = []
    for d in dirs:
        meta = _load_meta(d)
        val = meta.get("validation", {})
        timings = meta.get("timings", {})
        kern = meta.get("kernel", {})
        rows.append(
            {
                "name": d.parent.name,
                "path": str(d),
                "groups": kern.get("regex_func_num"),
                "grid": kern.get("grid_size"),
                "block": kern.get("block_size"),
                "run_ms": timings.get("run_regex_ms"),
                "passed": val.get("passed"),
            }
        )

    def render_list(items: list[dict[str, Any]]) -> None:
        print(f"{'Cache Run':<28} {'Groups':>6} {'Block':>7} {'Run(ms)':>9} {'Check':>7}")
        print("-" * 64)
        for r in items:
            grp = str(r["groups"]) if r["groups"] is not None else "-"
            blk = str(r["block"][0]) if isinstance(r["block"], list) and r["block"] else "-"
            rms = f"{r['run_ms']:.2f}" if isinstance(r["run_ms"], (int, float)) else "-"
            chk = "PASS" if r["passed"] is True else ("FAIL" if r["passed"] is False else "-")
            print(f"{r['name']:<28} {grp:>6} {blk:>7} {rms:>9} {chk:>7}")

    _emit(rows, args.json, render_list)
    return 0


# ---------------------------------------------------------------------------
# resources
# ---------------------------------------------------------------------------

def _parse_cuobjdump_resources(cubin_path: Path, cuobjdump: str) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    rows: list[dict[str, Any]] = []
    cur_fn: str | None = None
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        m_fn = FUNC_HDR_RE.search(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        m_reg = REG_RE.search(line)
        if m_reg and cur_fn:
            m_st = STACK_RE.search(line)
            m_sh = SHARED_RE.search(line)
            m_lo = LOCAL_RE.search(line)
            rows.append(
                {
                    "cubin": cubin_path.name,
                    "function": cur_fn,
                    "regs": int(m_reg.group(1)),
                    "stack": int(m_st.group(1)) if m_st else 0,
                    "shared": int(m_sh.group(1)) if m_sh else 0,
                    "local": int(m_lo.group(1)) if m_lo else 0,
                }
            )
            cur_fn = None
    return rows


def cmd_resources(args: argparse.Namespace) -> int:
    code_dir = _resolve_code_dir(args.target)
    cuobjdump = _find_tool("cuobjdump", ["/usr/local/cuda/bin/cuobjdump"])
    cubin_dir = code_dir / "kernels" / "cubin"
    cubins = sorted(cubin_dir.glob("*.cubin")) if cubin_dir.is_dir() else []
    if not cubins:
        print(f"No .cubin files found in {cubin_dir}", file=sys.stderr)
        return 1

    entries: list[dict[str, Any]] = []
    for c in cubins:
        entries.extend(_parse_cuobjdump_resources(c, cuobjdump))

    if args.only_spills:
        filtered = [e for e in entries if e["stack"] > 0 or e["local"] > 0]
    else:
        filtered = list(entries)
    filtered.sort(key=lambda e: (e["stack"] + e["local"], e["regs"], e["shared"]), reverse=True)

    regs = sorted(e["regs"] for e in entries)
    p95 = regs[min(len(regs) - 1, int(0.95 * len(regs)))] if regs else 0
    summary = {
        "code_dir": str(code_dir),
        "cubin_files": len(cubins),
        "functions": len(entries),
        "min_regs": min(regs) if regs else 0,
        "median_regs": float(statistics.median(regs)) if regs else 0.0,
        "p95_regs": p95,
        "max_regs": max(regs) if regs else 0,
        "max_shared": max((e["shared"] for e in entries), default=0),
        "spill_functions": sum(1 for e in entries if e["stack"] > 0 or e["local"] > 0),
        "top": filtered[: args.top],
    }

    def render(d: dict[str, Any]) -> None:
        print(f"Code dir : {d['code_dir']} ({d['cubin_files']} cubins, {d['functions']} funcs)")
        print(
            f"Regs     : min={d['min_regs']} med={d['median_regs']:.0f} p95={d['p95_regs']} max={d['max_regs']} | "
            f"max_shared={d['max_shared']}B | stack/local>0: {d['spill_functions']}"
        )
        print(f"\n{'Cubin':<24} {'Function':<26} {'Regs':>5} {'Stack':>7} {'Shared':>7} {'Local':>7}")
        print("-" * 80)
        for e in d["top"]:
            fn = e["function"] if len(e["function"]) <= 26 else e["function"][:23] + "..."
            print(f"{e['cubin']:<24} {fn:<26} {e['regs']:>5} {e['stack']:>7} {e['shared']:>7} {e['local']:>7}")

    _emit(summary, args.json, render)
    return 0


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------

def cmd_diff(args: argparse.Namespace) -> int:
    if args.left and args.right:
        left_dir = _resolve_code_dir(args.left)
        right_dir = _resolve_code_dir(args.right)
    else:
        dirs = _list_cache_code_dirs()
        if len(dirs) < 2:
            print("Need at least two cache directories to diff.", file=sys.stderr)
            return 1
        right_dir = _resolve_code_dir(args.right) if args.right else dirs[0]
        left_dir = _resolve_code_dir(args.left) if args.left else dirs[1]

    if args.file:
        rel = Path(args.file)
    elif args.group is not None:
        rel = Path("kernels") / f"kernel_regex_{args.group}.cu"
    else:
        rel = Path("kernels") / "kernel_0.cu"

    p_left = left_dir / rel
    p_right = right_dir / rel
    if not p_left.exists() or not p_right.exists():
        print(f"Missing file for diff: {p_left} / {p_right}", file=sys.stderr)
        return 1

    a_lines = p_left.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    b_lines = p_right.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(a_lines, b_lines, fromfile=str(p_left), tofile=str(p_right), n=args.context)
    )
    added = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))
    payload = {
        "left": str(p_left),
        "right": str(p_right),
        "added": added,
        "removed": removed,
        "diff": "" if args.stats_only else "".join(diff_lines),
    }

    def render(d: dict[str, Any]) -> None:
        print(f"Diff {rel}: +{d['added']} -{d['removed']} ({left_dir.parent.name} -> {right_dir.parent.name})")
        if not args.stats_only:
            if d["diff"]:
                lines = d["diff"].splitlines()
                for line in lines[: args.max_lines]:
                    print(line)
                if len(lines) > args.max_lines:
                    print(f"... ({len(lines) - args.max_lines} more lines truncated)")
            else:
                print("(no differences)")

    _emit(payload, args.json, render)
    return 0


# ---------------------------------------------------------------------------
# profile (cached cubin replay + optional nsys/ncu wrapper)
# ---------------------------------------------------------------------------

def _replay_cubins(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import torch
    from cuda.bindings import driver, nvjitlink

    from bitgen.backend.cuda.cuda_kernel import checkCudaErrors
    from bitgen.bitstream import transpose_bytestream_to_bitstream

    code_dir = _resolve_code_dir(args.target)
    meta = _load_meta(code_dir)
    in_meta = meta.get("input", {})
    kern_meta = meta.get("kernel", {})
    cfg_meta = meta.get("config", {})

    input_file = args.input or in_meta.get("input_path")
    if not input_file:
        raise ValueError("Missing input file; pass --input or run with a cache dir containing run_meta.json")
    input_size = args.input_size if args.input_size is not None else int(cfg_meta.get("input_size", 10000))
    repeat_input = args.repeat_input if args.repeat_input is not None else int(cfg_meta.get("repeat_input", 1))
    regex_func_num = args.groups if args.groups is not None else int(kern_meta.get("regex_func_num", 0))
    tmp_streams_num = args.tmp_streams if args.tmp_streams is not None else int(kern_meta.get("tmp_streams_num", 0))

    grid_val = kern_meta.get("grid_size") or [max(1, regex_func_num), 1, 1]
    block_val = kern_meta.get("block_size") or [int(cfg_meta.get("cuda_block_size", 512)), 1, 1]
    grid = (args.grid or int(grid_val[0]), int(grid_val[1]) if len(grid_val) > 1 else 1, int(grid_val[2]) if len(grid_val) > 2 else 1)
    block = (args.block or int(block_val[0]), int(block_val[1]) if len(block_val) > 1 else 1, int(block_val[2]) if len(block_val) > 2 else 1)

    if regex_func_num <= 0:
        regex_func_num = len(sorted((code_dir / "kernels").glob("kernel_regex_*.cu")))
    if regex_func_num <= 0:
        raise ValueError("Could not infer regex_func_num; pass --groups")

    data = np.fromfile(input_file, dtype=np.uint8)
    if input_size > 0:
        data = data[:input_size]
    input_t = torch.from_numpy(data).to(torch.uint8).cuda()
    input_t = input_t.repeat(repeat_input).unsqueeze(0).unsqueeze(0).contiguous()
    basic = transpose_bytestream_to_bitstream(input_t)
    if basic.dim() == 3:
        basic = basic.unsqueeze(0)
    basic = basic.contiguous()
    n_unit_basic = basic.size(-1)
    n_char = n_unit_basic * basic.element_size() * 8

    cubin_paths = sorted(glob.glob(str(code_dir / "kernels" / "cubin" / "kernel*.cubin")))
    if not cubin_paths:
        raise FileNotFoundError(f"No cubins found in {code_dir / 'kernels' / 'cubin'}")

    checkCudaErrors(driver.cuInit(0))
    dev = checkCudaErrors(driver.cuDeviceGet(0))
    major = checkCudaErrors(driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev))
    minor = checkCudaErrors(driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev))
    stream = checkCudaErrors(driver.cuStreamCreate(0))

    lopts = [f"-arch=sm_{major}{minor}", "-O3"]
    if cfg_meta.get("parallel_compile_cuda_lto"):
        lopts.append("-dlto")
    handle = nvjitlink.create(len(lopts), lopts)
    t_link = time.time()
    for p in cubin_paths:
        itype = nvjitlink.InputType.FATBIN if cfg_meta.get("parallel_compile_cuda_lto") else nvjitlink.InputType.CUBIN
        nvjitlink.add_file(handle, itype, p)
    nvjitlink.complete(handle)
    cubin_size = nvjitlink.get_linked_cubin_size(handle)
    cubin = bytearray(cubin_size)
    nvjitlink.get_linked_cubin(handle, cubin)
    nvjitlink.destroy(handle)
    link_s = time.time() - t_link

    module = checkCudaErrors(driver.cuModuleLoadData(cubin))
    kern = checkCudaErrors(driver.cuModuleGetFunction(module, b"KernelGenerated"))
    err, utf8_kern = driver.cuModuleGetFunction(module, b"ComputeUTF8Index")
    if err != driver.CUresult.CUDA_SUCCESS:
        utf8_kern = None

    result = torch.zeros((1, 1, regex_func_num, n_unit_basic + 1), dtype=torch.uint32, device="cuda").contiguous()
    tmp_streams = (
        torch.zeros((1, 1, max(1, tmp_streams_num), n_unit_basic), dtype=torch.uint32, device="cuda").contiguous()
    )

    d_in = np.array([int(basic.data_ptr())], dtype=np.uint64)
    d_n_unit = np.array([np.uint32(n_unit_basic)], dtype=np.uint64)
    d_n_char = np.array([np.uint32(n_char)], dtype=np.uint64)
    d_res = np.array([int(result.data_ptr())], dtype=np.uint64)
    d_tmp = np.array([int(tmp_streams.data_ptr())], dtype=np.uint64)
    kargs = (d_in, d_n_unit, d_n_char, d_res, d_tmp)
    kernel_args = np.array([a.ctypes.data for a in kargs], dtype=np.uint64)
    utf8_grid = ((n_unit_basic + 255) // 256, basic.size(1), 1)
    utf8_block = (256, 1, 1)

    def launch_once() -> None:
        result.zero_()
        tmp_streams.zero_()
        if utf8_kern is not None:
            checkCudaErrors(
                driver.cuLaunchKernel(
                    utf8_kern, utf8_grid[0], utf8_grid[1], utf8_grid[2],
                    utf8_block[0], utf8_block[1], utf8_block[2],
                    0, stream, kernel_args, 0,
                )
            )
        checkCudaErrors(
            driver.cuLaunchKernel(
                kern, grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                0, stream, kernel_args, 0,
            )
        )
        checkCudaErrors(driver.cuStreamSynchronize(stream))

    for _ in range(args.warmup):
        launch_once()

    torch.cuda.synchronize()
    durations_ms: list[float] = []
    checkCudaErrors(driver.cuProfilerStart())
    for i in range(args.iters):
        torch.cuda.nvtx.range_push(f"run_regex_iter_{i}")
        t0 = time.perf_counter()
        launch_once()
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
        torch.cuda.nvtx.range_pop()
    checkCudaErrors(driver.cuProfilerStop())

    res_cpu = result[..., :n_unit_basic].view(torch.int32).cpu().numpy().view(np.uint32)
    count = int(np.unpackbits(res_cpu.view(np.uint8)).sum())
    expected = meta.get("validation", {}).get("bs_count")

    checkCudaErrors(driver.cuStreamDestroy(stream))
    checkCudaErrors(driver.cuModuleUnload(module))

    avg_ms = sum(durations_ms) / len(durations_ms) if durations_ms else 0.0
    input_mb = basic.numel() * basic.element_size() / 1024 / 1024
    return {
        "code_dir": str(code_dir),
        "cubins": len(cubin_paths),
        "cubin_size": cubin_size,
        "link_s": round(link_s, 3),
        "grid": list(grid),
        "block": list(block),
        "warmup": args.warmup,
        "iters": args.iters,
        "avg_ms": round(avg_ms, 4),
        "min_ms": round(min(durations_ms), 4) if durations_ms else 0.0,
        "throughput_mb_s": round((input_mb / avg_ms * 1024.0) if avg_ms > 0 else 0.0, 2),
        "match_count": count,
        "expected_count": expected,
        "count_ok": (count == expected) if expected is not None else None,
    }


def cmd_profile(args: argparse.Namespace) -> int:
    if args.mode == "run":
        payload = _replay_cubins(args)

        def render(d: dict[str, Any]) -> None:
            print(f"Code dir   : {d['code_dir']} ({d['cubins']} cubins, linked {d['cubin_size']}B in {d['link_s']}s)")
            print(f"Launch     : grid={tuple(d['grid'])} block={tuple(d['block'])} warmup={d['warmup']} iters={d['iters']}")
            print(f"Timing     : avg={d['avg_ms']:.3f}ms min={d['min_ms']:.3f}ms throughput={d['throughput_mb_s']:.1f}MB/s")
            chk = f" (expected {d['expected_count']}, {'OK' if d['count_ok'] else 'MISMATCH'})" if d["expected_count"] is not None else ""
            print(f"Match count: {d['match_count']}{chk}")

        _emit(payload, args.json, render)
        return 0 if payload["count_ok"] is not False else 1

    output = Path(args.output or f"bitgen_{args.mode}")
    inner_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "profile",
        "--mode",
        "run",
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
    ]
    if args.target:
        inner_cmd.extend(["--target", args.target])
    if args.input:
        inner_cmd.extend(["--input", args.input])
    if args.input_size is not None:
        inner_cmd.extend(["--input-size", str(args.input_size)])
    if args.repeat_input is not None:
        inner_cmd.extend(["--repeat-input", str(args.repeat_input)])
    if args.groups is not None:
        inner_cmd.extend(["--groups", str(args.groups)])
    if args.tmp_streams is not None:
        inner_cmd.extend(["--tmp-streams", str(args.tmp_streams)])
    if args.grid is not None:
        inner_cmd.extend(["--grid", str(args.grid)])
    if args.block is not None:
        inner_cmd.extend(["--block", str(args.block)])

    if args.mode == "nsys":
        nsys = _find_tool("nsys", ["/usr/local/bin/nsys"])
        cmd = [
            nsys, "profile",
            "-t", "cuda,nvtx",
            "--cuda-memory-usage=false",
            "--capture-range=cudaProfilerApi",
            "--force-overwrite=true",
            "-o", str(output),
            *inner_cmd,
        ]
    else:
        ncu = _find_tool("ncu", ["/usr/local/cuda/bin/ncu"])
        cmd = [
            ncu,
            "--kernel-name", args.kernel_name,
            "--launch-skip", str(args.launch_skip),
            "--launch-count", str(args.launch_count),
            "--set", args.ncu_set,
            "--force-overwrite",
            "-o", str(output),
            *inner_cmd,
        ]

    proc = subprocess.run(cmd, check=False)
    return proc.returncode


# ---------------------------------------------------------------------------
# nsys
# ---------------------------------------------------------------------------

def cmd_nsys(args: argparse.Namespace) -> int:
    report = Path(args.report)
    if not report.exists():
        print(f"Report not found: {report}", file=sys.stderr)
        return 1

    sqlite_path = report
    tmp_sqlite: Path | None = None
    if report.suffix != ".sqlite":
        nsys = _find_tool("nsys", ["/usr/local/bin/nsys"])
        tmp_dir = Path(tempfile.mkdtemp(prefix="bitgen_nsys_"))
        tmp_sqlite = tmp_dir / f"{report.stem}.sqlite"
        proc = subprocess.run(
            [nsys, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(tmp_sqlite), str(report)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not tmp_sqlite.exists():
            print(f"nsys export failed: {proc.stderr}", file=sys.stderr)
            return 1
        sqlite_path = tmp_sqlite

    try:
        conn = sqlite3.connect(str(sqlite_path))
        cur = conn.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        kernels: list[dict[str, Any]] = []
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables and "StringIds" in tables:
            q = """
                SELECT s.value, COUNT(*), SUM(k.end - k.start), AVG(k.end - k.start), MIN(k.end - k.start), MAX(k.end - k.start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.demangledName = s.id
                GROUP BY s.value
                ORDER BY SUM(k.end - k.start) DESC
            """
            rows = cur.execute(q).fetchall()
            total_ns = sum(r[2] for r in rows) or 1
            for name, cnt, tot, avg, mn, mx in rows[: args.top]:
                kernels.append(
                    {
                        "name": name,
                        "count": int(cnt),
                        "total_ms": round(tot / 1e6, 4),
                        "pct": round(tot / total_ns * 100.0, 2),
                        "avg_ms": round(avg / 1e6, 4),
                        "min_ms": round(mn / 1e6, 4),
                        "max_ms": round(mx / 1e6, 4),
                    }
                )
        nvtx: list[dict[str, Any]] = []
        if "NVTX_EVENTS" in tables:
            q_nvtx = """
                SELECT text, COUNT(*), SUM(end - start)
                FROM NVTX_EVENTS
                WHERE text IS NOT NULL AND end > start
                GROUP BY text
                ORDER BY SUM(end - start) DESC
            """
            for text, cnt, tot in cur.execute(q_nvtx).fetchall()[: args.top]:
                nvtx.append({"name": text, "count": int(cnt), "total_ms": round(tot / 1e6, 4)})
        conn.close()
    finally:
        if tmp_sqlite is not None and tmp_sqlite.parent.exists():
            shutil.rmtree(tmp_sqlite.parent, ignore_errors=True)

    payload = {"report": str(report), "kernels": kernels, "nvtx": nvtx}

    def render(d: dict[str, Any]) -> None:
        print(f"Report: {d['report']}")
        print(f"\n{'Kernel':<40} {'Count':>6} {'Total(ms)':>10} {'Pct':>6} {'Avg(ms)':>9} {'Max(ms)':>9}")
        print("-" * 86)
        for k in d["kernels"]:
            nm = k["name"] if len(k["name"]) <= 40 else k["name"][:37] + "..."
            print(f"{nm:<40} {k['count']:>6} {k['total_ms']:>10.3f} {k['pct']:>5.1f}% {k['avg_ms']:>9.3f} {k['max_ms']:>9.3f}")
        if d["nvtx"]:
            print(f"\n{'NVTX Range':<40} {'Count':>6} {'Total(ms)':>10}")
            print("-" * 60)
            for n in d["nvtx"]:
                nm = n["name"] if len(n["name"]) <= 40 else n["name"][:37] + "..."
                print(f"{nm:<40} {n['count']:>6} {n['total_ms']:>10.3f}")

    _emit(payload, args.json, render)
    return 0


# ---------------------------------------------------------------------------
# ncu
# ---------------------------------------------------------------------------

_NCU_KEY_METRICS = [
    ("duration", "gpu__time_duration.sum"),
    ("sm_throughput_pct", "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
    ("mem_throughput_pct", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
    ("dram_throughput_pct", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
    ("l1_throughput_pct", "l1tex__throughput.avg.pct_of_peak_sustained_elapsed"),
    ("l2_throughput_pct", "lts__throughput.avg.pct_of_peak_sustained_elapsed"),
    ("regs_per_thread", "launch__registers_per_thread"),
    ("block_size", "launch__block_size"),
    ("grid_size", "launch__grid_size"),
    ("static_smem_bytes", "launch__shared_mem_per_block_static"),
    ("theoretical_occ_pct", "sm__maximum_warps_per_active_cycle_pct"),
    ("achieved_occ_pct", "sm__warps_active.avg.pct_of_peak_sustained_active"),
    ("local_spill_req_store", "l1tex__t_requests_pipe_lsu_mem_local_op_st.sum"),
    ("local_spill_req_load", "l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum"),
    ("stall_long_scoreboard", "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
    ("stall_barrier", "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"),
    ("stall_short_scoreboard", "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"),
    ("stall_wait", "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"),
    ("stall_mio_throttle", "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio"),
    ("stall_no_instruction", "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"),
]


def cmd_ncu(args: argparse.Namespace) -> int:
    report = Path(args.report)
    if not report.exists():
        print(f"Report not found: {report}", file=sys.stderr)
        return 1

    if report.suffix == ".csv":
        csv_text = report.read_text(encoding="utf-8", errors="replace")
    else:
        ncu = _find_tool("ncu", ["/usr/local/cuda/bin/ncu"])
        proc = subprocess.run(
            [ncu, "-i", str(report), "--csv", "--page", "raw"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(f"ncu export failed: {proc.stderr}", file=sys.stderr)
            return 1
        csv_text = proc.stdout

    reader = csv.DictReader(io.StringIO(csv_text))
    rows = list(reader)
    if not rows:
        print("No rows found in ncu CSV export.", file=sys.stderr)
        return 1

    # Skip units row emitted by `ncu --csv --page raw`
    units_row = rows[0] if rows and rows[0].get("ID", "").strip() == "" else {}
    data_rows = rows[1:] if units_row else rows

    kernels_out: list[dict[str, Any]] = []
    for row in data_rows[: args.top]:
        metrics: dict[str, Any] = {}
        for label, col in _NCU_KEY_METRICS:
            val = row.get(col)
            if val is not None and val != "":
                unit = units_row.get(col, "")
                metrics[label] = f"{val} {unit}".strip() if unit else val
        stalls: dict[str, float] = {}
        for col, val in row.items():
            if col and col.startswith("smsp__average_warps_issue_stalled_") and col.endswith(".ratio"):
                try:
                    fval = float(str(val).replace(",", ""))
                except ValueError:
                    continue
                if fval > 0:
                    short = col.removeprefix("smsp__average_warps_issue_stalled_").removesuffix("_per_issue_active.ratio")
                    stalls[short] = round(fval, 3)
        top_stalls = sorted(stalls.items(), key=lambda x: x[1], reverse=True)[:6]
        kernels_out.append(
            {
                "kernel": row.get("Kernel Name", "unknown"),
                "metrics": metrics,
                "top_stalls": [{"reason": k, "cycles_per_issue": v} for k, v in top_stalls],
            }
        )

    payload = {"report": str(report), "kernels": kernels_out}

    def render(d: dict[str, Any]) -> None:
        print(f"Report: {d['report']}")
        for k in d["kernels"]:
            print(f"\nKernel: {k['kernel']}")
            for mk, mv in k["metrics"].items():
                print(f"  {mk:<26} {mv}")
            if k["top_stalls"]:
                print("  Top warp stalls:")
                for s in k["top_stalls"]:
                    print(f"    {s['reason']:<26} {s['cycles_per_issue']:.3f}")

    _emit(payload, args.json, render)
    return 0


# ---------------------------------------------------------------------------
# pablo
# ---------------------------------------------------------------------------

def cmd_pablo(args: argparse.Namespace) -> int:
    from collections import Counter

    from bitgen import config as cfg
    from bitgen.bitparser import BitstreamParser
    from bitgen.from_icgrep import run_passes
    from bitgen.tool.pcre2pablo import pcre2pablo, pcrefile2pablo

    pablo_path: str | None = args.pablo_file
    tmp_dir: Path | None = None
    if not pablo_path:
        tmp_dir = Path(tempfile.mkdtemp(prefix="bitgen_pablo_"))
        out_file = str(tmp_dir / "code.pablo")
        if args.regex_file:
            pcrefile2pablo(args.regex_file, out_file)
            pablo_path = out_file
        elif args.regex:
            pcre2pablo(args.regex, out_file)
            pablo_path = out_file
        else:
            print("Provide --pablo-file, --regex-file, or --regex", file=sys.stderr)
            return 1

    try:
        parser = BitstreamParser()
        insts = parser.parse_file(pablo_path)
        if args.run_passes:
            if args.backend:
                cfg.GLOBAL_CONFIG["backend"] = args.backend
            insts = run_passes(insts, parser.var_name_map)
        counts: Counter[str] = Counter()
        for inst in insts:
            counts[type(inst).__name__] += 1
        payload = {
            "pablo_path": pablo_path,
            "total_insts": len(insts),
            "op_counts": dict(counts.most_common()),
            "insts": [str(i) for i in insts[: args.limit]] if args.show_insts else [],
        }
    finally:
        if tmp_dir is not None and tmp_dir.exists() and not args.keep:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def render(d: dict[str, Any]) -> None:
        print(f"Pablo : {d['pablo_path']} ({d['total_insts']} top-level insts)")
        print("Ops   : " + ", ".join(f"{k}={v}" for k, v in d["op_counts"].items()))
        if d["insts"]:
            print("")
            for idx, line in enumerate(d["insts"]):
                print(f"{idx:>4}: {line}")

    _emit(payload, args.json, render)
    return 0


# ---------------------------------------------------------------------------
# bisect
# ---------------------------------------------------------------------------

def _run_subset_check(
    patterns: list[str],
    input_file: str,
    extra_args: list[str],
    timeout: int,
) -> tuple[str, int | None, int | None]:
    with tempfile.NamedTemporaryFile("w", suffix=".regex", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(patterns) + "\n")
        tmp_regex = tf.name
    try:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_bitgen.py"),
            f"-f={tmp_regex}",
            f"-i={input_file}",
            *extra_args,
            "--check",
            "1",
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout, check=False)
        out = proc.stdout + "\n" + proc.stderr
        m_pass = PASS_RE.search(out)
        if m_pass:
            c = int(m_pass.group(1))
            return "PASS", c, c
        m_fail = FAIL_RE.search(out)
        if m_fail:
            return "FAIL", int(m_fail.group(1)), int(m_fail.group(2))
        return "ERROR", None, None
    except subprocess.TimeoutExpired:
        return "ERROR", None, None
    finally:
        Path(tmp_regex).unlink(missing_ok=True)


def cmd_bisect(args: argparse.Namespace) -> int:
    regex_path = Path(args.regex_file)
    if not regex_path.exists():
        print(f"Regex file not found: {regex_path}", file=sys.stderr)
        return 1
    patterns = [l for l in regex_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_patterns > 0:
        patterns = patterns[: args.max_patterns]
    if not patterns:
        print("No patterns found.", file=sys.stderr)
        return 1

    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    status, bs, ref = _run_subset_check(patterns, args.input_file, extra, args.timeout)
    if status == "PASS":
        payload = {"status": "PASS", "bs_count": bs, "icgrep_count": ref, "minimal_indices": [], "minimal_patterns": []}
        _emit(payload, args.json, lambda d: print(f"PASS on full set ({len(patterns)} patterns, count={d['bs_count']})"))
        return 0

    # Binary search a single failing subset (prefer left half if it also fails)
    indices = list(range(len(patterns)))
    steps = 0
    while len(indices) > 1 and steps < args.max_steps:
        steps += 1
        mid = len(indices) // 2
        left = indices[:mid]
        right = indices[mid:]
        l_status, l_bs, l_ref = _run_subset_check([patterns[i] for i in left], args.input_file, extra, args.timeout)
        if l_status in ("FAIL", "ERROR"):
            indices, status, bs, ref = left, l_status, l_bs, l_ref
            continue
        r_status, r_bs, r_ref = _run_subset_check([patterns[i] for i in right], args.input_file, extra, args.timeout)
        if r_status in ("FAIL", "ERROR"):
            indices, status, bs, ref = right, r_status, r_bs, r_ref
            continue
        # Interaction bug between left and right halves; stop here
        break

    case_snippet = {
        "name": f"{regex_path.stem}_bisect",
        "regex_file": str(regex_path),
        "input_file": args.input_file,
        "args": extra,
    }
    payload = {
        "status": status,
        "bs_count": bs,
        "icgrep_count": ref,
        "steps": steps,
        "minimal_indices": indices,
        "minimal_patterns": [patterns[i] for i in indices],
        "case_snippet": case_snippet if args.emit_case else None,
    }

    def render(d: dict[str, Any]) -> None:
        print(f"Status : {d['status']} (bs={d['bs_count']} ref={d['icgrep_count']}) after {d['steps']} steps")
        print(f"Minimal: {len(d['minimal_patterns'])} pattern(s) at line indices {d['minimal_indices']}")
        for idx, pat in zip(d["minimal_indices"], d["minimal_patterns"]):
            print(f"  [{idx}] {pat}")
        if d["case_snippet"]:
            print("\ntests/count_cases.json snippet:")
            print(json.dumps(d["case_snippet"], indent=2))

    _emit(payload, args.json, render)
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_cache = sub.add_parser("cache", help="List recent .cache_bitgen runs or inspect one run")
    p_cache.add_argument("target", nargs="?", help="Cache dir (defaults to latest when --inspect is set)")
    p_cache.add_argument("--inspect", action="store_true", help="Inspect run_meta.json and cmd_err.txt")
    p_cache.add_argument("--limit", type=int, default=15)
    p_cache.add_argument("--json", action="store_true")
    p_cache.set_defaults(func=cmd_cache)

    p_res = sub.add_parser("resources", help="Summarize cubin register/smem/stack usage via cuobjdump")
    p_res.add_argument("target", nargs="?", help="Cache dir (defaults to generated_code or latest)")
    p_res.add_argument("--top", type=int, default=15)
    p_res.add_argument("--only-spills", action="store_true")
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=cmd_resources)

    p_diff = sub.add_parser("diff", help="Diff generated CUDA/Python between two cache dirs")
    p_diff.add_argument("left", nargs="?", help="Older cache dir (defaults to previous run)")
    p_diff.add_argument("right", nargs="?", help="Newer cache dir (defaults to latest run)")
    p_diff.add_argument("--group", type=int, default=None, help="Diff kernels/kernel_regex_<group>.cu")
    p_diff.add_argument("--file", default=None, help="Relative file path inside code dir")
    p_diff.add_argument("--context", type=int, default=3)
    p_diff.add_argument("--stats-only", action="store_true")
    p_diff.add_argument("--max-lines", type=int, default=120)
    p_diff.add_argument("--json", action="store_true")
    p_diff.set_defaults(func=cmd_diff)

    p_prof = sub.add_parser("profile", help="Replay cached cubins with NVTX + cuProfilerStart/Stop")
    p_prof.add_argument("--target", default=None, help="Cache dir (defaults to generated_code or latest)")
    p_prof.add_argument("--mode", choices=("run", "nsys", "ncu"), default="run")
    p_prof.add_argument("--output", default=None, help="Output base path for nsys/ncu")
    p_prof.add_argument("--input", default=None, help="Override input file path")
    p_prof.add_argument("--input-size", type=int, default=None)
    p_prof.add_argument("--repeat-input", type=int, default=None)
    p_prof.add_argument("--groups", type=int, default=None)
    p_prof.add_argument("--tmp-streams", type=int, default=None)
    p_prof.add_argument("--grid", type=int, default=None)
    p_prof.add_argument("--block", type=int, default=None)
    p_prof.add_argument("--warmup", type=int, default=4)
    p_prof.add_argument("--iters", type=int, default=8)
    p_prof.add_argument("--kernel-name", default="KernelGenerated")
    p_prof.add_argument("--launch-skip", type=int, default=0)
    p_prof.add_argument("--launch-count", type=int, default=1)
    p_prof.add_argument("--ncu-set", default="full")
    p_prof.add_argument("--json", action="store_true")
    p_prof.set_defaults(func=cmd_profile)

    p_nsys = sub.add_parser("nsys", help="Summarize kernel durations and NVTX ranges from .nsys-rep/.sqlite")
    p_nsys.add_argument("report", help="Path to .nsys-rep or .sqlite")
    p_nsys.add_argument("--top", type=int, default=15)
    p_nsys.add_argument("--json", action="store_true")
    p_nsys.set_defaults(func=cmd_nsys)

    p_ncu = sub.add_parser("ncu", help="Summarize metrics and warp stalls from .ncu-rep or CSV")
    p_ncu.add_argument("report", help="Path to .ncu-rep or raw CSV")
    p_ncu.add_argument("--top", type=int, default=5)
    p_ncu.add_argument("--json", action="store_true")
    p_ncu.set_defaults(func=cmd_ncu)

    p_pablo = sub.add_parser("pablo", help="Inspect Pablo IR ops/instructions")
    p_pablo.add_argument("--pablo-file", default=None)
    p_pablo.add_argument("--regex-file", default=None)
    p_pablo.add_argument("--regex", default=None)
    p_pablo.add_argument("--run-passes", action="store_true")
    p_pablo.add_argument("--backend", default=None)
    p_pablo.add_argument("--show-insts", action="store_true")
    p_pablo.add_argument("--limit", type=int, default=80)
    p_pablo.add_argument("--keep", action="store_true")
    p_pablo.add_argument("--json", action="store_true")
    p_pablo.set_defaults(func=cmd_pablo)

    p_bisect = sub.add_parser("bisect", help="Binary-search failing regex patterns against icgrep")
    p_bisect.add_argument("-f", "--regex-file", required=True)
    p_bisect.add_argument("-i", "--input-file", required=True)
    p_bisect.add_argument("--max-patterns", type=int, default=0)
    p_bisect.add_argument("--max-steps", type=int, default=20)
    p_bisect.add_argument("--timeout", type=int, default=60)
    p_bisect.add_argument("--emit-case", action="store_true", help="Print tests/count_cases.json snippet")
    p_bisect.add_argument("--json", action="store_true")
    p_bisect.add_argument("extra_args", nargs=argparse.REMAINDER)
    p_bisect.set_defaults(func=cmd_bisect)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
