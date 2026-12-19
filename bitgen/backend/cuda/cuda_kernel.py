from collections.abc import Sequence
import subprocess
from typing import Any, cast

from cuda.bindings import driver, nvrtc, nvjitlink
from cuda.bindings.driver import (
    cuOccupancyMaxActiveBlocksPerMultiprocessor,
    cuFuncGetAttribute,
    CUfunction_attribute,
    cuFuncSetAttribute,
)
from cuda.bindings.runtime import (
    cudaGetDeviceProperties,
    cudaDeviceGetAttribute,
    cudaDeviceAttr,
)

import os
import re
import statistics
import numpy as np
from numpy.typing import NDArray
import torch
import time
import concurrent.futures
from tqdm import tqdm

from ...log import MyLogger, update_run_meta
from ...tool.command_tool import exe_command
from ... import config as cfg



_PTXAS_FN_RE = re.compile(
    r"ptxas info\s*:\s*(?:Compiling entry function|Function properties for)\s+'?([^'\s]+)'?"
)
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
)
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes smem")


def _summarize_ptxas_logs(entries: list[tuple[str, str]]) -> dict[str, Any]:
    """Parse ptxas stderr lines across compiled units into a concise resource summary."""
    regs: list[int] = []
    smems: list[int] = []
    spills: list[dict[str, Any]] = []
    for label, text in entries:
        cur_fn = label
        cur_stack = 0
        cur_spill_st = 0
        cur_spill_ld = 0
        for line in text.splitlines():
            m_fn = _PTXAS_FN_RE.search(line)
            if m_fn:
                cur_fn = m_fn.group(1)
                continue
            m_sp = _PTXAS_SPILL_RE.search(line)
            if m_sp:
                cur_stack = int(m_sp.group(1))
                cur_spill_st = int(m_sp.group(2))
                cur_spill_ld = int(m_sp.group(3))
                continue
            m_reg = _PTXAS_REGS_RE.search(line)
            if m_reg:
                reg_count = int(m_reg.group(1))
                regs.append(reg_count)
                m_sm = _PTXAS_SMEM_RE.search(line)
                smem_val = int(m_sm.group(1)) if m_sm else 0
                smems.append(smem_val)
                if cur_stack > 0 or cur_spill_st > 0 or cur_spill_ld > 0:
                    spills.append(
                        {
                            "unit": label,
                            "function": cur_fn,
                            "regs": reg_count,
                            "smem": smem_val,
                            "stack_bytes": cur_stack,
                            "spill_store_bytes": cur_spill_st,
                            "spill_load_bytes": cur_spill_ld,
                        }
                    )
                cur_stack = 0
                cur_spill_st = 0
                cur_spill_ld = 0

    spills.sort(
        key=lambda x: (x["spill_store_bytes"] + x["spill_load_bytes"], x["stack_bytes"]),
        reverse=True,
    )
    return {
        "units": len(entries),
        "functions": len(regs),
        "min_regs": min(regs) if regs else 0,
        "median_regs": float(statistics.median(regs)) if regs else 0.0,
        "max_regs": max(regs) if regs else 0,
        "max_smem": max(smems) if smems else 0,
        "spill_count": len(spills),
        "top_spills": spills[:10],
    }


def _cudaGetErrorEnum(error: Any) -> Any:
    if isinstance(error, driver.CUresult):
        err, name = driver.cuGetErrorName(error)
        return name if err == driver.CUresult.CUDA_SUCCESS else "<unknown>"
    elif isinstance(error, nvrtc.nvrtcResult):
        return nvrtc.nvrtcGetErrorString(error)[1]
    else:
        raise RuntimeError("Unknown error type: {}".format(error))


def checkCudaErrors(result: Sequence[Any]) -> Any:
    if result[0].value:
        raise RuntimeError(
            "CUDA error code={}({})".format(
                result[0].value, _cudaGetErrorEnum(result[0])
            )
        )
    if len(result) == 1:
        return None
    elif len(result) == 2:
        return result[1]
    else:
        return result[1:]


class CUDA_Kernel:
    def __init__(
        self,
        code_path: list[str] | str,
        kernel_name: str,
        parallel_compile: bool | int = False,
    ) -> None:
        self.code_path: list[str] | str = code_path
        self.code: str | None = None
        self.cuDevice: Any = None
        self.module: Any = None
        self.context: Any = None
        self.stream: Any = None
        self.kernel_name: str = kernel_name
        self.kernel: Any = None
        self.utf8_kernel: Any = None
        self.utf8_grid_size: tuple[int, int, int] | None = None
        self.utf8_block_size: tuple[int, int, int] | None = None
        self.grid_size: tuple[int, int, int] | None = None
        self.block_size: tuple[int, int, int] | None = None
        self.parallel_compile: bool | int = parallel_compile

    def init_single(self) -> None:
        # Initialize CUDA Driver API
        checkCudaErrors(driver.cuInit(0))
        # Retrieve handle for device 0
        self.cuDevice = checkCudaErrors(driver.cuDeviceGet(0))
        # Derive target architecture for device 0
        major = checkCudaErrors(
            driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                self.cuDevice,
            )
        )
        minor = checkCudaErrors(
            driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                self.cuDevice,
            )
        )
        arch_arg = bytes(f"--gpu-architecture=sm_{major}{minor}", "ascii")
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if cuda_home is None:
            raise ValueError("CUDA_HOME or CUDA_PATH must be set")
        cuda_include = bytes(
            "--include-path=" + os.path.join(cuda_home, "include"), "ascii"
        )
        conda_home = os.environ.get("CONDA_PREFIX")
        if conda_home is None:
            raise ValueError("CONDA_PREFIX must be set")
        cccl_include = bytes(
            "--include-path=" + os.path.join(conda_home, "include"),
            "ascii",
        )
        # Supported Compile Options in nvrtc: https://docs.nvidia.com/cuda/nvrtc/#supported-compile-options
        opts = [
            arch_arg,
            b"--dopt=on",
            b"--fmad=false",
            b"-std=c++17",
            b"--use_fast_math",
            cccl_include,
            cuda_include,
            b"--include-path=/usr/include",
            b"--ptxas-options=-v",
            b"--time=-",
            b"--split-compile=16",
        ]
        MyLogger.debug(f"[Compilation] Compilation options: {opts}")

        # Create program
        headers: list[bytes] = []
        includeNames: list[bytes] = []
        numHeaders = len(headers)

        assert isinstance(self.code_path, list) and len(self.code_path) == 1
        with open(self.code_path[0], "r") as f:
            self.code = f.read()
        prog = checkCudaErrors(
            nvrtc.nvrtcCreateProgram(
                str.encode(self.code), b"code.cu", numHeaders, headers, includeNames
            )
        )

        # Compile program
        MyLogger.info("[Compilation] Compiling CUDA code...")
        time_start = time.time()
        try:
            checkCudaErrors(nvrtc.nvrtcCompileProgram(prog, len(opts), opts))
        except Exception as e:
            n = cast(int, checkCudaErrors(nvrtc.nvrtcGetProgramLogSize(prog)))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            MyLogger.error(
                f"[Compilation] nvcc output: {log.decode()}\n",
            )
            raise e
        finally:
            n = cast(int, checkCudaErrors(nvrtc.nvrtcGetProgramLogSize(prog)))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            MyLogger.debug(
                f"[Compilation] nvcc output: {log.decode()}\n",
            )
        time_end = time.time()
        MyLogger.info(f"[Compilation] Compilation time: {time_end - time_start:.2f}s")

        # Get PTX from compilation
        ptxSize = cast(int, checkCudaErrors(nvrtc.nvrtcGetPTXSize(prog)))
        ptx = b" " * ptxSize
        MyLogger.debug(f"[Compilation] PTX size: {ptxSize} bytes")
        checkCudaErrors(nvrtc.nvrtcGetPTX(prog, ptx))
        # Create context
        time_start = time.time()
        self.context = checkCudaErrors(driver.cuCtxCreate(0, self.cuDevice))
        # Load PTX as module data and retrieve function
        ptx_arr = np.char.array(ptx)
        # Note: Incompatible --gpu-architecture would be detected here
        self.module = checkCudaErrors(driver.cuModuleLoadData(ptx_arr.ctypes.data))
        self.kernel = checkCudaErrors(
            driver.cuModuleGetFunction(self.module, self.kernel_name.encode("utf-8"))
        )
        time_end = time.time()
        MyLogger.info(
            f"[Compilation] Module loading time: {time_end - time_start:.2f}s"
        )

    def parallel_compile_cmd(
        self, cmds: list[str]
    ) -> list[tuple[int, subprocess.CompletedProcess[str]]]:
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Submit tasks to the executor
            results: list[tuple[int, subprocess.CompletedProcess[str]]] = []
            check = True
            shell = False
            verbose = True
            futures = {
                executor.submit(exe_command, cmd, check, shell, verbose): cmd_id
                for cmd_id, cmd in enumerate(cmds)
            }
            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="Compiling",
            ):
                cmd_id = futures[future]
                result = future.result()
                if result:
                    results.append((cmd_id, result))
        return results

    def gen_nvcc_cubin_cmds(
        self,
        code_paths: list[str],
        compute_capability: str = "86",
        use_lto: bool | int = False,
    ) -> tuple[list[str], list[str]]:
        cmds: list[str] = []
        cubin_paths: list[str] = []
        if use_lto:
            compute_capability = f"lto_{compute_capability}"
            output_type = "fatbin"
        else:
            compute_capability = f"sm_{compute_capability}"
            output_type = "cubin"
        register_num = cfg.GLOBAL_CONFIG["cuda_register_num"]
        cmd_template = f"nvcc -std=c++17 -O3 -use_fast_math -Xcudafe --diag_suppress=177 --ptxas-options=-v -Xptxas -O3 -rdc=true -{output_type} -arch={compute_capability}"
        if cfg.GLOBAL_CONFIG["cuda_register_usage_level"]:
            cmd_template += "-Xptxas=register-usage-level=10"
        if not use_lto:
            cmd_template += f" --maxrregcount={register_num}"
        for _, single_code_path in enumerate(code_paths):
            root, _ = os.path.splitext(os.path.basename(single_code_path))
            cubin_path = os.path.join(
                os.path.dirname(single_code_path), "cubin", f"{root}.{output_type}"
            )
            os.makedirs(os.path.dirname(cubin_path), exist_ok=True)
            cmd = f"{cmd_template} -o {cubin_path} {single_code_path}"
            cmds.append(cmd)
            cubin_paths.append(cubin_path)
        return cmds, cubin_paths

    def init_parallel(self) -> None:
        assert isinstance(self.code_path, list)
        if self.parallel_compile:
            assert len(self.code_path) >= 2

        # Initialize CUDA Driver API
        checkCudaErrors(driver.cuInit(0))
        # Retrieve handle for device 0
        self.cuDevice = checkCudaErrors(driver.cuDeviceGet(0))
        # Derive target architecture for device 0
        major = checkCudaErrors(
            driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                self.cuDevice,
            )
        )
        minor = checkCudaErrors(
            driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                self.cuDevice,
            )
        )
        use_lto = cfg.GLOBAL_CONFIG["parallel_compile_cuda_lto"]
        cmds, cubin_paths = self.gen_nvcc_cubin_cmds(
            self.code_path, compute_capability=f"{major}{minor}", use_lto=use_lto
        )

        MyLogger.info("[Compilation] Compiling CUDA code...")
        time_start = time.time()
        compile_results = self.parallel_compile_cmd(cmds)
        nvcc_s = time.time() - time_start
        MyLogger.info(f"[Compilation] Compilation time: {nvcc_s:.2f}s")

        ptxas_entries: list[tuple[str, str]] = []
        for cmd_id, proc in compile_results:
            stderr_text = proc.stderr or ""
            if stderr_text:
                unit_name = os.path.basename(self.code_path[cmd_id]) if cmd_id < len(self.code_path) else f"unit_{cmd_id}"
                ptxas_entries.append((unit_name, stderr_text))
        nvcc_summary = _summarize_ptxas_logs(ptxas_entries)
        if nvcc_summary["functions"] > 0:
            MyLogger.stage(
                "nvcc",
                f"regs min/med/max={nvcc_summary['min_regs']}/{nvcc_summary['median_regs']:.0f}/{nvcc_summary['max_regs']}, "
                f"max_smem={nvcc_summary['max_smem']}B, spills={nvcc_summary['spill_count']}/{nvcc_summary['functions']}",
            )
            for item in nvcc_summary["top_spills"][:5]:
                MyLogger.debug(
                    f"[nvcc-spill] {item['unit']} ({item['function']}): regs={item['regs']} "
                    f"stack={item['stack_bytes']}B st={item['spill_store_bytes']}B ld={item['spill_load_bytes']}B"
                )

        arch_arg = f"-arch=sm_{major}{minor}"
        if use_lto:
            lopts = [arch_arg, "-O3", "-dlto"]
            nvcc_output_type = nvjitlink.InputType.FATBIN
        else:
            lopts = [arch_arg, "-O3"]
            nvcc_output_type = nvjitlink.InputType.CUBIN

        handle = nvjitlink.create(len(lopts), lopts)

        MyLogger.info("[Compilation] Loading cubin files...")
        time_start = time.time()
        for cubin_path in cubin_paths:
            nvjitlink.add_file(handle, nvcc_output_type, cubin_path)
        nvjitlink.complete(handle)
        time_end = time.time()

        nvjitlink_s = time_end - time_start
        cubinSize = nvjitlink.get_linked_cubin_size(handle)
        print("cubinSize:", cubinSize)
        cubin = bytearray(cubinSize)
        nvjitlink.get_linked_cubin(handle, cubin)
        nvjitlink.destroy(handle)
        self.module = checkCudaErrors(driver.cuModuleLoadData(cubin))
        kernel_name = "KernelGenerated"
        self.kernel = checkCudaErrors(
            driver.cuModuleGetFunction(self.module, kernel_name.encode("utf-8"))
        )
        err, utf8_fn = driver.cuModuleGetFunction(self.module, b"ComputeUTF8Index")
        self.utf8_kernel = utf8_fn if err == driver.CUresult.CUDA_SUCCESS else None
        MyLogger.info(f"[Compilation] cubin loading time: {nvjitlink_s:.2f}s")
        code_dir = os.path.dirname(os.path.dirname(self.code_path[0]))
        update_run_meta(
            code_dir,
            {
                "timings": {
                    "nvcc_s": round(nvcc_s, 4),
                    "nvjitlink_s": round(nvjitlink_s, 4),
                },
                "nvcc": {
                    "cubin_size": cubinSize,
                    "use_lto": bool(use_lto),
                    "compute_capability": f"{major}{minor}",
                    "resources": nvcc_summary,
                },
            },
        )

    def init(self) -> None:
        if self.parallel_compile:
            self.init_parallel()
        else:
            self.init_single()

    def set_size(
        self, grid_size: tuple[int, int, int], block_size: tuple[int, int, int]
    ) -> None:
        assert len(grid_size) == 3
        assert len(block_size) == 3
        self.grid_size = grid_size
        self.block_size = block_size

    def set_utf8_size(
        self, grid_size: tuple[int, int, int], block_size: tuple[int, int, int]
    ) -> None:
        self.utf8_grid_size = grid_size
        self.utf8_block_size = block_size

    def kernel_info(self) -> None:
        if self.block_size:
            blocksize = self.block_size[0] * self.block_size[1] * self.block_size[2]
        else:
            blocksize = 1
        if self.grid_size:
            gridsize = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        else:
            gridsize = 1
        maxActiveBlocks = checkCudaErrors(
            cuOccupancyMaxActiveBlocksPerMultiprocessor(
                func=self.kernel,
                blockSize=blocksize,
                dynamicSMemSize=0,
            )
        )
        cudaDeviceProp = checkCudaErrors(cudaGetDeviceProperties(self.cuDevice))
        print("CUDA device info:")
        print(f"    Device ame: {cudaDeviceProp.name}")
        print(f"    Clock rate (MHz): {torch.cuda.clock_rate()}")
        print(f"    Max Clock rate (MHz): {cudaDeviceGetAttribute(cudaDeviceAttr.cudaDevAttrClockRate, self.cuDevice)[1]/1000}")
        print(f"    Memory clock rate (MHz): {cudaDeviceGetAttribute(cudaDeviceAttr.cudaDevAttrMemoryClockRate, self.cuDevice)[1]/1000}")
        print(f"    Multiprocessor count: {cudaDeviceGetAttribute(cudaDeviceAttr.cudaDevAttrMultiProcessorCount, self.cuDevice)[1]}")
        print(f"    Total global memory: {cudaDeviceProp.totalGlobalMem}")
        print(
            f"    Max shared memory per multiprocessor: {cudaDeviceProp.sharedMemPerMultiprocessor}"
        )
        print(f"    Shared memory per block: {cudaDeviceProp.sharedMemPerBlock}")
        print(f"    L2 cache size: {cudaDeviceProp.l2CacheSize}")
        print(
            f"    Max threads per multiprocessor: {cudaDeviceProp.maxThreadsPerMultiProcessor}"
        )
        print(f"    Compute capability: {cudaDeviceProp.major}.{cudaDeviceProp.minor}")

        _func_max_thread_per_block = checkCudaErrors(
            cuFuncGetAttribute(CUfunction_attribute(0), self.kernel)
        )
        func_shared_size_bytes = checkCudaErrors(
            cuFuncGetAttribute(CUfunction_attribute(1), self.kernel)
        )
        _func_const_size_bytes = checkCudaErrors(
            cuFuncGetAttribute(CUfunction_attribute(2), self.kernel)
        )
        _func_local_size_bytes = checkCudaErrors(
            cuFuncGetAttribute(CUfunction_attribute(3), self.kernel)
        )
        func_num_regs = checkCudaErrors(
            cuFuncGetAttribute(CUfunction_attribute(4), self.kernel)
        )
        func_ptx_version = checkCudaErrors(
            cuFuncGetAttribute(CUfunction_attribute(5), self.kernel)
        )
        _func_max_dynamic_shared_size_bytes = checkCudaErrors(
            cuFuncGetAttribute(CUfunction_attribute(8), self.kernel)
        )
        func_occupancy = (maxActiveBlocks * blocksize / cudaDeviceProp.warpSize) / (
            cudaDeviceProp.maxThreadsPerMultiProcessor / cudaDeviceProp.warpSize
        )
        print("CUDA kernel info:")
        print(f"    Grid size: {self.grid_size}")
        print(f"    Block size: {self.block_size}")
        print(f"    PTX version: {func_ptx_version}")
        print(f"    Number of registers: {func_num_regs}")
        print(f"    Statically-allocated Shared memory size (bytes): {func_shared_size_bytes}")
        print(
            f"    Theoretical cccupancy: {func_occupancy}",
            f"(blocksize={blocksize}, maxActiveBlocks={maxActiveBlocks}, maxThreadsPerMultiProcessor={cudaDeviceProp.maxThreadsPerMultiProcessor})",
        )
        print(
            f"    (to achieve theoretical occupancy, gridsize should >= {maxActiveBlocks}*{cudaDeviceProp.multiProcessorCount}={maxActiveBlocks * cudaDeviceProp.multiProcessorCount}, now gridsize={gridsize})"
        )
        if func_shared_size_bytes > cudaDeviceProp.sharedMemPerBlock:
            print(
                f"    Warning: shared memory size ({func_shared_size_bytes}) exceeds the limit of {cudaDeviceProp.sharedMemPerBlock} bytes"
            )
            cuFuncSetAttribute(
                self.kernel,
                CUfunction_attribute(8),  # cudaFuncAttributeMaxDynamicSharedMemorySize
                0,
            )
            cuFuncSetAttribute(
                self.kernel,
                CUfunction_attribute(
                    9
                ),  # cudaFuncAttributePreferredSharedMemoryCarveout
                0,
            )
            print("   Warning: Reset MaxDynamicSharedMemory")
        self.stream = checkCudaErrors(driver.cuStreamCreate(0))

    def free(self) -> None:
        if self.stream:
            checkCudaErrors(driver.cuStreamDestroy(self.stream))
        if self.module:
            checkCudaErrors(driver.cuModuleUnload(self.module))
        if self.context:
            checkCudaErrors(driver.cuCtxDestroy(self.context))

    def run(self, cuda_args: NDArray[np.uint64]) -> None:
        assert self.grid_size is not None
        assert self.block_size is not None
        if self.utf8_kernel is not None and self.utf8_grid_size is not None:
            assert self.utf8_block_size is not None
            checkCudaErrors(
                driver.cuLaunchKernel(
                    self.utf8_kernel,
                    self.utf8_grid_size[0],
                    self.utf8_grid_size[1],
                    self.utf8_grid_size[2],
                    self.utf8_block_size[0],
                    self.utf8_block_size[1],
                    self.utf8_block_size[2],
                    0,
                    self.stream,
                    cuda_args,
                    0,
                )
            )
        checkCudaErrors(
            driver.cuLaunchKernel(
                self.kernel,
                self.grid_size[0],  # grid x dim
                self.grid_size[1],  # grid y dim
                self.grid_size[2],  # grid z dim
                self.block_size[0],  # block x dim
                self.block_size[1],  # block y dim
                self.block_size[2],  # block z dim
                0,  # dynamic shared memory
                self.stream,  # stream
                cuda_args,  # kernel arguments
                0,  # extra (ignore)
            )
        )
        checkCudaErrors(driver.cuStreamSynchronize(self.stream))


class CUDA_Args:
    def __init__(self) -> None:
        self.args: list[tuple[NDArray[np.uint64], ...]] = []  # Refer to the variable in cuda_args to not release the memory
        self.kernel_args: list[NDArray[np.uint64]] = []
