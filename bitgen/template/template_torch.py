from collections.abc import Callable, Mapping
import re
import textwrap
import inspect
import math
import os
import shutil
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.profiler

import triton
import triton.language as tl

from bitgen.cudabitgen import cub_exclusive_scan

if TYPE_CHECKING:
    class KernelGenerated(nn.Module):
        def __init__(self, n_char: int) -> None: ...
        def forward(
            self, basic_stream: torch.Tensor, result: torch.Tensor | None = None
        ) -> torch.Tensor: ...


def test_print() -> None:
    print("test")


def safe_copy(file_path: str, out_dir: str, dst: str | None = None) -> None:
    is_dir = os.path.isdir(file_path)
    copy: Callable[[str, str], Any] = shutil.copytree if is_dir else shutil.copy
    name = dst or os.path.basename(file_path)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    if not os.path.exists(os.path.join(out_dir, name)):
        copy(file_path, os.path.join(out_dir, name))
    else:
        base, extension = os.path.splitext(name)
        i = 1
        while os.path.exists(
            os.path.join(out_dir, "{}_{}{}".format(base, i, extension))
        ):
            i += 1
        copy(file_path, os.path.join(out_dir, "{}_{}{}".format(base, i, extension)))


def load_input_stream(input_path: str) -> bytes:
    with open(input_path, "rb") as f:
        input_stream = f.read()
        return input_stream


def print_callee_line_number() -> int:
    frame = inspect.currentframe()
    assert frame is not None and frame.f_back is not None and frame.f_back.f_back is not None
    caller_frame = frame.f_back.f_back
    line_number = caller_frame.f_lineno
    return line_number


def print_np_as_bs(data: NDArray[Any]) -> None:
    binary_string = "".join(str(int(b)) for b in data[:64])
    wrapped = textwrap.wrap(binary_string, 8)
    formatted_binary = " ".join(wrapped)
    aligned = f"{formatted_binary: <10}"
    print(f"{aligned}")


def print_ts_as_bs(
    data: torch.Tensor,
    start_bit_id: int = 0,
    max_bit_len: int = 64,
    msg: str | None = None,
) -> None:
    assert isinstance(data, torch.Tensor)
    assert data.dim() == 1
    datasize = data.element_size() * 8

    start_byte_id = math.floor(start_bit_id / 8)
    max_len = min(int(max_bit_len / 8), len(data) - start_byte_id)

    binary_string = "".join(
        format(int(b.item()), f"0{datasize}b")
        for b in data[start_byte_id : start_byte_id + max_len]
    )
    wrapped = textwrap.wrap(binary_string, 8)
    formatted_binary = " ".join(wrapped)
    aligned = f"{formatted_binary: <10}"  # Left-aligned and fill to 10 characters
    if msg is not None:
        print(f"{msg:<32}{aligned}")
    else:
        print(f"{aligned}")


def bs_match(input_stream: str, symbol_set_expr: str) -> torch.Tensor:
    result = torch.zeros(len(input_stream) + 1, dtype=torch.uint8)
    for i, symbol in enumerate(input_stream):
        result[i] = int(re.fullmatch(symbol_set_expr, symbol) is not None)
    return result


class BSNot(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        r = torch.bitwise_not(a)
        return r


class BSAnd(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        r = torch.bitwise_and(a, b)
        return r


class BSOr(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        r = torch.bitwise_or(a, b)
        return r


class BSXor(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        r = torch.bitwise_xor(a, b)
        return r


class BSSel(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def _advance(X: Any, n_elements: Any, BLOCK_M: tl.constexpr) -> None:
    pid = tl.program_id(0)
    offset = pid * BLOCK_M
    range_m = tl.arange(0, BLOCK_M)
    x = tl.load(X + offset + range_m)
    x = x + 1
    tl.store(X + offset + range_m, x)


advance: Any = triton.jit(_advance)


class BSAdvance(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor, n: int) -> torch.Tensor:
        assert a.dtype == torch.uint8
        assert n > 0
        assert len(a) > 0
        if n > 7:
            n = n % 8
            n_roll = math.ceil(n / 8)
            a[:n_roll] = 0
            a = torch.roll(a, shifts=n_roll, dims=0)
        if n == 0:
            return a

        # Extract the carry bits by shifting left (8 - n)
        carry = a << (8 - n)
        # Shift the original tensor right by n bits
        r = a >> n
        # To handle carry-over, shift the carry bits to the next byte
        carry_shifted = torch.roll(carry, shifts=1, dims=0)
        carry_shifted[0] = 0  # No carry for the last byte
        r |= carry_shifted
        return r


def BSAdvanceRightFunction(a: torch.Tensor, n: int) -> torch.Tensor:
    assert a.dtype == torch.uint8
    assert n > 0
    assert len(a) > 0
    if n > 7:
        n = n % 8
        n_roll = math.ceil(n / 8)
        a[:n_roll] = 0
        a = torch.roll(a, shifts=n_roll, dims=0)
    if n == 0:
        return a

    # Extract the carry bits by shifting left (8 - n)
    carry = a << (8 - n)
    # Shift the original tensor right by n bits
    r = a >> n
    # To handle carry-over, shift the carry bits to the next byte
    carry_shifted = torch.roll(carry, shifts=1, dims=0)
    carry_shifted[0] = 0  # No carry for the last byte
    r |= carry_shifted
    return r


def BSAdvanceLeftFunction(a: torch.Tensor, n: int) -> torch.Tensor:
    assert a.dtype == torch.uint8
    assert n > 0
    assert len(a) > 0

    if n > 7:
        n = n % 8
        n_roll = math.ceil(n / 8)
        a[:n_roll] = 0
        a = torch.roll(a, shifts=0 - n_roll, dims=0)

    if n == 0:
        return a

    carry = a >> (8 - n)
    r = a << n
    carry[0] = 0x00
    carry_shifted = torch.roll(carry, shifts=-1, dims=0)
    r |= carry_shifted
    return r


def BSRollLeftFunction(a: torch.Tensor, n: int) -> torch.Tensor:
    assert a.dtype == torch.uint8
    assert n > 0
    assert len(a) > 0

    if n > 7:
        n = n % 8
        n_roll = math.ceil(n / 8)
        a = torch.roll(a, shifts=0 - n_roll, dims=0)

    if n == 0:
        return a

    carry = a >> (8 - n)
    r = a << n
    carry_shifted = torch.roll(carry, shifts=-1, dims=0)
    r |= carry_shifted
    return r


def BSRollRightFunction(a: torch.Tensor, n: int) -> torch.Tensor:
    assert a.dtype == torch.uint8
    assert n > 0
    assert len(a) > 0

    if n > 7:
        n = n % 8
        n_roll = math.ceil(n / 8)
        a = torch.roll(a, shifts=n_roll, dims=0)

    if n == 0:
        return a

    carry = a << (8 - n)
    r = a >> n
    carry_shifted = torch.roll(carry, shifts=1, dims=0)
    r |= carry_shifted
    return r


@torch.compile
def brev(x: torch.Tensor) -> torch.Tensor:
    bits = 8
    mask = 2 ** torch.arange(bits, device=x.device, dtype=x.dtype)
    mask_rev = mask.flip(0).byte()
    b = x.unsqueeze(-1).bitwise_and(mask).ne(0).byte()
    b = b.matmul(mask_rev)
    return b


class BSAdd(nn.Module):
    def __init__(self, block_size: int = 1024) -> None:
        super().__init__()
        self.block_size: int = block_size

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:

        assert (
            a.dtype == torch.uint8 and b.dtype == torch.uint8
        ), "Inputs must be uint8 tensors"
        assert a.shape == b.shape, "Input tensors must have the same shape"
        a = brev(a)
        b = brev(b)
        c = torch.add(a, b)
        carry = c < a
        max_bits = c == 0xFF
        max_carry = max_bits * 2 + carry
        max_carry = max_carry.to(torch.uint8)
        cub_exclusive_scan(max_carry)
        result = max_carry + c
        result = result.to(torch.uint8)
        result = brev(result)
        return result


class BSAddOriginal(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        assert len(a) == len(b)
        size = a.size(0)
        result = torch.zeros(size, dtype=torch.uint8, device=a.device)
        carry: int | torch.Tensor = 0
        for i in range(size):
            result[i] = a[i] + b[i] + carry
            carry = result[i] < a[i]
        return result


class BSScanThru(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bs_add = BSAdd()
        self.bs_not = BSNot()
        self.bs_and = BSAnd()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # ScanThru(M, C) = (C + M) ∧ ~C
        m_plus_c: torch.Tensor = self.bs_add(a, b)
        not_c: torch.Tensor = self.bs_not(b)
        c_plus_m_and_not_c: torch.Tensor = self.bs_and(m_plus_c, not_c)
        return c_plus_m_and_not_c


class BSMatchStar(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bs_and = BSAnd()
        self.bs_add = BSAdd()
        self.bs_xor = BSXor()
        self.bs_or = BSOr()

    # TODO(tge): onnx failed
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # MatchStar(M, C) = (((M ∧ C) + C) ⊕ C) ∨ M
        m_and_c: torch.Tensor = self.bs_and(a, b)
        m_and_c_plus_c: torch.Tensor = self.bs_add(m_and_c, b)
        m_and_c_plus_c_xor_c: torch.Tensor = self.bs_xor(m_and_c_plus_c, b)
        m_and_c_plus_c_xor_c_or_m: torch.Tensor = self.bs_or(m_and_c_plus_c_xor_c, a)
        return m_and_c_plus_c_xor_c_or_m


class BSIsZero(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a: torch.Tensor) -> bool:
        return not bool(torch.any(a))


class CreateZeros(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, n: int) -> torch.Tensor:
        return torch.zeros(n, dtype=torch.uint8)


class CreateOnes(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, n: int) -> torch.Tensor:
        return torch.ones(n, dtype=torch.uint8)


class CreateStart(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, n: int) -> torch.Tensor:
        r = torch.zeros(n, dtype=torch.uint8)
        r[0] = True
        return r


def bs_is_zero(a: torch.Tensor) -> bool:
    return not bool(torch.any(a))


def create_zeros(n: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    n = math.ceil(n / 8)
    return torch.zeros(n, dtype=torch.uint8, device=device)


def create_ones(n: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    n = math.ceil(n / 8)
    return torch.ones(n, dtype=torch.uint8, device=device)


def create_start(n: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    n = math.ceil(n / 8)
    r = torch.zeros(n, dtype=torch.uint8, device=device)
    r[0] = True
    return r


def export_onnx(basic_stream_tesnor: torch.Tensor, n_char: int) -> None:
    model: nn.Module = KernelGenerated(basic_stream_tesnor.size(1))
    model.eval()
    scripted_model: Any = torch.jit.script(model)
    onnx_path = "code_generated.onnx"
    torch.onnx.export(
        model=scripted_model,
        args=(basic_stream_tesnor,),
        input_names=["basic_stream"],
        output_names=["bs_result"],
        f=onnx_path,
        opset_version=20,
    )
    print(f"Exported onnx model to: {onnx_path}")


layer_counter: int = 0


def print_layer_tensor(
    model: nn.Module, start_bit_id: int = 0, enable: bool = True
) -> None:
    # Hook function
    def print_tensor_hook(
        name: str,
    ) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        def hook(module: nn.Module, input: tuple[Any, ...], output: Any) -> None:
            global layer_counter
            try:
                # Get the calling frame
                frame = inspect.currentframe()
                source_file: str = "Unknown"
                line_number: int | str = "Unknown"
                while frame is not None:
                    frame = frame.f_back
                    # Look for a frame from the current module
                    if frame is not None and frame.f_code.co_name == "forward":
                        source_file = frame.f_code.co_filename
                        line_number = frame.f_lineno
                        break
                print(f"{layer_counter} Layer Name: {name}")
                print(f"Defined in: {source_file}:{line_number}")
            except Exception:
                print(f"{layer_counter} Layer Name: {name}")
                print("Source file and line number not available.")
            # Print input tensors
            layer_counter += 1
            for i, ts in enumerate(input):
                if isinstance(ts, torch.Tensor):
                    print_ts_as_bs(
                        ts, start_bit_id=start_bit_id, msg=f"Input[{i}] {ts.shape}:"
                    )
                else:
                    print(f"Input[{i}]: {ts}")
            # Print output tensor
            if isinstance(output, torch.Tensor):
                print_ts_as_bs(
                    output, start_bit_id=start_bit_id, msg=f"Output: {output.shape}"
                )
            print("-" * 50)

        return hook

    if enable:
        # Register hooks for computation layers only
        for name, layer in model.named_modules():
            if len(list(layer.children())) == 0:
                layer.register_forward_hook(print_tensor_hook(name))


def print_layer_zeros(model: nn.Module, enable: bool = True) -> None:
    # Hook function
    def print_tensor_zeros(
        name: str,
    ) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        def hook(module: nn.Module, input: tuple[Any, ...], output: Any) -> None:
            try:
                # Get the calling frame
                frame = inspect.currentframe()
                source_file: str = "Unknown"
                line_number: int | str = "Unknown"
                while frame is not None:
                    frame = frame.f_back
                    # Look for a frame from the current module
                    if frame is not None and frame.f_code.co_name == "forward":
                        source_file = frame.f_code.co_filename
                        line_number = frame.f_lineno
                        break
                print(f"Layer Name: {name}")
                print(f"Defined in: {source_file}:{line_number}")
            except Exception:
                print(f"Layer Name: {name}")
                print("Source file and line number not available.")
            # Print input tensors
            for i, ts in enumerate(input):
                if isinstance(ts, torch.Tensor):
                    nonzeros = torch.count_nonzero(ts)
                    percent = nonzeros / ts.numel() * 100
                    print(f"input[{i}] shape: {ts.shape}, nonzeros: {percent:.2f} %")

            if isinstance(output, torch.Tensor):
                nonzeros = torch.count_nonzero(output)
                percent = nonzeros / output.numel() * 100
                print(f"output shape: {output.shape}, nonzeros: {percent:.2f} %, count: {nonzeros}")

        return hook

    if enable:
        # Register hooks for computation layers only
        for name, layer in model.named_modules():
            if len(list(layer.children())) == 0:
                layer.register_forward_hook(print_tensor_zeros(name))


def init_kernel(
    regex_func_num: int,
    input_stream_tensor: torch.Tensor,
    basic_stream_tensor: torch.Tensor | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[None, None, None, Callable[[torch.Tensor], torch.Tensor], None]:
    if cfg is None:
        cfg = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_debug_torch = bool(cfg.get("debug_torch", False))
    cfg_print_bitstream = bool(cfg.get("print_bitstream", False))
    cfg_torch_compile = bool(cfg.get("torch_compile", False))

    # Model
    n_char = input_stream_tensor.size(0)
    model: Any = KernelGenerated(n_char)

    torch._dynamo.reset()
    if cfg_debug_torch:
        torch._inductor.config.force_disable_caches = True
        torch._dynamo.config.debug_dir_root = os.path.join(
            os.environ["BITGEN_ROOT"], "debug"
        )
        safe_copy(os.path.abspath(__file__), torch._dynamo.utils.get_debug_dir())

    options: dict[str, Any] = {
        "max_autotune": True,
        "coordinate_descent_tuning": False,
        "triton.cudagraphs": False,
        "epilogue_fusion": False,
        "trace.enabled": cfg_debug_torch,
        "trace.graph_diagram": cfg_debug_torch,
    }

    if cfg_torch_compile:
        model = torch.compile(
            model,
            dynamic=False,
            backend="inductor",
            options=options,
        )

    model = model.to(device)
    model.eval()

    # Input
    if basic_stream_tensor is None:
        raise NotImplementedError("basic_stream_tensor must be provided")

    if cfg_print_bitstream:
        print_ts_as_bs(input_stream_tensor, msg="input:")
        for i in range(8):
            print_ts_as_bs(basic_stream_tensor[i], msg=f"basis[{i}]:")

    def run_torch(stream_tensor: torch.Tensor) -> torch.Tensor:
        split_num = stream_tensor.size(0)
        multi_num = stream_tensor.size(1)
        assert split_num == 1
        results_list: list[torch.Tensor] = []
        for i in range(split_num):
            for j in range(multi_num):
                # Process multi input serially
                result: torch.Tensor = model(stream_tensor[i, j])
                results_list.append(result)
        results = torch.cat(results_list, dim=0)
        return results

    assert basic_stream_tensor.dim() == 4
    return None, None, None, run_torch, None

# def exec_kernel(
#     input_stream_tensor,
#     basic_stream_tensor=None,
#     cuda_stream=None,
#     cfg={}
# ):


#     # # Warmup
#     # if device.type == "cuda":
#     #     torch.cuda.synchronize()
#     # with torch.no_grad():
#     #     for _ in range(cfg_warmup_iters):

#     #         _ = run_func(basic_stream_tensor)
#     #         if device.type == "cuda":
#     #             torch.cuda.synchronize()

#     # Run
#     with torch.no_grad():
#         for _ in range(cfg_exec_iters):
#             with global_timer.time("run_regex"):
#                 result = run_func(basic_stream_tensor)
#     return


#     # Profile
#     if cfg_profile:
#         with torch.profiler.profile(
#             activities=[
#                 torch.profiler.ProfilerActivity.CPU,
#                 torch.profiler.ProfilerActivity.CUDA,
#             ],
#             on_trace_ready=torch.profiler.tensorboard_trace_handler('./profiler'),
#             record_shapes=True,
#             with_stack=True,
#         ) as prof:
#             with torch.no_grad():
#                 _ = run_func(basic_stream_tensor)
#         print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
#         # prof.export_chrome_trace("trace.json")

#     # # export_onnx(basic_stream_tensor, n_char)
#     # print_layer_tensor(model, start_bit_id=cfg_print_bit_start, enable=cfg_print_bitstream)
#     # print_layer_zeros(model, enable=cfg_print_zeros)

#     # # explanation = torch._dynamo.explain(model, basic_stream_tensor)
#     # # print(explanation)
#     # with torch.no_grad():
#     #     result = run_func(basic_stream_tensor)
#     # result = result.cpu().numpy()
#     # result = Bitstream(result)
#     # global layer_counter
#     # if cfg_print_bitstream:
#     #     global_timer.append_data("run_regex", "inst_count", layer_counter)
#     # layer_counter = 0
#     # input_size = basic_stream_tensor.numel() / 1024 / 1024  # MB
#     # global_timer.append_data("run_regex", "input_size", input_size)
#     # avg_duration = global_timer.get_value("run_regex", "avg_duration")
#     # throughput = input_size / avg_duration * 1024  # MB/s
#     # global_timer.append_data("run_regex", "throughput", throughput)
#     # global_timer.append_data("run_regex", "count", result.get_count())
#     # return result
