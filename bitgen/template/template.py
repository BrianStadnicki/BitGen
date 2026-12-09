import re
import numpy as np
from numpy.typing import NDArray
import textwrap
import inspect

# bs_debug = True
bs_debug: bool = False


def print_callee_line_number() -> int:
    frame = inspect.currentframe()
    assert frame is not None and frame.f_back is not None and frame.f_back.f_back is not None
    caller_frame = frame.f_back.f_back
    line_number = caller_frame.f_lineno
    return line_number


def print_np_as_bs(data: NDArray[np.bool_]) -> None:
    binary_string = "".join(str(int(b)) for b in data[:64])
    wrapped = textwrap.wrap(binary_string, 8)
    formatted_binary = " ".join(wrapped)
    aligned = f"{formatted_binary: <10}"
    print(f"{aligned}")


def bs_match(input_stream: str, symbol_set_expr: str) -> NDArray[np.bool_]:
    result: NDArray[np.bool_] = np.zeros(len(input_stream) + 1, dtype=bool)
    for i, symbol in enumerate(input_stream):
        result[i] = bool(re.fullmatch(symbol_set_expr, symbol))
    return result


def bs_and(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.bool_]:
    r: NDArray[np.bool_] = np.logical_and(a, b)
    if bs_debug:
        print("bs_and:")
        print_np_as_bs(a)
        print_np_as_bs(b)
        print_np_as_bs(r)
    return r


def bs_or(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.bool_]:
    r: NDArray[np.bool_] = np.logical_or(a, b)
    if bs_debug:
        print("bs_or:")
        print_np_as_bs(a)
        print_np_as_bs(b)
        print_np_as_bs(r)
    return r


def bs_xor(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.bool_]:
    r: NDArray[np.bool_] = np.logical_xor(a, b)
    if bs_debug:
        print("bs_xor:")
        print_np_as_bs(a)
        print_np_as_bs(b)
        print_np_as_bs(r)
    return r


def bs_not(a: NDArray[np.bool_]) -> NDArray[np.bool_]:
    r: NDArray[np.bool_] = np.logical_not(a)
    if bs_debug:
        print("bs_not:")
        print_np_as_bs(a)
        print_np_as_bs(r)
    return r


def bs_advance(a: NDArray[np.bool_], n: int) -> NDArray[np.bool_]:
    r: NDArray[np.bool_] = np.zeros(len(a), dtype=bool)
    r[n:] = a[:-n]
    if bs_debug:
        print("bs_advance:")
        print_np_as_bs(a)
        print_np_as_bs(r)
    return r


def bs_full_adder(a: bool, b: bool, c: bool) -> tuple[bool, bool]:
    # FullAdder(A, B, C) = (A ⊕ B ⊕ C, (A ∧ B) ∨ (C ∧ (A ⊕ B)))
    s = a ^ b ^ c
    carry = (a & b) | (c & (a ^ b))
    return s, carry


def bs_add(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.bool_]:
    assert len(a) == len(b)
    carry = False
    for i in range(len(a)):
        bit_sum, carry = bs_full_adder(bool(a[i]), bool(b[i]), carry)
        a[i] = bit_sum
    return a


def bs_scan_thru(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.bool_]:
    # ScanThru(M, C) = (C + M) ∧ ~M
    m_plus_c = bs_add(a, b)
    not_m = bs_not(a)
    c_plus_m_and_not_m = bs_and(m_plus_c, not_m)
    return c_plus_m_and_not_m


def bs_match_star(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.bool_]:
    # MatchStar(M, C) = (((M ∧ C) + C) ⊕ C) ∨ M
    m_and_c = bs_and(a, b)
    m_and_c_plus_c = bs_add(m_and_c, b)
    m_and_c_plus_c_xor_c = bs_xor(m_and_c_plus_c, b)
    m_and_c_plus_c_xor_c_or_m = bs_or(m_and_c_plus_c_xor_c, a)
    return m_and_c_plus_c_xor_c_or_m


def bs_is_zero(a: NDArray[np.bool_]) -> bool:
    if bs_debug:
        print("bs_is_zero:")
        print_np_as_bs(a)
    return not bool(np.any(a))


def create_zeros(n: int) -> NDArray[np.bool_]:
    return np.zeros(n, dtype=bool)


def create_ones(n: int) -> NDArray[np.bool_]:
    return np.ones(n, dtype=bool)


def create_start(n: int) -> NDArray[np.bool_]:
    r: NDArray[np.bool_] = np.zeros(n, dtype=bool)
    r[0] = True
    return r


def transpose_byte_to_bitstream(input_stream: str) -> NDArray[np.bool_]:
    n_char = len(input_stream)
    basic_stream: NDArray[np.bool_] = np.zeros((8, n_char + 1), dtype=bool)
    # first bit to 8th bit
    for ch_id in range(n_char):
        ch = input_stream[ch_id]
        ch_ord = ord(ch)
        for bit_id in range(8):
            bit_value = bool(ch_ord & (1 << (7 - bit_id)))
            basic_stream[bit_id][ch_id] = bit_value
    return basic_stream
