from .inst import BsInst, BsInstType


class BsStreamStore(BsInst):
    def __init__(self, operands: tuple[int, ...], ret: int = -1) -> None:
        super().__init__(BsInstType.STREAMSTORE, operands, ret)
        self.n_operand = 1
        self.operand1: int = operands[0]
        self.ret = ret
        self.stream_index = ""
        self.operation = "bs_stream_store"
        self.use_or: bool = False
        self.use_atomic_or: bool = False
        self.warp_halo: bool = False
        self.warp_halo_lanes: int = 1
        self.chunk_guard: bool = False

    def lower_to_bitstream(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        code = f"{indent}{self.operation}"
        return code

    def lower_to_python(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        return ""

    def lower_to_torch(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        return ""

    def lower_to_cuda(self, var_map: dict[int | str | tuple[int, ...], str] | None, indent: str = "", var_define_map: dict[int | str | tuple[int, ...], int] | None = None) -> str:
        super().lower_to_cuda(var_map, indent, var_define_map)
        ret = self.get_var_name_cuda(var_map, self.ret)
        operand1 = self.get_var_name_cuda(var_map, self.operand1)
        if self.use_atomic_or:
            code = f"{indent}atomicOr(&{ret}[{self.stream_index}], {operand1});"
        elif self.use_or:
            if self.chunk_guard and self.stream_index == "idx":
                code = f"{indent}if (idx >= _chunk_start && (idx < _chunk_end || (idx == n_unit_basic && _chunk_end == n_unit_basic))) {{ {ret}[{self.stream_index}] |= {operand1}; }}"
            elif self.stream_index == "idx" and ret != "bs_result_stream":
                # Intermediate tmp_streams slices are n_unit_basic words wide; guard against clobbering the next slice's word 0.
                code = f"{indent}if (idx < n_unit_basic) {{ {ret}[{self.stream_index}] |= {operand1}; }}"
            else:
                code = f"{indent}{ret}[{self.stream_index}] |= {operand1};"
        else:
            if self.stream_index == "idx":
                # Allow the final chunk to write the extra EOF word at idx == n_unit_basic.
                chunk_cond = " && idx >= _chunk_start && (idx < _chunk_end || (idx == n_unit_basic && _chunk_end == n_unit_basic))" if self.chunk_guard else ""
                if ret != "bs_result_stream":
                    chunk_cond = f" && idx < n_unit_basic{chunk_cond}"
                if self.warp_halo:
                    if self.warp_halo_lanes <= 1:
                        lane_cond = "idx == 0U || (threadIdx.x & 31U) > 0U"
                    else:
                        lane_cond = f"idx < {self.warp_halo_lanes}U || (threadIdx.x & 31U) >= {self.warp_halo_lanes}U"
                    code = f"{indent}if (({lane_cond}){chunk_cond}) {{ {self.ret_type}{ret}[{self.stream_index}] = {operand1}; }}"
                else:
                    code = f"{indent}if (threadIdx.x >= _store_offset{chunk_cond}) {{ {self.ret_type}{ret}[{self.stream_index}] = {operand1}; }}"
            else:
                code = f"{indent}{self.ret_type}{ret}[{self.stream_index}] = {operand1};"
        if self.comment != "":
            code += f" // {self.comment}"
        return code
