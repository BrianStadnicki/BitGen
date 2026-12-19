from .inst import BsInst, BsInstType


class BsStreamLoad(BsInst):
    def __init__(self, operands: tuple[int, ...], ret: int = 0) -> None:
        super().__init__(BsInstType.STREAMLOAD, operands, ret)
        self.n_operand = 1
        self.operand1: int = operands[0] if operands else -1
        self.ret = ret
        self.operation = "bs_stream_load"
        self.stream_index = ""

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
        if self.stream_index == "idx" or self.stream_index.startswith("idx "):
            # Treat EOF (bit 31 of word n_unit_basic) as a UTF-8 boundary so ScanTo(..., mIndexing_0) lands on EOF matches.
            oob_val = "((idx == n_unit_basic) ? 0x80000000U : 0U)" if ret == "mIndexing_0" else "0U"
            code = f"{indent}{self.ret_type}{ret} = (idx < n_unit_basic) ? {operand1}[{self.stream_index}] : {oob_val};"
        else:
            code = f"{indent}{self.ret_type}{ret} = {operand1}[{self.stream_index}];"
        if self.comment != "":
            code += f" // {self.comment}"
        return code
