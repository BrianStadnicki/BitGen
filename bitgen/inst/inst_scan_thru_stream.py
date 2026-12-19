from typing import Literal

from .inst import BsInst, BsInstType


class BsScanThruStream(BsInst):
    def __init__(self, operands: tuple[int, int], ret: int = 0, advance_first: bool = False) -> None:
        super().__init__(BsInstType.SCANTHRUSTREAM, operands, ret)
        self.n_operand = 2
        self.operand1: int = operands[0]
        self.operand2: int = operands[1]
        self.ret = ret
        self.advance_first: bool = advance_first

    # def lower_to_bitstream(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
    #     ret = self.get_var_name(var_map, self.ret)
    #     operand1 = self.get_var_name(var_map, self.operand1)
    #     operand2 = self.operand2
    #     operation = "bs_scan_thru_stream"
    #     code = f"{indent}{ret} = {operation}({operand1}, {operand2})"
    #     return code

    def lower_to_python(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.get_var_name(var_map, self.operand2)
        operation = "bs_scan_thru_stream"
        code = f"{indent}{ret} = {operation}({operand1}, {operand2})"
        return code

    def lower_to_torch(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.get_var_name(var_map, self.operand2)
        # operation = "bs_scan_thru_stream"
        code = f"{indent}{ret} = {self.operation}({operand1}, {operand2})"
        if self.comment != "":
            code += f" # {self.comment}"
        return code

    def get_torch_module(self) -> Literal["BSScanThru"]:
        return "BSScanThru"

    def lower_to_cuda(self, var_map: dict[int | str | tuple[int, ...], str] | None, indent: str = "", var_define_map: dict[int | str | tuple[int, ...], int] | None = None) -> str:
        super().lower_to_cuda(var_map, indent, var_define_map)
        ret = self.get_var_name_cuda(var_map, self.ret)
        operand1 = self.get_var_name_cuda(var_map, self.operand1)
        operand2 = self.get_var_name_cuda(var_map, self.operand2)
        operation = "bs_scan_thru_stream"
        adv_flag = "true" if self.advance_first else "false"
        code = f"{indent}{operation}({operand1}, {operand2}, {ret}, n_unit_basic, {adv_flag});"
        if self.comment != "":
            code += f" // {self.comment}"
        return code
