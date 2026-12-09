from typing import Literal

from .inst import BsInst, BsInstType


class BsNot(BsInst):
    def __init__(self, operands: tuple[int, ...], ret: int = 0) -> None:
        super().__init__(BsInstType.NOT, operands, ret)
        self.n_operand = 1
        self.operand1: int = operands[0]
        self.ret = ret

    def lower_to_bitstream(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        code = f"{indent}{ret} = ~{operand1}"
        return code

    def lower_to_python(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operation = "bs_not"
        code = f"{indent}{ret} = {operation}({operand1})"
        return code
    
    def lower_to_torch(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        # operation = "bs_not"
        code = f"{indent}{ret} = {self.operation}({operand1})"
        if self.comment != "":
            code += f" # {self.comment}"
        return code
    
    def get_torch_module(self) -> Literal["BSNot"]:
        return "BSNot"

    def lower_to_cuda(self, var_map: dict[int | str | tuple[int, ...], str] | None, indent: str = "", var_define_map: dict[int | str | tuple[int, ...], int] | None = None) -> str:
        super().lower_to_cuda(var_map, indent, var_define_map)
        ret = self.get_var_name_cuda(var_map, self.ret)
        operand1 = self.get_var_name_cuda(var_map, self.operand1)
        operation = "bs_not"
        code = f"{indent}{self.ret_type}{ret} = {operation}({operand1});"
        if self.comment != "":
            code += f" // {self.comment}"
        return code
