from typing import Literal

from .inst import BsInst, BsInstType


class BsSel(BsInst):
    def __init__(self, operands: tuple[int, int], condition: int, ret: int = 0) -> None:
        super().__init__(BsInstType.SEL, operands, ret)
        self.n_operand = 2
        self.operand1: int = operands[0]
        self.operand2: int = operands[1]
        self.condition: int = condition
        self.ret = ret

    # def lower_to_bitstream(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
    #     ret = self.get_var_name(var_map, self.ret)
    #     operand1 = self.get_var_name(var_map, self.operand1)
    #     code = f"{indent}{ret} = {operand1}"
    #     return code

    def lower_to_python(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        code = f"{indent}{ret} = {operand1}"
        return code

    def lower_to_torch(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        condition = self.get_var_name(var_map, self.condition)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.get_var_name(var_map, self.operand2)
        codes = [
            f"{indent}not_{condition} = torch.bitwise_not({condition})",
            f"{indent}mask_{operand1} = torch.bitwise_and({condition}, {operand1})",
            f"{indent}mask_{operand2} = torch.bitwise_and(not_{condition}, {operand2})",
            f"{indent}{ret} = torch.bitwise_or(mask_{operand1}, mask_{operand2})",
        ]
        code = "\n".join(codes)
        return code

    def get_torch_module(self) -> Literal["BSSel"]:
        return "BSSel"

    def lower_to_cuda(self, var_map: dict[int | str | tuple[int, ...], str] | None, indent: str = "", var_define_map: dict[int | str | tuple[int, ...], int] | None = None) -> str:
        super().lower_to_cuda(var_map, indent, var_define_map)
        ret = self.get_var_name_cuda(var_map, self.ret)
        condition = self.get_var_name_cuda(var_map, self.condition)
        operand1 = self.get_var_name_cuda(var_map, self.operand1)
        operand2 = self.get_var_name_cuda(var_map, self.operand2)
        codes = [
            f"{indent}{self.ret_type}sel_{ret}_not_{condition} = ~{condition};",
            f"{indent}{self.ret_type}sel_{ret}_mask_{operand1} = {condition} & {operand1};",
            f"{indent}{self.ret_type}sel_{ret}_mask_{operand2} = sel_{ret}_not_{condition} & {operand2};",
            f"{indent}{self.ret_type}{ret} = sel_{ret}_mask_{operand1} | sel_{ret}_mask_{operand2};",
        ]
        code = "\n".join(codes)
        if self.comment != "":
            code += f" // {self.comment}"
        return code
