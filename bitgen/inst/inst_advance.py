from typing import Literal

from .inst import BsInst, BsInstType
import bitgen.config as cfg


class BsAdvance(BsInst):
    def __init__(self, operands: tuple[int, int], ret: int = 0) -> None:
        super().__init__(BsInstType.ADVANCE, operands, ret)
        self.operation = "BSAdvanceRightFunctionSync" + ("_fs" if cfg.GLOBAL_CONFIG["funnelshift_r"] else "")
        self.n_operand = 2
        self.operand1: int = operands[0]
        self.operand2: int = int(operands[1])
        self.dymatic_offset: str | None = None
        self.ret = ret
        self.shared_adv_mem_offset: str = "0"
        self.carry_buf_offset: str | None = None
        self.use_warp_halo: bool = False
        self.warp_halo_carry_var: str | None = None

    def lower_to_bitstream(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.operand2
        code = f"{indent}{ret} = {self.operation}({operand1}, {operand2})"
        return code

    def lower_to_python(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.operand2
        code = f"{indent}{ret} = {self.operation}({operand1}, {operand2})"
        return code

    def lower_to_torch(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.operand2
        code = f"{indent}{ret} = {self.operation}({operand1}, {operand2})"
        if self.comment != "":
            code += f" # {self.comment}"
        return code

    def get_torch_module(self) -> Literal["BSAdvance"]:
        return "BSAdvance"

    def lower_to_cuda(self, var_map: dict[int | str | tuple[int, ...], str] | None, indent: str = "", var_define_map: dict[int | str | tuple[int, ...], int] | None = None) -> str:
        super().lower_to_cuda(var_map, indent, var_define_map)
        ret = self.get_var_name_cuda(var_map, self.ret)
        operand1 = self.get_var_name_cuda(var_map, self.operand1)
        operand2: int | str
        if self.dymatic_offset:
            operand2 = f"{self.dymatic_offset} + {self.operand2}"
        else:
            operand2 = self.operand2
        if self.operation == "BSAdvanceLeftStream":
            code = f"{indent}{self.ret_type}{ret} = BSAdvanceLeftStream(tmp_streams, idx, n_unit_basic, {operand2});"
        elif self.use_warp_halo:
            if self.warp_halo_carry_var is not None:
                code = f"{indent}{self.ret_type}{ret} = BSAdvanceRight1_warp_carry({operand1}, {self.warp_halo_carry_var});"
            else:
                code = f"{indent}{self.ret_type}{ret} = BSAdvanceRight1_warp({operand1});"
        elif self.carry_buf_offset is not None:
            code = f"{indent}{self.ret_type}{ret} = BSAdvanceRight1_shfl_db({operand1}, advance_memory + {self.carry_buf_offset});"
        else:
            code = f"{indent}{self.ret_type}{ret} = {self.operation}({operand1}, {operand2}, advance_memory + {self.shared_adv_mem_offset});"
        if self.comment != "":
            code += f" // {self.comment}"
        return code
