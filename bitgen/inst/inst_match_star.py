from typing import Literal, cast

from .inst import BsInst, BsInstType
from bitgen.inst.inst_and import BsAnd
from bitgen.inst.inst_or import BsOr
from bitgen.inst.inst_xor import BsXor
from bitgen.inst.inst_add import BsAdd


class BsMatchStar(BsInst):
    def __init__(self, operands: tuple[int, int], ret: int = 0) -> None:
        super().__init__(BsInstType.MATCHSTAR, operands, ret)
        self.n_operand = 2
        self.operand1: int = operands[0]
        self.operand2: int = operands[1]
        self.ret = ret

    def lower_to_bitstream(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.operand2
        operation = "bs_match_star"
        code = f"{indent}{ret} = {operation}({operand1}, {operand2})"
        return code

    def lower_to_python(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.get_var_name(var_map, self.operand2)
        operation = "bs_match_star"
        code = f"{indent}{ret} = {operation}({operand1}, {operand2})"
        return code
    
    def lower_to_torch(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        ret = self.get_var_name(var_map, self.ret)
        operand1 = self.get_var_name(var_map, self.operand1)
        operand2 = self.get_var_name(var_map, self.operand2)
        # operation = "bs_match_star"
        code = f"{indent}{ret} = {self.operation}({operand1}, {operand2})"
        if self.comment != "":
            code += f" # {self.comment}"
        return code
    
    def get_torch_module(self) -> Literal["BSMatchStar"]:
        return "BSMatchStar"

    def lower_to_cuda(self, var_map: dict[int | str | tuple[int, ...], str] | None, indent: str = "", var_define_map: dict[int | str | tuple[int, ...], int] | None = None) -> str:
        assert var_define_map != None
        assert var_map != None


        var_define_map_copy = var_define_map.copy()
        super().lower_to_cuda(var_map, indent, var_define_map)
        ret = self.get_var_name_cuda(var_map, self.ret)

        var_t0: int = cast(int, self.add_new_var(var_map, f"{ret}_match_star_t0"))
        var_t1: int = cast(int, self.add_new_var(var_map, f"{ret}_match_star_t1"))
        var_t2: int = cast(int, self.add_new_var(var_map, f"{ret}_match_star_t2"))

        insts: list[BsInst] = [
            BsAnd((self.operand1, self.operand2), var_t0),
            BsAdd((var_t0, self.operand2), var_t1),
            BsXor((var_t1, self.operand2), var_t2),
            BsOr((var_t2, self.operand1), self.ret), # type: ignore
        ]

        code = ""
        for inst in insts:
            code += inst.lower_to_cuda(var_map, indent, var_define_map_copy) + "\n"

        if self.comment != "":
            code += f" // {self.comment}"
        return code

    def add_new_var(self, var_name_map: dict[int | str | tuple[int, ...], str], var_name: str) -> int | str | tuple[int, ...]:
            # Found existing var_id
            if var_name in var_name_map.values():
                for var_id, name in var_name_map.items():
                    if name == var_name:
                        return var_id
            # Add new var_id
            new_var_id = len(var_name_map)
            var_name_map[new_var_id] = var_name
            return new_var_id
