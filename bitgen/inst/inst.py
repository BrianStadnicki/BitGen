from enum import Enum
import copy
import math
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    from .inst_advance import BsAdvance
    from .inst_block import BsBlock

from .. import config as cfg

type VarKey = int | str | tuple[int, ...]
type VarNameMap = dict[VarKey, str]
type VarDefineMap = dict[VarKey, int]
type OperandValue = int | str | tuple[int, ...] | "BsBlock" | list["BsInst"] | "BsInst" | None


class BsInstType(Enum):
    AND = 0
    OR = 1
    NOT = 2
    XOR = 3
    ADD = 4
    MATCHSTAR = 5
    SCANTHRU = 6
    ASSIGN = 7
    SEL = 8
    IF = 9
    WHILE = 10
    ADVANCE = 11
    TERNARY = 12
    MATCH = 13
    CALL = 14
    BLOCK = 15
    STATE = 16
    GRAPHBREAK = 17
    STREAMSTORE = 18
    STREAMLOAD = 19
    STREAMDEFINE = 20
    SCANTHRUSTREAM = 21
    STR = 22
    INFILE = 23
    TERMINATEAT = 24
    ATEOF = 25
    INCLUSIVESPAN = 26
    LOOKAHEAD = 27
    REPEAT = 28
    PASS = 29


class BsInst:
    def __init__(
        self,
        inst_type: BsInstType,
        operands: tuple[OperandValue, ...],
        ret: int | tuple[int, ...],
    ) -> None:
        self.type: BsInstType = inst_type
        self.operands: tuple[OperandValue, ...] = operands
        self.ret: int | tuple[int, ...] = ret
        self.ret_type: str = "uint32_t "
        self.operation: str = ""
        self.comment: str = ""
        self.n_operand: int = 0
        self.stream_index: str = ""

    def get_var_name(self, var_map: VarNameMap, operand: VarKey) -> VarKey:
        operandname: VarKey = var_map[operand] if operand in var_map else operand
        if operandname == "output.matches":
            return "bs_result"
        if operandname == "0":
            raise NotImplementedError("0 should be replaced by create_zeros")
        if operandname == "1":
            raise NotImplementedError("1 should be replaced by create_ones")
        return operandname

    def get_var_name_cuda(self, var_map: VarNameMap | None, operand: VarKey) -> VarKey:
        if var_map is None:
            return operand
        operandname: VarKey = var_map[operand] if operand in var_map else operand
        if operandname == "input_stream":
            # operation on global input_stream will be replaced by local input_stream_unit
            return "input_stream_unit"
        if operandname == "bs_result":
            # operation on global bs_result will be replaced by local bs_result_unit
            return "bs_result_unit"
        if operandname == "output.matches":
            return "bs_result_unit"
        if operandname == "0":
            return "0U"
        if operandname == "1":
            return "0xFFFFFFFF"
        if operandname and operandname[0].isdigit():
            return f"v_{operandname}"
        return operandname

    def update_var_define_map(self, ret: int | tuple[int, ...], var_define_map: VarDefineMap) -> bool:
        if ret in var_define_map:
            var_define_map[ret] += 1
            self.ret_type = ""
            return False
        else:
            var_define_map[ret] = 1
            self.ret_type = "uint32_t "
            return True

    def lower_to_cuda(
        self,
        var_map: VarNameMap | None,
        indent: str = "",
        var_define_map: VarDefineMap | None = None,
    ) -> str:
        if var_define_map is not None:
            self.update_var_define_map(self.ret, var_define_map)
        return ""

    def __str__(self) -> str:
        return f"({self.__class__.__name__}: {self.operands} -> {self.ret})"

    def __repr__(self) -> str:
        return f"({self.__class__.__name__}: {self.operands} -> {self.ret})"
    
    def deepcopy(self) -> Self:
        return copy.deepcopy(self)

    def lower_to_bitstream(self, var_map: VarNameMap, indent: str = "") -> str:
        return ""

    def lower_to_python(self, var_map: VarNameMap, indent: str = "") -> str:
        return ""

    def lower_to_torch(self, var_map: VarNameMap, indent: str = "") -> str:
        return ""


def get_max_advance_offset(insts: list[BsInst]) -> int:
    max_advance_offset = 0
    if cfg.GLOBAL_CONFIG["pass_cc_advanced"]:
        for inst in insts:
            if inst.type == BsInstType.ADVANCE:
                max_advance_offset = max(max_advance_offset, cast("BsAdvance", inst).operand2)
    else:
        for inst in insts:
            if inst.type == BsInstType.ADVANCE:
                max_advance_offset += cast("BsAdvance", inst).operand2
    if max_advance_offset != 0:
        max_advance_offset = math.ceil(max_advance_offset / 32)
    return max_advance_offset

