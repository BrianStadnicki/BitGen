from ..inst import (
    BsAdd,
    BsAdvance,
    BsAnd,
    BsAssign,
    BsInst,
    BsInstType,
    BsMatch,
    BsMatchStar,
    BsNot,
    BsOr,
    BsScanThru,
    BsScanThruStream,
    BsSel,
    BsStreamDefine,
    BsStreamLoad,
    BsStreamStore,
    BsXor,
    VarNameMap,
)

UnaryIntInst = (BsNot, BsStreamDefine, BsStreamLoad, BsStreamStore)
BinaryIntInst = (
    BsAnd,
    BsOr,
    BsXor,
    BsAdd,
    BsAdvance,
    BsMatchStar,
    BsScanThru,
    BsScanThruStream,
    BsSel,
)


class remove_alias_pass:
    def __init__(self) -> None:
        self.pass_name: str = "remove_alias"
        self.define_pos: dict[int | tuple[int, ...], int] = {}  # var_id -> inst_id
        self.alias: dict[int | tuple[int, ...], int] = {}  # alias -> defined_var_id

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        new_insts: list[BsInst | None] = list(insts)
        for inst_id, inst in enumerate(insts):
            # Update define position
            if inst.type == BsInstType.WHILE:
                continue
            self.define_pos[inst.ret] = inst_id
            if isinstance(inst, BsAssign):
                ret_name = var_name_map[inst.ret]
                if ret_name == "output.matches" or ret_name.startswith(  # result
                    "basis"
                ):  # basic stream
                    operand = inst.operand1
                    if isinstance(operand, (int, tuple)) and operand in self.alias:
                        target = new_insts[inst_id]
                        if isinstance(target, BsAssign):
                            target.operand1 = self.alias[operand]
                            target.operands = (self.alias[operand],)
                    continue
                # while
                if ret_name.startswith("test") or ret_name.startswith("accum"):
                    operand = inst.operand1
                    if isinstance(operand, (int, tuple)) and operand in self.alias:
                        target = new_insts[inst_id]
                        if isinstance(target, BsAssign):
                            target.operand1 = self.alias[operand]
                            target.operands = (self.alias[operand],)
                    continue
                op1 = inst.operand1
                if isinstance(op1, (int, tuple)) and op1 in self.alias:
                    self.alias[inst.ret] = self.alias[op1]
                elif isinstance(op1, int):
                    self.alias[inst.ret] = op1
                new_insts[inst_id] = None
            else:
                # Redefine the alias var
                if inst.ret in self.alias:
                    self.alias.pop(inst.ret)
                # Replace the operand with defined var
                for operand_id in range(inst.n_operand):
                    op = inst.operands[operand_id]
                    if isinstance(op, (int, tuple)) and op in self.alias:
                        aliased = self.alias[op]
                        target = new_insts[inst_id]
                        if target is None:
                            continue
                        if isinstance(target, UnaryIntInst):
                            target.operand1 = aliased
                            target.operands = (aliased,)
                        elif isinstance(target, BinaryIntInst):
                            if operand_id == 0:
                                target.operand1 = aliased
                                target.operands = (aliased, target.operand2)
                            else:
                                target.operand2 = aliased
                                target.operands = (target.operand1, aliased)
                        elif isinstance(target, BsMatch) and operand_id == 0:
                            target.operand1 = aliased
                            target.operands = (aliased, target.operand2)
        new_insts_: list[BsInst] = [inst for inst in new_insts if inst is not None]

        return new_insts_, var_name_map
