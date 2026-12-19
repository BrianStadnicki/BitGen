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
    BsStr,
    BsWhile,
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
        # cc_advance emits raw BsStr stores into advance_memory before this pass runs,
        # so we also track resolved names to rewrite those stores when aliases are removed.
        self.alias_name: dict[str, str] = {}

    def _collect_while_vars(self, insts: list[BsInst]) -> set[int | tuple[int, ...]]:
        while_vars: set[int | tuple[int, ...]] = set()
        for inst in insts:
            if isinstance(inst, BsWhile):
                while_vars.add(inst.condition)
                for sub_inst in inst.body.body:
                    if sub_inst.ret != -1:
                        while_vars.add(sub_inst.ret)
                while_vars.update(self._collect_while_vars(list(inst.body.body)))
        return while_vars

    def _replace_while_aliases(
        self, while_inst: BsWhile, while_vars: set[int | tuple[int, ...]]
    ) -> None:
        for sub_inst in while_inst.body.body:
            if isinstance(sub_inst, BsWhile):
                self._replace_while_aliases(sub_inst, while_vars)
                continue
            for operand_id in range(sub_inst.n_operand):
                if isinstance(sub_inst, BsAdvance) and operand_id == 1:
                    continue
                op = sub_inst.operands[operand_id]
                if isinstance(op, (int, tuple)) and op in self.alias and op not in while_vars:
                    aliased = self.alias[op]
                    if isinstance(sub_inst, (BsAssign, *UnaryIntInst)):
                        sub_inst.operand1 = aliased
                        sub_inst.operands = (aliased,)
                    elif isinstance(sub_inst, BinaryIntInst):
                        if operand_id == 0:
                            sub_inst.operand1 = aliased
                            sub_inst.operands = (aliased, sub_inst.operand2)
                        else:
                            sub_inst.operand2 = aliased
                            sub_inst.operands = (sub_inst.operand1, aliased)
                    elif isinstance(sub_inst, BsMatch) and operand_id == 0:
                        sub_inst.operand1 = aliased
                        sub_inst.operands = (aliased, sub_inst.operand2)

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        new_insts: list[BsInst | None] = list(insts)
        while_vars = self._collect_while_vars(insts)
        for inst_id, inst in enumerate(insts):
            # Update define position
            if isinstance(inst, BsWhile):
                self._replace_while_aliases(inst, while_vars)
                continue
            if isinstance(inst, BsStr):
                if (
                    inst.str.startswith("advance_memory[")
                    and " = " in inst.str
                    and inst.str.endswith(";")
                ):
                    lhs, rhs = inst.str[:-1].split(" = ", 1)
                    if rhs in self.alias_name:
                        new_str = f"{lhs} = {self.alias_name[rhs]};"
                        inst.str = new_str
                        inst.operands = (new_str,)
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
                if (
                    ret_name.startswith("test")
                    or ret_name.startswith("accum")
                    or inst.ret in while_vars
                ):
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
                if inst.ret in self.alias:
                    aliased_id = self.alias[inst.ret]
                    if inst.ret in var_name_map and aliased_id in var_name_map:
                        self.alias_name[var_name_map[inst.ret]] = var_name_map[
                            aliased_id
                        ]
                new_insts[inst_id] = None
            else:
                # Redefine the alias var
                if inst.ret in self.alias:
                    self.alias.pop(inst.ret)
                if inst.ret in var_name_map:
                    self.alias_name.pop(var_name_map[inst.ret], None)
                # Replace the operand with defined var
                for operand_id in range(inst.n_operand):
                    if isinstance(inst, BsAdvance) and operand_id == 1:
                        continue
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
