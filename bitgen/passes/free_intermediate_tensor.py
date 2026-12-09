from ..inst import BsAssign, BsIf, BsInst, BsWhile, OperandValue, VarNameMap


def _pos_key(item: tuple[BsAssign, int]) -> int:
    return item[1]


class free_intermediate_tensor_pass:
    def __init__(self) -> None:
        self.pass_name: str = "free_intermediate_tensor"
        self.var_none_id: int | None = None
        self.var_define_pos: dict[int, int] = {}
        self.var_last_used: dict[int, int] = {}

    def define_var(self, var: int, inst_id: int) -> None:
        self.var_define_pos[var] = inst_id

    def use_var(self, var: OperandValue, inst_id: int) -> None:
        if not isinstance(var, int):
            return
        if var in self.var_last_used:
            if self.var_last_used[var] < inst_id:
                self.var_last_used[var] = inst_id
        else:
            self.var_last_used[var] = inst_id

    def add_to_use(self, inst: BsInst, inst_id: int) -> None:
        if isinstance(inst, BsIf):
            for body_1_inst in inst.body_1.body:
                self.add_to_use(body_1_inst, inst_id)
            body_2 = inst.body_2
            assert body_2 is not None
            for body_2_inst in body_2.body:
                self.add_to_use(body_2_inst, inst_id)
            return

        if isinstance(inst, BsWhile):
            for body_inst in inst.body.body:
                self.add_to_use(body_inst, inst_id)
            return

        # Add operands to use
        operands = inst.operands
        if isinstance(operands[0], tuple):
            for op in operands[0]:
                self.use_var(op, inst_id)
        elif isinstance(operands[0], int):
            self.use_var(operands[0], inst_id)
        return

    def add_to_define(self, inst: BsInst, inst_id: int) -> None:
        ret = inst.ret
        if isinstance(ret, tuple):
            for r in ret:
                self.define_var(r, inst_id)
        else:
            self.define_var(ret, inst_id)

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        var_none_id = len(var_name_map)
        self.var_none_id = var_none_id
        var_name_map[var_none_id] = "None"
        new_insts = insts.copy()
        for inst_id, inst in enumerate(insts):
            self.add_to_use(inst, inst_id)
            self.add_to_define(inst, inst_id)

        update_insts: dict[BsAssign, int] = {}
        for var in self.var_define_pos:
            if var in self.var_last_used:
                assign_inst = BsAssign((var_none_id,), var)
                update_insts[assign_inst] = self.var_last_used[var]

        # Sort by inst_pos
        update_insts = {
            k: v for k, v in sorted(update_insts.items(), key=_pos_key, reverse=True)
        }
        for assign_inst, inst_id in update_insts.items():
            new_insts.insert(inst_id + 1, assign_inst)
        return new_insts, var_name_map
