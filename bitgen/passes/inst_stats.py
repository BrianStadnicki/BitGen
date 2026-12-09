from ..inst import BsIf, BsInst, BsInstType, BsStr, BsWhile, VarNameMap
from .pass_utils import inst_name_map
from ..tool import global_timer


class inst_stats_pass:
    def __init__(self) -> None:
        self.pass_name: str = "inst_stats"

    def inst_stats(self, insts: list[BsInst], result: dict[str, int]) -> None:
        result["inst"] = result.get("inst", 0) + len(insts)
        for inst in insts:
            if isinstance(inst, BsStr):
                if "__syncthreads" in inst.str:
                    result["sync"] = result.get("sync", 0) + 1
                elif "advance_memory[" in inst.str:
                    result["smem_store"] = result.get("smem_store", 0) + 1
                elif "goto" in inst.str:
                    result["goto"] = result.get("goto", 0) + 1
                elif inst.str.startswith("LABEL") and inst.str.endswith(":"):
                    result["exit_label"] = result.get("exit_label", 0) + 1
                else:
                    raise Exception(f"Unknown STR instruction: {inst.str}")
            elif inst.type == BsInstType.ADVANCE:
                if "Right" in inst.operation:
                    result["advance_right"] = result.get("advance_right", 0) + 1
                elif "Left" in inst.operation:
                    result["advance_left"] = result.get("advance_left", 0) + 1
                # sync, smem_store in adv
                if "FunctionSync" in inst.operation:
                    result["sync"] = result.get("sync", 0) + 2
                    result["smem_store"] = result.get("smem_store", 0) + 1
            else:
                result[inst_name_map[inst.type]] = (
                    result.get(inst_name_map[inst.type], 0) + 1
                )
                if isinstance(inst, BsIf):
                    self.inst_stats(inst.body_1.body, result)
                    if inst.body_2 is not None:
                        self.inst_stats(inst.body_2.body, result)
                elif isinstance(inst, BsWhile):
                    self.inst_stats(inst.body.body, result)

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        insts_copy = insts.copy()
        result: dict[str, int] = {}
        self.inst_stats(insts_copy, result)
        if len(global_timer.inst_result) == 0:
            global_timer.inst_result = {k: v for k, v in result.items()}
        else:
            for key, value in result.items():
                global_timer.inst_result[key] = (
                    global_timer.inst_result.get(key, 0) + value
                )
        return insts, var_name_map
