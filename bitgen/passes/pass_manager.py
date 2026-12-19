from collections import Counter
from typing import Protocol

from ..inst import BsInst, VarNameMap
from ..log import MyLogger

_TRACKED_INST_TYPES = ("BsAdvance", "BsMatchStar", "BsWhile", "BsBlockWhile", "BsNot", "BsScanThru")


def _ir_counts(insts: list[BsInst]) -> tuple[int, dict[str, int]]:
    total = 0
    counts: Counter[str] = Counter()
    stack = list(insts)
    while stack:
        inst = stack.pop()
        total += 1
        cls_name = type(inst).__name__
        if cls_name in _TRACKED_INST_TYPES:
            counts[cls_name] += 1
        body = getattr(inst, "body", None)
        if isinstance(body, list):
            stack.extend(body)
        sub_insts = getattr(inst, "insts", None)
        if isinstance(sub_insts, list):
            stack.extend(sub_insts)
    return total, {k: counts[k] for k in _TRACKED_INST_TYPES if counts[k]}


def _format_ir_delta(
    before_total: int,
    before_ops: dict[str, int],
    after_total: int,
    after_ops: dict[str, int],
) -> str:
    parts = [f"insts {before_total}->{after_total} ({after_total - before_total:+d})"]
    for op in _TRACKED_INST_TYPES:
        b = before_ops.get(op, 0)
        a = after_ops.get(op, 0)
        if a != b:
            parts.append(f"{op} {b}->{a} ({a - b:+d})")
    return ", ".join(parts)


class CompilerPass(Protocol):
    pass_name: str

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]: ...


class PassManager:
    def __init__(self) -> None:
        self.passes: list[CompilerPass] = []

    def add_pass(self, pass_: CompilerPass, enabled: bool = True) -> None:
        if enabled:
            self.passes.append(pass_)

    def print_passes(self) -> None:
        for pass_ in self.passes:
            print(pass_.pass_name)

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        debug = MyLogger.is_debug()
        for pass_ in self.passes:
            if debug:
                b_total, b_ops = _ir_counts(insts)
                insts, var_name_map = pass_.run(insts, var_name_map)
                a_total, a_ops = _ir_counts(insts)
                delta = _format_ir_delta(b_total, b_ops, a_total, a_ops)
                MyLogger.debug(f"[Pass] {pass_.pass_name}: {delta}")
            else:
                insts, var_name_map = pass_.run(insts, var_name_map)
        return insts, var_name_map
