from typing import Protocol

from ..inst import BsInst, VarNameMap
from ..log import MyLogger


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
        for pass_ in self.passes:
            MyLogger.debug(f"[Pass] Running pass {pass_.pass_name}")
            insts, var_name_map = pass_.run(insts, var_name_map)
        return insts, var_name_map
