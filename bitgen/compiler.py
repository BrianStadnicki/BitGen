import builtins
from typing import Any

from .nfa import NFA, State
from .inst import (
    BsAdvance,
    BsAnd,
    BsAssign,
    BsBlock,
    BsCall,
    BsInst,
    BsMatch,
    BsOr,
    BsState,
    VarKey,
    VarNameMap,
)
from .codegen import Generator, PythonGenerator, CudaGenerator


def print_list(items: list[Any], end: str = "\n") -> None:
    print("[", end="")
    for i in items:
        if isinstance(i, list):
            print_list(i, end="")
        else:
            print(str(i) + ", ", end="")
    print("]", end=end)


def in_list(items: list[Any], item: Any) -> bool:
    for i in items:
        if isinstance(i, list):
            if in_list(i, item):
                return True
        elif i == item:
            return True
    return False


class BitstreamCompiler:
    def __init__(self, nfa: NFA) -> None:
        self.nfa: NFA = nfa
        self.insts: list[list[BsInst]] = []
        self.paths_state: list[list[int]] = []
        self.paths_inst: list[list[BsInst]] = []
        self.var_name_map: VarNameMap = {}  # var_id -> var_name
        self.name_var_map: dict[str, int] = {}  # var_name -> var_id
        self.var_prefix_count: dict[str, int] = {}

        self.cc_stream: dict[int, int] = {}  # state_id -> cc_var_id
        self.cc_insts: list[BsInst] = []
        self.input_stream_var: int = 0
        self.out_stream_var: int = 0

    def get_var_name_by_id(self, var_id: VarKey) -> str:
        return self.var_name_map[var_id]

    def get_var_id_by_name(self, var_name: str) -> int:
        return self.name_var_map[var_name]

    def add_var(self, var_name: str) -> int:
        if var_name not in self.name_var_map:
            self.name_var_map[var_name] = len(self.name_var_map)
            self.var_name_map[self.name_var_map[var_name]] = var_name
        return self.name_var_map[var_name]

    def create_var(self, var_name_prefeix: str) -> int:
        if var_name_prefeix not in self.var_prefix_count:
            self.var_prefix_count[var_name_prefeix] = 0
        var_name = f"{var_name_prefeix}_{self.var_prefix_count[var_name_prefeix]}"
        self.var_prefix_count[var_name_prefeix] += 1
        return self.add_var(var_name)

    def check_duplicate_list(self, state_id_paths: list[list[int]]) -> None:
        seen: set[tuple[int, ...]] = set()
        for state_id_path in state_id_paths:
            t = tuple(state_id_path)
            if t in seen:
                assert False, "Duplicate found: %s" % str(state_id_path)
            else:
                seen.add(t)

    def lower(self, type: str, file_path: str) -> None:
        # self.check_duplicate_list(self.paths_state)
        gen_cls: builtins.type[Generator]
        if type == "bitstream":
            gen_cls = Generator
        elif type == "python":
            gen_cls = PythonGenerator
        elif type == "cuda":
            gen_cls = CudaGenerator
        else:
            raise ValueError("Unknown lower type.")
        all_insts: list[list[BsInst]] = [self.cc_insts] + self.insts + self.paths_inst
        gen = gen_cls(
            all_insts,
            [self.var_name_map for _ in all_insts],
        )
        gen.lower(input_path=file_path)

    def find_state_in_path(self, state_id: int, path: list[int] | int, level: int = 0) -> tuple[bool, int]:
        level_next = level
        if isinstance(path, list):
            for item in path:
                found, level_item = self.find_state_in_path(
                    state_id, item, level=level + 1
                )
                level_next = max(level_item, level_next)
                if found:
                    return True, level_next
            return False, level
        else:
            if path == state_id:
                return True, level_next
            else:
                return False, level_next

    def tranform_loop(self, insts: list[BsInst], state_path_to_state: list[int] | int, neighbor_id: int) -> None:
        print(insts)
        has_loop, level = self.find_state_in_path(neighbor_id, state_path_to_state)
        if has_loop:
            print("level:", level)
            assert level == 1

    # @return insts: insts AFTER the state, included
    # @return state_path_from_state: state id in path AFTER the state, included
    # @return block_res_var
    def compile_state(
        self,
        state: State,
        marker_stream: int,
        state_path_to_state: list[int],  # Excluded state,
        insts_before: list[BsInst],
    ) -> tuple[list[BsInst], list[int], int | tuple[int, ...]]:
        print("~~~~~ state", state.id)
        print("~~~~~ state_path_to_state_excluded", state_path_to_state)
        insts: list[BsInst] = []

        state_insts: list[BsInst] = []
        # Check cc strream already exists
        if self.cc_stream.get(state.id) is None:
            cc_var = self.create_var("cc")
            inst_match = BsMatch(
                (self.input_stream_var, f"{state.symbol_set_expr}"),
                cc_var,
            )
            self.cc_insts.append(inst_match)
            self.cc_stream[state.id] = cc_var
        else:
            cc_var = self.cc_stream[state.id]

        and_var = self.create_var("and")
        inst_and = BsAnd(
            (marker_stream, cc_var),
            and_var,
        )
        state_insts.append(inst_and)
        adv_var = self.create_var("adv")
        inst_advance = BsAdvance(
            (and_var, 1),
            adv_var,
        )
        state_insts.append(inst_advance)
        if state.is_report():
            inst_or = BsOr(
                (self.out_stream_var, adv_var),
                self.out_stream_var,
            )
            inst_or.ret_type = ""
            state_insts.append(inst_or)

        inst_state = BsState((state_insts,), adv_var, str(state.id))
        insts.append(inst_state)

        if state.neighbors is None or len(state.neighbors) == 0:
            print("no neighbor:", insts)
            return insts, [state.id], inst_state.ret

        block_body_insts: list[list[BsInst]] = []
        block_body_state_paths: list[list[int]] = []
        block_body_result_marker_streams: list[int | tuple[int, ...]] = []
        state_path_from_state: list[int] = []  # include the state
        # One neignbor is stored in Block, and multiple neighbors's results are connected by or
        neighbor_not_in_loop: list[State] = []
        for neighbor in state.neighbors:
            found, _ = self.find_state_in_path(neighbor.id, state_path_to_state)
            if found:
                print(f"Loop found. {neighbor.id} {state_path_to_state + [state.id]}")
                self.tranform_loop(
                    insts_before + insts, state_path_to_state + [state.id], neighbor.id
                )
                continue

            block_body_inst, block_state_path, result_marker_stream = (
                self.compile_state(
                    neighbor,
                    adv_var,
                    state_path_to_state + [state.id],
                    insts_before + insts,
                )
            )
            block_body_insts.append(block_body_inst)
            block_body_state_paths.append(block_state_path)
            block_body_result_marker_streams.append(result_marker_stream)
            neighbor_not_in_loop.append(neighbor)

        block_res_var: int | tuple[int, ...]
        if len(block_body_insts) == 1:
            insts += block_body_insts[0]
            block_res_var = block_body_result_marker_streams[0]
            state_path_from_state = [state.id] + block_body_state_paths[0]
        else:
            block_result_vars: list[int | tuple[int, ...]] = []
            block_insts: list[BsInst] = []
            for idx, block_body_inst in enumerate(block_body_insts):
                print(f"body_{idx}: {block_body_inst}")
                block_inst = BsBlock(
                    (block_body_inst,),
                    block_body_result_marker_streams[idx],
                    name=f"From state {state.id} to {state.neighbors[idx].id}",
                )
                block_result_vars.append(block_inst.ret)
                block_insts.append(block_inst)
                state_path_from_state.extend([state.id] + block_body_state_paths[idx])

            # The results of multiple neighbors are connect by OR
            block_res_id = self.create_var("block_res")
            block_res_var = block_res_id
            for idx, block_result_var in enumerate(block_result_vars):
                if idx == 0:
                    assign_inst = BsAssign((block_result_var,), block_res_id)
                    block_insts.append(assign_inst)
                else:
                    or_inst = BsOr((block_result_var, block_res_id), block_res_id)
                    or_inst.ret_type = ""
                    block_insts.append(or_inst)
            insts += block_insts

        # insts only store the inst starting from this state
        # insts = [[state match], [block1, block 2, final]]
        print("inst", insts)
        print("state_path_from_state", state_path_from_state)
        return insts, state_path_from_state, block_res_var

    def compile(self) -> None:

        self.input_stream_var = self.add_var("input_stream")
        self.out_stream_var = self.add_var("bs_result")
        always_active_states = self.nfa.get_always_active_states()
        start_states = self.nfa.get_start_states()

        states = start_states + always_active_states
        insts: list[BsInst] = []
        path: list[int] = []
        for _, state in enumerate(states):
            start_var = self.create_var("start")
            if state.start == 0:
                inst_assign = BsCall(
                    ("create_start", "len(input_stream) + 1"),
                    start_var,
                )
            elif state.start == 1:
                inst_assign = BsCall(
                    ("create_ones", "len(input_stream) + 1"),
                    start_var,
                )
            else:
                raise ValueError(f"Unknown state start value: {state.start}")
            marker_stream = start_var
            _ = inst_assign

            insts, path_from_state_included, _ = self.compile_state(
                state, marker_stream, [], []
            )
            path = path_from_state_included
            print("path:")
            print_list(path)
            print(insts)

        print("Compilation done.")

        self.paths_inst.append(insts)
        self.paths_state.append(path)
