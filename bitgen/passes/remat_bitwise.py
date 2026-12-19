import re

from ..inst import (
    BsAdd,
    BsAdvance,
    BsAnd,
    BsAssign,
    BsIf,
    BsInst,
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

PURE_BITWISE_TYPES = (BsNot, BsAnd, BsOr, BsXor, BsAssign)
BOUNDARY_TYPES = (BsAdvance, BsMatchStar, BsScanThru, BsScanThruStream, BsWhile)
UNARY_INT_INST = (BsAssign, BsNot, BsStreamDefine, BsStreamLoad, BsStreamStore)
BINARY_INT_INST = (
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
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


class remat_bitwise_pass:
    """Rematerialize pure-bitwise intermediates once per segment across advances.

    Long-lived character-class sub-expressions (e.g., v_not, and_11, and_19)
    often stay live across dozens of advance/sync boundaries even though the
    underlying basis0..basis7 words are already live in registers. Cloning each
    pure-basis bitwise DAG once per segment shrinks register live ranges and
    can unblock short_circuit_pass jumps that previously avoided crossing
    long-lived variables.
    """

    def __init__(self, min_adv_gap: int = 1) -> None:
        self.pass_name: str = "remat_bitwise"
        self.min_adv_gap: int = min_adv_gap

    def _new_var(
        self,
        var_name_map: VarNameMap,
        next_id: list[int],
        orig_name: str,
        seg_id: int,
    ) -> tuple[int, str]:
        var_id = next_id[0]
        next_id[0] += 1
        name = f"_remat_{orig_name}_{seg_id}_{var_id}"
        while name in var_name_map.values():
            var_id = next_id[0]
            next_id[0] += 1
            name = f"_remat_{orig_name}_{seg_id}_{var_id}"
        var_name_map[var_id] = name
        return var_id, name

    def _collect_while_vars(self, insts: list[BsInst]) -> set[int | tuple[int, ...]]:
        while_vars: set[int | tuple[int, ...]] = set()
        for inst in insts:
            if isinstance(inst, BsWhile):
                while_vars.add(inst.condition)
                for sub_inst in inst.body.body:
                    if sub_inst.ret != -1:
                        while_vars.add(sub_inst.ret)
                    n_ops = 1 if isinstance(sub_inst, BsAdvance) else sub_inst.n_operand
                    for op in sub_inst.operands[:n_ops]:
                        if isinstance(op, (int, tuple)):
                            while_vars.add(op)
                while_vars.update(self._collect_while_vars(list(inst.body.body)))
        return while_vars

    def _is_boundary(self, inst: BsInst) -> bool:
        if isinstance(inst, BOUNDARY_TYPES):
            return True
        if isinstance(inst, BsStr):
            s = inst.str
            return (
                "advance_memory[" in s
                or "goto " in s
                or (s.startswith("LABEL") and s.endswith(":"))
            )
        return False

    def _rewrite_operand(
        self, inst: BsInst, operand_id: int, new_var_id: int
    ) -> None:
        if isinstance(inst, UNARY_INT_INST) and operand_id == 0:
            inst.operand1 = new_var_id
            inst.operands = (new_var_id,)
        elif isinstance(inst, BINARY_INT_INST):
            if operand_id == 0:
                inst.operand1 = new_var_id
                inst.operands = (new_var_id, inst.operand2)
            elif operand_id == 1:
                inst.operand2 = new_var_id
                inst.operands = (inst.operand1, new_var_id)
        elif isinstance(inst, BsMatch) and operand_id == 0:
            inst.operand1 = new_var_id
            inst.operands = (new_var_id, inst.operand2)

    def _is_protected_name(self, name: str) -> bool:
        return (
            name == "output.matches"
            or name == "bs_result_stream"
            or name.startswith("basis")
            or name.startswith("test")
            or name.startswith("accum")
            or name.startswith("pending")
        )

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        max_id = -1
        for k in var_name_map:
            if isinstance(k, int) and k > max_id:
                max_id = k
        for inst in insts:
            if isinstance(inst.ret, int) and inst.ret > max_id:
                max_id = inst.ret
        next_id = [max_id + 1]

        while_vars = self._collect_while_vars(insts)
        basis_ids: set[int] = set()
        def_inst: dict[int, BsInst] = {}
        def_seg: dict[int, int] = {}
        redefined: set[int] = set()

        # Pass 1: record segment ids and single-definition pure-bitwise nodes.
        seg_id = 0
        for inst in insts:
            if isinstance(inst, BsWhile):
                seg_id += 1
                continue
            if isinstance(inst.ret, int) and inst.ret >= 0:
                ret_name = var_name_map.get(inst.ret, "")
                if isinstance(inst, BsStreamLoad) or ret_name.startswith("basis"):
                    if inst.ret in basis_ids or inst.ret in def_inst:
                        redefined.add(inst.ret)
                        basis_ids.discard(inst.ret)
                        def_inst.pop(inst.ret, None)
                        def_seg.pop(inst.ret, None)
                    elif inst.ret not in redefined:
                        basis_ids.add(inst.ret)
                elif isinstance(inst, PURE_BITWISE_TYPES):
                    if inst.ret in def_inst or inst.ret in basis_ids:
                        redefined.add(inst.ret)
                        def_inst.pop(inst.ret, None)
                        def_seg.pop(inst.ret, None)
                    elif inst.ret not in redefined and inst.ret not in while_vars:
                        def_inst[inst.ret] = inst
                        def_seg[inst.ret] = seg_id
                else:
                    # Non-bitwise redefinition invalidates purity.
                    if inst.ret in def_inst or inst.ret in basis_ids:
                        redefined.add(inst.ret)
                        def_inst.pop(inst.ret, None)
                        def_seg.pop(inst.ret, None)
            if self._is_boundary(inst):
                seg_id += 1

        # Pass 2: determine which nodes are pure bitwise DAGs rooted at basis_ids.
        pure_memo: dict[int, bool] = {}

        def is_pure_basis_dag(var_id: int, visiting: set[int]) -> bool:
            if var_id in basis_ids:
                return True
            if var_id in pure_memo:
                return pure_memo[var_id]
            if var_id in redefined or var_id in while_vars or var_id in visiting:
                pure_memo[var_id] = False
                return False
            src = def_inst.get(var_id)
            if src is None:
                pure_memo[var_id] = False
                return False
            ret_name = var_name_map.get(var_id, "")
            if self._is_protected_name(ret_name):
                pure_memo[var_id] = False
                return False

            visiting.add(var_id)
            ok = False
            if isinstance(src, (BsAssign, BsNot)):
                ok = isinstance(src.operand1, int) and is_pure_basis_dag(
                    src.operand1, visiting
                )
            elif isinstance(src, (BsAnd, BsOr, BsXor)):
                ok = (
                    isinstance(src.operand1, int)
                    and isinstance(src.operand2, int)
                    and is_pure_basis_dag(src.operand1, visiting)
                    and is_pure_basis_dag(src.operand2, visiting)
                )
            visiting.remove(var_id)
            pure_memo[var_id] = ok
            return ok

        # Also avoid rematerializing any variable explicitly referenced in BsStr
        # (e.g., raw cc_advance stores into advance_memory[...]).
        str_pinned_names: set[str] = set()
        for inst in insts:
            if isinstance(inst, BsStr):
                str_pinned_names.update(_IDENT_RE.findall(inst.str))
        pinned_ids: set[int] = {
            vid
            for vid, name in var_name_map.items()
            if isinstance(vid, int) and name in str_pinned_names
        }

        # Pass 3: clone pure-basis operands once per segment when gap >= min_adv_gap.
        new_insts: list[BsInst] = []
        seg_id = 0
        seg_local_memo: dict[int, int] = {}

        def materialize_in_seg(var_id: int, out_list: list[BsInst]) -> int:
            if var_id in basis_ids:
                return var_id
            if var_id in seg_local_memo:
                return seg_local_memo[var_id]
            src = def_inst[var_id]
            orig_name = var_name_map.get(var_id, f"v{var_id}")
            if isinstance(src, BsAssign):
                assert isinstance(src.operand1, int)
                op1 = materialize_in_seg(src.operand1, out_list)
                seg_local_memo[var_id] = op1
                return op1
            if isinstance(src, BsNot):
                assert isinstance(src.operand1, int)
                op1 = materialize_in_seg(src.operand1, out_list)
                new_id, _ = self._new_var(var_name_map, next_id, orig_name, seg_id)
                out_list.append(BsNot((op1,), new_id))
                seg_local_memo[var_id] = new_id
                return new_id
            if isinstance(src, (BsAnd, BsOr, BsXor)):
                assert isinstance(src.operand1, int) and isinstance(src.operand2, int)
                op1 = materialize_in_seg(src.operand1, out_list)
                op2 = materialize_in_seg(src.operand2, out_list)
                new_id, _ = self._new_var(var_name_map, next_id, orig_name, seg_id)
                if isinstance(src, BsAnd):
                    out_list.append(BsAnd((op1, op2), new_id))
                elif isinstance(src, BsOr):
                    out_list.append(BsOr((op1, op2), new_id))
                else:
                    out_list.append(BsXor((op1, op2), new_id))
                seg_local_memo[var_id] = new_id
                return new_id
            raise RuntimeError(f"Unexpected instruction in remat_bitwise: {src}")

        cloned_ids: set[int] = set()
        for inst in insts:
            if isinstance(inst, BsWhile):
                new_insts.append(inst)
                seg_id += 1
                seg_local_memo = {}
                continue

            if not isinstance(inst, BsStr):
                n_ops = 1 if isinstance(inst, BsAdvance) else inst.n_operand
                emitted: list[BsInst] = []
                for operand_id in range(n_ops):
                    op = inst.operands[operand_id]
                    if (
                        isinstance(op, int)
                        and op not in basis_ids
                        and op in def_seg
                        and op not in pinned_ids
                        and seg_id - def_seg[op] >= self.min_adv_gap
                        and is_pure_basis_dag(op, set())
                    ):
                        local_id = materialize_in_seg(op, emitted)
                        cloned_ids.add(op)
                        self._rewrite_operand(inst, operand_id, local_id)
                if emitted:
                    new_insts.extend(emitted)

            new_insts.append(inst)
            if self._is_boundary(inst):
                seg_id += 1
                seg_local_memo = {}

        if not cloned_ids:
            return new_insts, var_name_map

        # Pass 4: backward DCE to drop original pure-bitwise defs that are no
        # longer referenced after sinking into later segments.
        live: set[int] = set(pinned_ids)
        for v in while_vars:
            if isinstance(v, int):
                live.add(v)
        for inst in new_insts:
            if isinstance(inst, BsWhile):
                if isinstance(inst.condition, int):
                    live.add(inst.condition)
                for sub_inst in inst.body.body:
                    n_ops = 1 if isinstance(sub_inst, BsAdvance) else sub_inst.n_operand
                    for op in sub_inst.operands[:n_ops]:
                        if isinstance(op, int):
                            live.add(op)
            elif isinstance(inst, BsIf):
                for sub_inst in inst.body_1.body:
                    n_ops = 1 if isinstance(sub_inst, BsAdvance) else sub_inst.n_operand
                    for op in sub_inst.operands[:n_ops]:
                        if isinstance(op, int):
                            live.add(op)
                if inst.body_2 is not None:
                    for sub_inst in inst.body_2.body:
                        n_ops = 1 if isinstance(sub_inst, BsAdvance) else sub_inst.n_operand
                        for op in sub_inst.operands[:n_ops]:
                            if isinstance(op, int):
                                live.add(op)

        kept_rev: list[BsInst] = []
        for inst in reversed(new_insts):
            if (
                isinstance(inst, PURE_BITWISE_TYPES)
                and isinstance(inst.ret, int)
                and inst.ret in def_inst
                and inst.ret not in live
                and not self._is_protected_name(var_name_map.get(inst.ret, ""))
            ):
                continue
            kept_rev.append(inst)
            if isinstance(inst, BsStr):
                continue
            n_ops = 1 if isinstance(inst, BsAdvance) else inst.n_operand
            for op in inst.operands[:n_ops]:
                if isinstance(op, int):
                    live.add(op)

        kept_rev.reverse()
        return kept_rev, var_name_map
