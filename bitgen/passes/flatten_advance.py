from ..inst import (
    BsAdvance,
    BsAnd,
    BsAssign,
    BsInst,
    BsNot,
    BsOr,
    BsStreamLoad,
    BsStr,
    BsWhile,
    BsXor,
    VarNameMap,
)

SYNC_RIGHT_OPS = ("BSAdvanceRightFunctionSync", "BSAdvanceRightFunctionSync_fs")
PURE_BITWISE_TYPES = (BsNot, BsAnd, BsOr, BsXor, BsAssign)


class flatten_advance_pass:
    """Fold fixed-length BSAdvanceRightFunctionSync AND-chains into scoped shifts.

    Rather than eagerly materializing and memoizing shifted DAGs across all
    offsets d = 1..max_d (which explodes live ranges and spills registers), this
    pass skips dead intermediate BsAdvance nodes and emits each live AND-chain
    root as a sequence of scope-local blocks—one shift distance d at a time—
    updating a single running accumulator:

        uint32_t _acc = 0xFFFFFFFFU;
        { /* shift basis by d, recompute cc_d locally */ _acc &= _cc_d; }

    Each shift distance's temporaries die immediately at the closing brace,
    keeping register usage low (~32-40 regs) with zero __syncthreads() barriers.
    """

    def __init__(self, max_shift: int = 31, early_exit: bool = False) -> None:
        self.pass_name: str = "flatten_advance"
        self.max_shift: int = max_shift
        self.early_exit: bool = early_exit

    def _new_var(
        self, var_name_map: VarNameMap, next_id: list[int], prefix: str
    ) -> tuple[int, str]:
        var_id = next_id[0]
        next_id[0] += 1
        name = f"{prefix}_{var_id}"
        while name in var_name_map.values():
            var_id = next_id[0]
            next_id[0] += 1
            name = f"{prefix}_{var_id}"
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
                while_vars.update(self._collect_while_vars(list(inst.body.body)))
        return while_vars

    def _collect_consumers(
        self, insts: list[BsInst]
    ) -> dict[int, list[BsInst]]:
        consumers: dict[int, list[BsInst]] = {}

        def record_from_list(body: list[BsInst]) -> None:
            for inst in body:
                if isinstance(inst, BsWhile):
                    if isinstance(inst.condition, int):
                        consumers.setdefault(inst.condition, []).append(inst)
                    record_from_list(list(inst.body.body))
                    continue
                if isinstance(inst, BsStr):
                    continue
                n_ops = 1 if isinstance(inst, BsAdvance) else inst.n_operand
                for op in inst.operands[:n_ops]:
                    if isinstance(op, int):
                        consumers.setdefault(op, []).append(inst)

        record_from_list(insts)
        return consumers

    def _parse_stream_offset(self, stream_index: str) -> str | None:
        if stream_index == "idx":
            return "0"
        if stream_index.startswith("idx + "):
            return stream_index[len("idx + ") :]
        return None

    def _can_flatten(
        self,
        var_id: int,
        extra_shift: int,
        def_inst: dict[int, BsInst],
        basis_load: dict[int, tuple[int, str]],
        while_vars: set[int | tuple[int, ...]],
        memo: dict[tuple[int, int], tuple[bool, bool]],
        visiting: set[int],
    ) -> tuple[bool, bool]:
        """Return (flattenable, contains_not) for shifting var_id right by extra_shift."""
        if extra_shift > self.max_shift or var_id in while_vars or var_id in visiting:
            return False, False
        key = (var_id, extra_shift)
        if key in memo:
            return memo[key]
        if var_id in basis_load:
            memo[key] = (True, False)
            return True, False
        inst = def_inst.get(var_id)
        if inst is None:
            memo[key] = (False, False)
            return False, False

        visiting.add(var_id)
        if isinstance(inst, BsAssign):
            if not isinstance(inst.operand1, int):
                res = (False, False)
            else:
                res = self._can_flatten(
                    inst.operand1, extra_shift, def_inst, basis_load, while_vars, memo, visiting
                )
        elif isinstance(inst, BsNot):
            if not isinstance(inst.operand1, int):
                res = (False, False)
            else:
                ok, _ = self._can_flatten(
                    inst.operand1, extra_shift, def_inst, basis_load, while_vars, memo, visiting
                )
                res = (ok, True if ok else False)
        elif isinstance(inst, (BsAnd, BsOr, BsXor)):
            if not isinstance(inst.operand1, int) or not isinstance(inst.operand2, int):
                res = (False, False)
            else:
                ok1, not1 = self._can_flatten(
                    inst.operand1, extra_shift, def_inst, basis_load, while_vars, memo, visiting
                )
                if not ok1:
                    res = (False, False)
                else:
                    ok2, not2 = self._can_flatten(
                        inst.operand2,
                        extra_shift,
                        def_inst,
                        basis_load,
                        while_vars,
                        memo,
                        visiting,
                    )
                    res = (ok2, (not1 or not2) if ok2 else False)
        elif (
            isinstance(inst, BsAdvance)
            and inst.operation in SYNC_RIGHT_OPS
            and inst.dymatic_offset is None
            and 1 <= inst.operand2 <= self.max_shift
        ):
            total = extra_shift + inst.operand2
            if total > self.max_shift:
                res = (False, False)
            else:
                res = self._can_flatten(
                    inst.operand1, total, def_inst, basis_load, while_vars, memo, visiting
                )
        else:
            res = (False, False)

        visiting.remove(var_id)
        memo[key] = res
        return res

    def _is_pure_bitwise_no_adv(
        self,
        var_id: int,
        def_inst: dict[int, BsInst],
        basis_load: dict[int, tuple[int, str]],
        while_vars: set[int | tuple[int, ...]],
        visiting: set[int],
    ) -> bool:
        if var_id in while_vars or var_id in visiting:
            return False
        if var_id in basis_load:
            return True
        inst = def_inst.get(var_id)
        if inst is None:
            return False
        visiting.add(var_id)
        ok = False
        if isinstance(inst, (BsAssign, BsNot)):
            ok = isinstance(inst.operand1, int) and self._is_pure_bitwise_no_adv(
                inst.operand1, def_inst, basis_load, while_vars, visiting
            )
        elif isinstance(inst, (BsAnd, BsOr, BsXor)):
            ok = (
                isinstance(inst.operand1, int)
                and isinstance(inst.operand2, int)
                and self._is_pure_bitwise_no_adv(
                    inst.operand1, def_inst, basis_load, while_vars, visiting
                )
                and self._is_pure_bitwise_no_adv(
                    inst.operand2, def_inst, basis_load, while_vars, visiting
                )
            )
        visiting.remove(var_id)
        return ok

    def _extract_and_chain(
        self,
        var_id: int,
        shift: int,
        def_inst: dict[int, BsInst],
        basis_load: dict[int, tuple[int, str]],
        while_vars: set[int | tuple[int, ...]],
        flattenable_adv_ids: set[int],
    ) -> list[tuple[int, int]] | None:
        """Flatten an AND/Advance DAG into (pure_bitwise_expr_id, total_shift) terms."""
        if shift > self.max_shift or var_id in while_vars:
            return None
        if var_id in basis_load:
            return [(var_id, shift)]
        inst = def_inst.get(var_id)
        if inst is None:
            return None
        if isinstance(inst, BsAssign):
            if not isinstance(inst.operand1, int):
                return None
            return self._extract_and_chain(
                inst.operand1, shift, def_inst, basis_load, while_vars, flattenable_adv_ids
            )
        if isinstance(inst, BsAdvance):
            if var_id not in flattenable_adv_ids:
                return None
            return self._extract_and_chain(
                inst.operand1,
                shift + inst.operand2,
                def_inst,
                basis_load,
                while_vars,
                flattenable_adv_ids,
            )
        if isinstance(inst, BsAnd):
            if not isinstance(inst.operand1, int) or not isinstance(inst.operand2, int):
                return None
            left = self._extract_and_chain(
                inst.operand1, shift, def_inst, basis_load, while_vars, flattenable_adv_ids
            )
            if left is None:
                return None
            right = self._extract_and_chain(
                inst.operand2, shift, def_inst, basis_load, while_vars, flattenable_adv_ids
            )
            if right is None:
                return None
            return left + right
        if self._is_pure_bitwise_no_adv(var_id, def_inst, basis_load, while_vars, set()):
            return [(var_id, shift)]
        return None

    def _emit_folded_expr(
        self,
        var_id: int,
        shift_d: int,
        def_inst: dict[int, BsInst],
        basis_load: dict[int, tuple[int, str]],
        var_name_map: VarNameMap,
        basis_local: dict[int, str],
        local_memo: dict[int, str],
        lines: list[str],
        tmp_idx: list[int],
        emit_prev_basis_fn: dict[int, int],
        make_prev_basis: object,
    ) -> tuple[str, bool]:
        """Emit pure bitwise DAG locally inside a single shift-d scope.

        Returns (local_var_name, guaranteed_zero_padded_at_shift_d).
        """
        if var_id in local_memo:
            cached = local_memo[var_id]
            return cached, var_id in basis_load or (
                isinstance(def_inst.get(var_id), BsAnd)
                and self._expr_guaranteed_masked(var_id, def_inst, basis_load)
            )

        if var_id in basis_load:
            if var_id not in basis_local:
                basis_name = var_name_map[var_id]
                if shift_d == 0:
                    basis_local[var_id] = basis_name
                else:
                    prev_id = emit_prev_basis_fn[var_id] if var_id in emit_prev_basis_fn else make_prev_basis(var_id)  # type: ignore[operator]
                    prev_name = var_name_map[prev_id]
                    bname = f"_fb_{tmp_idx[0]}"
                    tmp_idx[0] += 1
                    lines.append(
                        f"uint32_t {bname} = bs_shift_r_k({basis_name}, {prev_name}, {shift_d});"
                    )
                    basis_local[var_id] = bname
            local_memo[var_id] = basis_local[var_id]
            return basis_local[var_id], True

        inst = def_inst[var_id]
        if isinstance(inst, BsAssign):
            assert isinstance(inst.operand1, int)
            name, masked = self._emit_folded_expr(
                inst.operand1,
                shift_d,
                def_inst,
                basis_load,
                var_name_map,
                basis_local,
                local_memo,
                lines,
                tmp_idx,
                emit_prev_basis_fn,
                make_prev_basis,
            )
            local_memo[var_id] = name
            return name, masked

        if isinstance(inst, BsNot):
            assert isinstance(inst.operand1, int)
            op_name, _ = self._emit_folded_expr(
                inst.operand1,
                shift_d,
                def_inst,
                basis_load,
                var_name_map,
                basis_local,
                local_memo,
                lines,
                tmp_idx,
                emit_prev_basis_fn,
                make_prev_basis,
            )
            out_name = f"_ft_{tmp_idx[0]}"
            tmp_idx[0] += 1
            lines.append(f"uint32_t {out_name} = ~{op_name};")
            local_memo[var_id] = out_name
            return out_name, False

        if isinstance(inst, (BsAnd, BsOr, BsXor)):
            assert isinstance(inst.operand1, int) and isinstance(inst.operand2, int)
            op1, m1 = self._emit_folded_expr(
                inst.operand1,
                shift_d,
                def_inst,
                basis_load,
                var_name_map,
                basis_local,
                local_memo,
                lines,
                tmp_idx,
                emit_prev_basis_fn,
                make_prev_basis,
            )
            op2, m2 = self._emit_folded_expr(
                inst.operand2,
                shift_d,
                def_inst,
                basis_load,
                var_name_map,
                basis_local,
                local_memo,
                lines,
                tmp_idx,
                emit_prev_basis_fn,
                make_prev_basis,
            )
            out_name = f"_ft_{tmp_idx[0]}"
            tmp_idx[0] += 1
            if isinstance(inst, BsAnd):
                lines.append(f"uint32_t {out_name} = {op1} & {op2};")
                masked_out = m1 or m2
            elif isinstance(inst, BsOr):
                lines.append(f"uint32_t {out_name} = {op1} | {op2};")
                masked_out = m1 and m2
            else:
                lines.append(f"uint32_t {out_name} = {op1} ^ {op2};")
                masked_out = m1 and m2
            local_memo[var_id] = out_name
            return out_name, masked_out

        raise RuntimeError(f"Unexpected instruction in folded expr: {inst}")

    def _expr_guaranteed_masked(
        self,
        var_id: int,
        def_inst: dict[int, BsInst],
        basis_load: dict[int, tuple[int, str]],
    ) -> bool:
        if var_id in basis_load:
            return True
        inst = def_inst.get(var_id)
        if inst is None or isinstance(inst, BsNot):
            return False
        if isinstance(inst, BsAssign) and isinstance(inst.operand1, int):
            return self._expr_guaranteed_masked(inst.operand1, def_inst, basis_load)
        if isinstance(inst, BsAnd) and isinstance(inst.operand1, int) and isinstance(inst.operand2, int):
            return self._expr_guaranteed_masked(
                inst.operand1, def_inst, basis_load
            ) or self._expr_guaranteed_masked(inst.operand2, def_inst, basis_load)
        if isinstance(inst, (BsOr, BsXor)) and isinstance(inst.operand1, int) and isinstance(inst.operand2, int):
            return self._expr_guaranteed_masked(
                inst.operand1, def_inst, basis_load
            ) and self._expr_guaranteed_masked(inst.operand2, def_inst, basis_load)
        return False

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
        consumers = self._collect_consumers(insts)
        basis_load: dict[int, tuple[int, str]] = {}
        def_inst: dict[int, BsInst] = {}
        redefined: set[int] = set()

        for inst in insts:
            if isinstance(inst, BsWhile):
                continue
            if not isinstance(inst.ret, int) or inst.ret < 0:
                continue
            if inst.ret in def_inst or inst.ret in basis_load:
                redefined.add(inst.ret)
                def_inst.pop(inst.ret, None)
                basis_load.pop(inst.ret, None)
                continue
            if inst.ret in redefined:
                continue
            if isinstance(inst, BsStreamLoad):
                offset_expr = self._parse_stream_offset(inst.stream_index)
                if offset_expr is not None:
                    basis_load[inst.ret] = (inst.operand1, offset_expr)
            elif isinstance(inst, (*PURE_BITWISE_TYPES, BsAdvance)):
                def_inst[inst.ret] = inst

        check_memo: dict[tuple[int, int], tuple[bool, bool]] = {}
        flattenable_adv_ids: set[int] = set()
        for inst in insts:
            if (
                isinstance(inst, BsAdvance)
                and inst.operation in SYNC_RIGHT_OPS
                and inst.dymatic_offset is None
                and 1 <= inst.operand2 <= self.max_shift
                and isinstance(inst.ret, int)
                and inst.ret not in while_vars
                and inst.ret not in redefined
            ):
                ok, _ = self._can_flatten(
                    inst.operand1,
                    inst.operand2,
                    def_inst,
                    basis_load,
                    while_vars,
                    check_memo,
                    set(),
                )
                if ok:
                    flattenable_adv_ids.add(inst.ret)

        if not flattenable_adv_ids:
            return insts, var_name_map

        # Identify which flattenable BsAdvance / BsAnd nodes only feed larger
        # flattenable AND-chains so we skip emitting dead intermediate trees.
        chain_node_ids: set[int] = set(flattenable_adv_ids)
        changed = True
        while changed:
            changed = False
            for inst in insts:
                if (
                    isinstance(inst, BsAnd)
                    and isinstance(inst.ret, int)
                    and inst.ret not in chain_node_ids
                    and inst.ret not in while_vars
                    and inst.ret not in redefined
                    and (inst.operand1 in chain_node_ids or inst.operand2 in chain_node_ids)
                ):
                    # Only pull BsAnd into the chain if its operands form a pure AND-chain.
                    terms = self._extract_and_chain(
                        inst.ret, 0, def_inst, basis_load, while_vars, flattenable_adv_ids
                    )
                    if terms is not None:
                        chain_node_ids.add(inst.ret)
                        changed = True

        # A chain node is dead (absorbed into a parent root) if every consumer
        # is also inside chain_node_ids.
        dead_chain_ids: set[int] = set()
        root_chain_ids: set[int] = set()
        for nid in chain_node_ids:
            cons = consumers.get(nid, [])
            if cons and all(
                isinstance(c.ret, int) and c.ret in chain_node_ids for c in cons
            ):
                dead_chain_ids.add(nid)
            else:
                root_chain_ids.add(nid)

        prev_var_for_basis: dict[int, int] = {}
        prev_inst_after_load: dict[int, list[BsInst]] = {}

        def emit_prev_basis(basis_id: int) -> int:
            if basis_id in prev_var_for_basis:
                return prev_var_for_basis[basis_id]
            stream_ptr_id, offset_expr = basis_load[basis_id]
            prev_id, prev_name = self._new_var(var_name_map, next_id, "_prev_basis")
            basis_name = var_name_map[basis_id]
            stream_name = var_name_map[stream_ptr_id]
            ptr_expr = (
                stream_name if offset_expr == "0" else f"{stream_name} + {offset_expr}"
            )
            prev_str = (
                f"uint32_t {prev_name} = bs_prev_word("
                f"{basis_name}, {ptr_expr}, idx, n_unit_basic);"
            )
            prev_inst_after_load.setdefault(basis_id, []).append(
                BsStr((prev_str,), prev_id)
            )
            prev_var_for_basis[basis_id] = prev_id
            return prev_id

        def emit_fold_root(ret_id: int, terms: list[tuple[int, int]]) -> list[BsInst]:
            # Group unique terms by shift distance d.
            by_shift: dict[int, list[int]] = {}
            seen: set[tuple[int, int]] = set()
            for leaf_id, d in terms:
                if (leaf_id, d) in seen:
                    continue
                seen.add((leaf_id, d))
                by_shift.setdefault(d, []).append(leaf_id)

            ret_name = var_name_map[ret_id]
            acc_id, acc_name = self._new_var(var_name_map, next_id, "_fold_acc")
            shift_order = sorted(by_shift.keys(), reverse=True)
            out_insts: list[BsInst] = []
            # Declare accumulator initialized to all-ones.
            out_insts.append(BsStr((f"uint32_t {acc_name} = 0xFFFFFFFFU;",), acc_id))

            max_unmasked_shift = 0
            open_braces = 0
            for pos, d in enumerate(shift_order):
                if self.early_exit and pos > 0:
                    out_insts.append(BsStr((f"if ({acc_name} != 0U) {{",), -1))
                    open_braces += 1
                block_lines: list[str] = ["{"]
                basis_local: dict[int, str] = {}
                local_memo: dict[int, str] = {}
                tmp_idx = [0]
                for leaf_id in by_shift[d]:
                    expr_name, masked = self._emit_folded_expr(
                        leaf_id,
                        d,
                        def_inst,
                        basis_load,
                        var_name_map,
                        basis_local,
                        local_memo,
                        block_lines,
                        tmp_idx,
                        prev_var_for_basis,
                        emit_prev_basis,
                    )
                    if not masked and d > max_unmasked_shift:
                        max_unmasked_shift = d
                    block_lines.append(f"{acc_name} &= {expr_name};")
                block_lines.append("}")
                out_insts.append(BsStr(("\n".join(block_lines),), -1))

            for _ in range(open_braces):
                out_insts.append(BsStr(("}",), -1))

            if max_unmasked_shift > 0:
                out_insts.append(
                    BsStr(
                        (
                            f"uint32_t {ret_name} = bs_shift_r_mask("
                            f"{acc_name}, idx, n_unit_basic, {max_unmasked_shift});",
                        ),
                        ret_id,
                    )
                )
            else:
                out_insts.append(BsStr((f"uint32_t {ret_name} = {acc_name};",), ret_id))
            return out_insts

        new_insts: list[BsInst] = []
        load_positions: dict[int, int] = {}

        # Fallback recursive emitter only for non-AND flattenable roots (e.g. OR/XOR).
        shift_memo: dict[tuple[int, int], tuple[int, bool]] = {}

        def materialize_fallback(
            var_id: int, shift_k: int, out_list: list[BsInst]
        ) -> tuple[int, bool]:
            if shift_k == 0:
                return var_id, True
            key = (var_id, shift_k)
            if key in shift_memo:
                return shift_memo[key]
            if var_id in basis_load:
                prev_id = emit_prev_basis(var_id)
                res_id, _ = self._new_var(var_name_map, next_id, f"_shf_{shift_k}")
                shf_inst = BsAdvance((var_id, shift_k), res_id)
                shf_inst.operation = "BSAdvanceRightShiftLocal"
                shf_inst.prev_var = prev_id
                out_list.append(shf_inst)
                shift_memo[key] = (res_id, True)
                return res_id, True
            src_inst = def_inst[var_id]
            if isinstance(src_inst, BsAssign) and isinstance(src_inst.operand1, int):
                res = materialize_fallback(src_inst.operand1, shift_k, out_list)
                shift_memo[key] = res
                return res
            if isinstance(src_inst, BsAdvance):
                res = materialize_fallback(
                    src_inst.operand1, shift_k + src_inst.operand2, out_list
                )
                shift_memo[key] = res
                return res
            if isinstance(src_inst, BsNot) and isinstance(src_inst.operand1, int):
                op1_id, _ = materialize_fallback(src_inst.operand1, shift_k, out_list)
                res_id, _ = self._new_var(var_name_map, next_id, f"_snot_{shift_k}")
                out_list.append(BsNot((op1_id,), res_id))
                shift_memo[key] = (res_id, False)
                return res_id, False
            if isinstance(src_inst, (BsAnd, BsOr, BsXor)) and isinstance(src_inst.operand1, int) and isinstance(src_inst.operand2, int):
                op1_id, m1 = materialize_fallback(src_inst.operand1, shift_k, out_list)
                op2_id, m2 = materialize_fallback(src_inst.operand2, shift_k, out_list)
                res_id, _ = self._new_var(var_name_map, next_id, f"_sbit_{shift_k}")
                if isinstance(src_inst, BsAnd):
                    out_list.append(BsAnd((op1_id, op2_id), res_id))
                    masked_out = m1 or m2
                elif isinstance(src_inst, BsOr):
                    out_list.append(BsOr((op1_id, op2_id), res_id))
                    masked_out = m1 and m2
                else:
                    out_list.append(BsXor((op1_id, op2_id), res_id))
                    masked_out = m1 and m2
                shift_memo[key] = (res_id, masked_out)
                return res_id, masked_out
            raise RuntimeError(f"Unexpected instruction in flatten_advance fallback: {src_inst}")

        for inst in insts:
            if isinstance(inst.ret, int) and inst.ret in dead_chain_ids:
                continue
            if isinstance(inst.ret, int) and inst.ret in root_chain_ids:
                terms = self._extract_and_chain(
                    inst.ret, 0, def_inst, basis_load, while_vars, flattenable_adv_ids
                )
                if terms is not None:
                    new_insts.extend(emit_fold_root(inst.ret, terms))
                    continue
                if isinstance(inst, BsAdvance):
                    _, has_not = check_memo.get((inst.operand1, inst.operand2), (True, True))
                    emitted: list[BsInst] = []
                    res_id, masked = materialize_fallback(
                        inst.operand1, inst.operand2, emitted
                    )
                    new_insts.extend(emitted)
                    if has_not and not masked:
                        ret_name = var_name_map[inst.ret]
                        raw_name = var_name_map[res_id]
                        new_insts.append(
                            BsStr(
                                (
                                    f"uint32_t {ret_name} = bs_shift_r_mask("
                                    f"{raw_name}, idx, n_unit_basic, {inst.operand2});",
                                ),
                                inst.ret,
                            )
                        )
                    else:
                        new_insts.append(BsAssign((res_id,), inst.ret))
                    continue

            new_insts.append(inst)
            if isinstance(inst, BsStreamLoad) and inst.ret in basis_load:
                load_positions[inst.ret] = len(new_insts) - 1

        if prev_inst_after_load:
            final_insts: list[BsInst] = []
            for idx_pos, inst in enumerate(new_insts):
                final_insts.append(inst)
                if (
                    isinstance(inst, BsStreamLoad)
                    and inst.ret in prev_inst_after_load
                    and load_positions.get(inst.ret) == idx_pos
                ):
                    final_insts.extend(prev_inst_after_load[inst.ret])
            return final_insts, var_name_map

        return new_insts, var_name_map
