from __future__ import annotations

import networkx as nx
import time

from ..inst import BsAssign, BsInst, BsInstType, BsStr, OperandValue, VarNameMap
from ..passes.pass_utils import (
    update_insts,
    build_graph,
    get_var_by_name,
)
from ..log import MyLogger
from .. import config as cfg
from ..tool import global_timer


class short_circuit_pass:
    def __init__(self, profile: bool = False) -> None:
        self.pass_name: str = "short_circuit"
        self.profile: bool = profile

    def get_and_chains(
        self, insts: list[BsInst], var_name_map: VarNameMap, G: nx.DiGraph[int]
    ) -> list[list[int]]:
        and_chains: list[list[int]] = []
        roots = [r for r in range(8) if r in G]
        end_node = len(insts) - 1
        if end_node not in G or not roots:
            return and_chains

        # Restrict to nodes reachable from roots and able to reach end_node
        from_roots: set[int] = set()
        for r in roots:
            if r not in from_roots:
                from_roots.add(r)
                from_roots.update(nx.descendants(G, r))
        to_end = nx.ancestors(G, end_node) | {end_node}
        valid = from_roots & to_end
        if not valid:
            return and_chains

        skip_types = (BsInstType.WHILE, BsInstType.ASSIGN, BsInstType.ADVANCE)

        # For each valid node, compute next reachable AND nodes through 0+ skip_types nodes
        and_succs: dict[int, list[int]] = {}
        has_and_pred: set[int] = set()
        has_non_and_pred: set[int] = set()

        def _next_ands(start: int) -> list[int]:
            res: list[int] = []
            stack = [v for v in G.successors(start) if v in valid]
            seen: set[int] = set()
            while stack:
                v = stack.pop()
                if v in seen:
                    continue
                seen.add(v)
                t = insts[v].type
                if t == BsInstType.AND:
                    res.append(v)
                elif t in skip_types:
                    for w in G.successors(v):
                        if w in valid and w not in seen:
                            stack.append(w)
            return res

        for u in valid:
            if insts[u].type == BsInstType.AND:
                succs = _next_ands(u)
                and_succs[u] = succs
                for v in succs:
                    has_and_pred.add(v)
                for p in G.predecessors(u):
                    if p in valid and insts[p].type != BsInstType.AND and insts[p].type not in skip_types:
                        has_non_and_pred.add(u)
                        break

        # Start DFS only from AND nodes that have a non-AND predecessor (or no AND predecessor)
        start_nodes = [
            u
            for u in sorted(and_succs)
            if u not in has_and_pred or u in has_non_and_pred
        ]
        for start in start_nodes:
            stack: list[tuple[int, list[int]]] = [(start, [start])]
            while stack:
                u, chain = stack.pop()
                succs = and_succs.get(u, [])
                if not succs:
                    and_chains.append(chain)
                else:
                    for v in succs:
                        stack.append((v, chain + [v]))

        return and_chains

    def check_and_chain_overlap(
        self, start_node: int, end_node: int, removed_nodes: list[list[int]]
    ) -> bool:
        if start_node >= end_node:
            raise ValueError(
                f"start_node should be less than end_node: start_node={start_node}, end_node={end_node}"
            )
        for removed_node in removed_nodes:
            started = removed_node[0]
            ended = removed_node[1]
            if start_node <= started and end_node >= started:
                return True
            if start_node >= started and start_node <= ended:
                return True
        return False

    def remove_duplicate_sub_and_chains(self, and_chains: list[list[int]]) -> list[list[int]]:
        # Remove duplicate chains and subchains
        and_chain_strings = [",".join(map(str, a)) for a in and_chains]
        unique_strings: list[str] = []
        unique_and_chain: list[list[int]] = []
        for a_id, a_s in enumerate(and_chain_strings):
            if not any(a_s in existing for existing in unique_strings):
                unique_strings.append(a_s)
                unique_and_chain.append(and_chains[a_id])
        return unique_and_chain

    def _hoist_escaping_pure_bitwise(
        self,
        insts: list[BsInst],
        and_chains: list[list[int]],
        short_circuit_start_pos: int,
    ) -> list[BsInst]:
        """Hoist single-def pure-bitwise defs that escape short-circuit regions.

        Moving these definitions right before the chain's start_node avoids
        duplicating DAGs (unlike rematerialization) while letting the
        downstream use_var_map check accept long literal chains.
        """
        pure_types = (
            BsInstType.NOT,
            BsInstType.AND,
            BsInstType.OR,
            BsInstType.XOR,
            BsInstType.ASSIGN,
        )
        def_counts: dict[OperandValue, int] = {}
        def_pos: dict[OperandValue, int] = {}
        use_var_map: dict[OperandValue, list[int]] = {}
        for inst_id, inst in enumerate(insts):
            if inst.type in (BsInstType.WHILE, BsInstType.STR):
                continue
            if inst.ret != -1:
                def_counts[inst.ret] = def_counts.get(inst.ret, 0) + 1
                def_pos[inst.ret] = inst_id
            n_ops = 1 if inst.type == BsInstType.ADVANCE else inst.n_operand
            for op in inst.operands[:n_ops]:
                if op in use_var_map:
                    use_var_map[op].append(inst_id)
                else:
                    use_var_map[op] = [inst_id]

        # Collect (inst_idx -> target_start_idx) for non-overlapping chains.
        hoist_target: dict[int, int] = {}
        accepted_spans: list[list[int]] = []
        for and_chain in and_chains:
            start_node = and_chain[short_circuit_start_pos]
            end_node = and_chain[-1]
            if self.check_and_chain_overlap(start_node, end_node, accepted_spans):
                continue
            chain_set = set(and_chain)
            escaping: list[int] = []
            for idx in range(start_node + 1, end_node):
                inst = insts[idx]
                if inst.type == BsInstType.STR:
                    continue
                ret_id = inst.ret
                uses = use_var_map.get(ret_id)
                if uses and any(u > end_node for u in uses):
                    escaping.append(idx)
            if not escaping:
                accepted_spans.append([start_node, end_node])
                continue

            # Walk backward to build the pure-bitwise closure inside (start_node, end_node).
            to_hoist: set[int] = set()
            stack = list(escaping)
            can_hoist = True
            while stack:
                idx = stack.pop()
                if idx in to_hoist:
                    continue
                if idx in chain_set:
                    can_hoist = False
                    break
                inst = insts[idx]
                if inst.type not in pure_types:
                    can_hoist = False
                    break
                if def_counts.get(inst.ret, 0) != 1:
                    can_hoist = False
                    break
                to_hoist.add(idx)
                for op in inst.operands[: inst.n_operand]:
                    if isinstance(op, int):
                        d = def_pos.get(op)
                        if d is None or def_counts.get(op, 0) != 1:
                            # Allow constants/params not in def_pos? No, only hoist if defined <= start_node.
                            if d is None and op != 0:
                                can_hoist = False
                                break
                        elif d == start_node:
                            # Hoisted defs are inserted before start_node, so they cannot read start_node.
                            can_hoist = False
                            break
                        elif d > start_node:
                            if d > end_node:
                                can_hoist = False
                                break
                            stack.append(d)
                if not can_hoist:
                    break
            if can_hoist and to_hoist:
                accepted_spans.append([start_node, end_node])
                for idx in to_hoist:
                    prev = hoist_target.get(idx)
                    if prev is None or start_node < prev:
                        hoist_target[idx] = start_node

        if not hoist_target:
            return insts

        by_target: dict[int, list[int]] = {}
        for idx, target in hoist_target.items():
            by_target.setdefault(target, []).append(idx)
        for target in by_target:
            by_target[target].sort()

        rebuilt: list[BsInst] = []
        for idx, inst in enumerate(insts):
            if idx in by_target:
                for h_idx in by_target[idx]:
                    rebuilt.append(insts[h_idx])
            if idx in hoist_target:
                continue
            rebuilt.append(inst)
        return rebuilt

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        new_insts = insts.copy()
        insert_insts: dict[BsInst, int] = {}  # inst -> pos_id
        start_time = time.time()
        G = build_graph(insts, var_name_map)
        end_time = time.time()
        MyLogger.debug(
            f"[short_circuit] build graph in {end_time - start_time:.2f} seconds"
        )
        and_chains = self.get_and_chains(insts, var_name_map, G)

        short_circuit_start_pos = cfg.GLOBAL_CONFIG["pass_short_circuit_start"]
        short_circuit_interval = cfg.GLOBAL_CONFIG["pass_short_circuit_interval"]
        if short_circuit_interval == 0:
            short_circuit_interval = 1
        if short_circuit_interval < short_circuit_start_pos:
            short_circuit_start_pos = short_circuit_interval
        # Process and_chains.
        # and_chains start from the first advance inst.
        first_adv_inst_pos = -1
        for inst_id, inst in enumerate(insts):
            if inst.type == BsInstType.ADVANCE:
                first_adv_inst_pos = inst_id
                break
        new_and_chains: list[list[int]] = []
        for and_chain in and_chains:
            for rnode_id, rnode in enumerate(and_chain):
                if rnode > first_adv_inst_pos:
                    new_and_chains.append(and_chain[rnode_id:])
                    break
        # Remove and chains with less than 3 nodes
        new_and_chains = [
            x for x in new_and_chains if len(x) > short_circuit_start_pos + 3
        ]
        # Remove duplicate and chains
        new_and_chains = self.remove_duplicate_sub_and_chains(new_and_chains)
        # Sort by chain length
        new_and_chains = sorted(new_and_chains, key=len, reverse=True)

        and_chains = new_and_chains

        # Break the chain at OR nodes
        new_and_chains = []
        for and_chain in and_chains:
            break_and_chain: list[int] = []
            for a_node_id in range(len(and_chain) - 1):
                a_node = and_chain[a_node_id]
                a_node_next = and_chain[a_node_id + 1]
                break_and_chain.append(a_node)
                chain_rets = {insts[n].ret for n in and_chain}
                for inst_test in insts[a_node + 1 : a_node_next]:
                    if inst_test.type == BsInstType.SCANTHRU or (
                        inst_test.type == BsInstType.OR
                        and any(op in chain_rets for op in inst_test.operands[: inst_test.n_operand])
                    ):
                        new_and_chains.append(break_and_chain)
                        break_and_chain = []
                        break
            break_and_chain.append(and_chain[-1])
            new_and_chains.append(break_and_chain)

        # Remove and chains with less than 3 nodes
        new_and_chains = [
            x for x in new_and_chains if len(x) > short_circuit_start_pos + 3
        ]
        # Remove duplicate and chains
        new_and_chains = self.remove_duplicate_sub_and_chains(new_and_chains)
        # Sort by chain length
        new_and_chains = sorted(new_and_chains, key=len, reverse=True)
        and_chains = new_and_chains

        # Hoist pure-bitwise defs that escape candidate chains so long literal chains
        # can be short-circuited without duplicating instructions.
        hoisted_insts = self._hoist_escaping_pure_bitwise(
            insts, and_chains, short_circuit_start_pos
        )
        if hoisted_insts is not insts:
            insts = hoisted_insts
            new_insts = insts.copy()
            G = build_graph(insts, var_name_map)
            and_chains = self.get_and_chains(insts, var_name_map, G)
            first_adv_inst_pos = -1
            for inst_id, inst in enumerate(insts):
                if inst.type == BsInstType.ADVANCE:
                    first_adv_inst_pos = inst_id
                    break
            new_and_chains = []
            for and_chain in and_chains:
                for rnode_id, rnode in enumerate(and_chain):
                    if rnode > first_adv_inst_pos:
                        new_and_chains.append(and_chain[rnode_id:])
                        break
            new_and_chains = [
                x for x in new_and_chains if len(x) > short_circuit_start_pos + 3
            ]
            new_and_chains = self.remove_duplicate_sub_and_chains(new_and_chains)
            new_and_chains = sorted(new_and_chains, key=len, reverse=True)
            and_chains = new_and_chains
            new_and_chains = []
            for and_chain in and_chains:
                break_and_chain = []
                for a_node_id in range(len(and_chain) - 1):
                    a_node = and_chain[a_node_id]
                    a_node_next = and_chain[a_node_id + 1]
                    break_and_chain.append(a_node)
                    chain_rets = {insts[n].ret for n in and_chain}
                    for inst_test in insts[a_node + 1 : a_node_next]:
                        if inst_test.type == BsInstType.SCANTHRU or (
                            inst_test.type == BsInstType.OR
                            and any(op in chain_rets for op in inst_test.operands[: inst_test.n_operand])
                        ):
                            new_and_chains.append(break_and_chain)
                            break_and_chain = []
                            break
                break_and_chain.append(and_chain[-1])
                new_and_chains.append(break_and_chain)
            new_and_chains = [
                x for x in new_and_chains if len(x) > short_circuit_start_pos + 3
            ]
            new_and_chains = self.remove_duplicate_sub_and_chains(new_and_chains)
            new_and_chains = sorted(new_and_chains, key=len, reverse=True)
            and_chains = new_and_chains

        # Avoid jump over used variables
        use_var_map: dict[OperandValue, list[int]] = {}  # var_id -> [used_inst_id]
        for inst_id, inst in enumerate(insts):
            if inst.type in [BsInstType.WHILE, BsInstType.STR]:
                continue
            n_operands = inst.n_operand
            if inst.type == BsInstType.ADVANCE:
                n_operands = 1
            for operand in inst.operands[:n_operands]:
                if operand in use_var_map:
                    use_var_map[operand].append(inst_id)
                else:
                    use_var_map[operand] = [inst_id]
        new_and_chains = []
        for and_chain in and_chains:
            and_chain_end = and_chain[-1]
            remove_flag = False
            for and_chain_inst_id in range(and_chain[short_circuit_start_pos] + 1, and_chain_end):
                if insts[and_chain_inst_id].type in [BsInstType.STR]:
                    continue
                ret_id = insts[and_chain_inst_id].ret
                if ret_id in use_var_map:
                    for use_pos in use_var_map[ret_id]:
                        if use_pos > and_chain_end:
                            remove_flag = True
                            break
            if not remove_flag:
                new_and_chains.append(and_chain)
        and_chains = new_and_chains

        for and_chain_id, and_chain in enumerate(and_chains):
            MyLogger.debug(
                f"[short_circuit] and_chain candidate {and_chain_id}: {and_chain}"
            )
            and_chain_ret_str = ""
            for rnode in and_chain:
                and_chain_ret_str += f"{var_name_map[insts[rnode].ret]}, "
            MyLogger.debug(
                f"[short_circuit] and_chain candidate {and_chain_id} name: [{and_chain_ret_str}]"
            )
        removed_nodes: list[list[int]] = []
        removed_inst_num = 0
        removed_chain_num = 0
        for and_chain in and_chains:
            start_node = and_chain[short_circuit_start_pos]
            end_node = and_chain[-1]
            # Avoid deleting nodes that have been removed

            if self.check_and_chain_overlap(start_node, end_node, removed_nodes):
                continue
            else:
                removed_nodes.append([start_node, end_node])
            MyLogger.debug(
                f"[short_circuit] delete and_chain: {and_chain}. ({end_node - start_node + 1} insts, interval={short_circuit_interval})"
            )

            last_cc_adv_mem_store_inst_id: int | None = None
            for rev_and_chin_inst_id in range(end_node, start_node, -1):
                rev_inst = insts[rev_and_chin_inst_id]
                if (
                    isinstance(rev_inst, BsStr)
                    and "advance_memory[" in rev_inst.str
                ):
                    last_cc_adv_mem_store_inst_id = rev_and_chin_inst_id
                    break

            if last_cc_adv_mem_store_inst_id:
                MyLogger.debug(
                    f"[short_circuit] last_cc_adv_mem_store_inst_id: {last_cc_adv_mem_store_inst_id}"
                )
                for and_chain_node_id in reversed(and_chain):
                    if and_chain_node_id < last_cc_adv_mem_store_inst_id:
                        end_node = and_chain_node_id
                        break
            and_chain = and_chain[: and_chain.index(end_node) + 1]
            MyLogger.debug(
                f"[short_circuit] exclude cc_adv mem. and_chain: {and_chain}. ({end_node - start_node + 1} insts, interval={short_circuit_interval})"
            )

            interval_list = range(
                short_circuit_interval,
                len(and_chain[short_circuit_start_pos:]),
                short_circuit_interval,
            )
            inserted_node: list[int] = []
            inserted_node2: list[int] = []
            if cfg.GLOBAL_CONFIG["pass_short_circuit_syncpoint"]:
                for and_chain_node_id, and_chain_node_id_next in zip(
                    interval_list, interval_list[1:]
                ):
                    # Check if there is a sync between two and nodes
                    and_chain_inst_id = and_chain[and_chain_node_id]
                    and_chain_inst_id_next = and_chain[and_chain_node_id_next]
                    and_chain_inst = insts[and_chain_inst_id]
                    ret_id = and_chain_inst.ret
                    for inst_id in range(and_chain_inst_id, and_chain_inst_id_next):
                        cur_inst = insts[inst_id]
                        if (
                            isinstance(cur_inst, BsStr)
                            and "sync" in cur_inst.str
                        ):
                            MyLogger.debug(
                                f"[short_circuit] Insert block_all_zeros at sync point: inst_id={inst_id}, check={var_name_map[ret_id]}, label=LABEL{removed_chain_num}."
                            )
                            str_if_inst = BsStr(
                                (
                                    f"if (block_all_zeros_{cfg.GLOBAL_CONFIG["pass_zbs_skipping"]}({var_name_map[ret_id]}, &zero_flag)) {{ goto LABEL{removed_chain_num}; }}",
                                )
                            )
                            str_if_inst.comment = "sync point"
                            new_insts[inst_id] = str_if_inst
                            inserted_node.append(and_chain_inst_id)
                            break
                        elif cur_inst.type == BsInstType.WHILE:
                            MyLogger.debug(
                                f"[short_circuit] Insert block_all_zeros at sync point: inst_id={inst_id}, check={var_name_map[ret_id]}, label=LABEL{removed_chain_num}."
                            )
                            str_if_inst = BsStr(
                                (
                                    f"if (block_all_zeros_{cfg.GLOBAL_CONFIG["pass_zbs_skipping"]}({var_name_map[ret_id]}, &zero_flag)) {{ goto LABEL{removed_chain_num}; }}",
                                )
                            )
                            str_if_inst.comment = "sync point"
                            insert_insts[str_if_inst] = inst_id
                            inserted_node.append(and_chain_inst_id)
                            break

            # Insert branch with fixed interval in and_chain.
            if cfg.GLOBAL_CONFIG["pass_short_circuit_interval_disable"] == 0:
                for and_inst_id in interval_list:
                    and_node = and_chain[and_inst_id]  # id in insts
                    if any(
                        and_node_check in inserted_node
                        for and_node_check in and_chain[
                            and_inst_id : and_inst_id + short_circuit_interval
                        ]
                    ):
                        continue
                    # Skip inserting a barrier-cost check when the tail has fewer than 2 advances
                    # (and no match_star / scan_thru / while) before the label.
                    label_pos = last_cc_adv_mem_store_inst_id if last_cc_adv_mem_store_inst_id else end_node
                    adv_count = 0
                    has_expensive_tail = False
                    for k in range(and_node + 1, label_pos + 1):
                        t = insts[k].type
                        if t in (
                            BsInstType.MATCHSTAR,
                            BsInstType.SCANTHRU,
                            BsInstType.SCANTHRUSTREAM,
                            BsInstType.WHILE,
                        ):
                            has_expensive_tail = True
                            break
                        if t == BsInstType.ADVANCE:
                            adv_count += 1
                            if adv_count >= 2:
                                has_expensive_tail = True
                                break
                    if not has_expensive_tail:
                        continue
                    and_inst = insts[and_node]
                    ret_id = and_inst.ret
                    str_if_inst = BsStr(
                        (
                            f"if (block_all_zeros_{cfg.GLOBAL_CONFIG["pass_zbs_skipping"]}({var_name_map[ret_id]}, &zero_flag)) {{ goto LABEL{removed_chain_num}; }}",
                        )
                    )
                    insert_insts[str_if_inst] = and_node + 1
                    inserted_node2.append(and_node)
                    MyLogger.debug(
                        f"[short_circuit] Insert block_all_zeros at node {and_node}: ret={var_name_map[ret_id]}."
                    )

            # Define var to 0 outside the loop
            if len(inserted_node2) > 0 or len(inserted_node) > 0:
                set_zero_var_id: list[int | tuple[int, ...]] = []
                zero_var_id = get_var_by_name("0", var_name_map)
                if last_cc_adv_mem_store_inst_id:
                    body_1_insts = insts[
                        start_node + 1 : last_cc_adv_mem_store_inst_id + 1
                    ]
                else:
                    body_1_insts = insts[start_node + 1 : end_node + 1]
                for body_1_inst in body_1_insts:
                    ret_var_id = body_1_inst.ret
                    if ret_var_id in set_zero_var_id:
                        continue
                    if body_1_inst.type == BsInstType.STR:
                        continue
                    assert zero_var_id is not None
                    assert isinstance(zero_var_id, int) or isinstance(zero_var_id, str)
                    zero_inst = BsAssign((zero_var_id,), ret_var_id)
                    insert_insts[zero_inst] = start_node
                    set_zero_var_id.append(ret_var_id)

                # Insert branch label at the end of the and_chain.
                str_lable_inst = BsStr((f"LABEL{removed_chain_num}:",))
                if last_cc_adv_mem_store_inst_id:
                    while insts[last_cc_adv_mem_store_inst_id].type == BsInstType.STR:
                        last_cc_adv_mem_store_inst_id -= 1
                    insert_insts[str_lable_inst] = last_cc_adv_mem_store_inst_id + 1
                else:
                    insert_insts[str_lable_inst] = end_node + 1
                removed_chain_num += 1
                removed_inst_num += end_node - start_node + 1

        update_insts(new_insts, insert_insts)
        end_time = time.time()
        MyLogger.debug(
            f"[short_circuit]: process chain {end_time - start_time:.2f} seconds"
        )
        MyLogger.debug(
            f"[short_circuit] skip {removed_inst_num} insts on {removed_chain_num} chains "
        )
        if cfg.GLOBAL_CONFIG["pass_inst_stats"]:
            global_timer.inst_result["removed_chain_num"] = (
                global_timer.inst_result.get("removed_chain_num", 0) + removed_chain_num
            )
            global_timer.inst_result["removed_inst_num"] = (
                global_timer.inst_result.get("removed_inst_num", 0) + removed_inst_num
            )

        return new_insts, var_name_map
