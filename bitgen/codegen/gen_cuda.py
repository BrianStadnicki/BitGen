from io import TextIOWrapper
import os
import math
import re

from .gen import Generator
from ..inst import (
    BsAdvance,
    BsIf,
    BsInst,
    BsInstType,
    BsScanThru,
    BsScanThruStream,
    BsStreamDefine,
    BsStreamLoad,
    BsWhile,
    VarDefineMap,
    VarKey,
    VarNameMap,
)
from .. import config as cfg
from ..passes.pass_utils import break_insts
from ..tool import global_timer


class CudaGenerator(Generator):

    def __init__(
        self,
        insts_list: list[list[BsInst]],
        var_name_map_list: list[VarNameMap],
        regex_list: list[list[str]] | list[str] | None = None,
    ) -> None:
        super().__init__(insts_list, var_name_map_list, regex_list)
        self.kernel_wrapper_file_handler: TextIOWrapper | None = None
        self.kernel_file_handler: TextIOWrapper | None = None
        self.tmp_streams_num: int = 0
        self.parallel_compile: int = cfg.GLOBAL_CONFIG["parallel_compile_cuda"]

    def close(self) -> None:
        if self.kernel_wrapper_file_handler is not None:
            self.kernel_wrapper_file_handler.close()
            self.kernel_wrapper_file_handler = None
        if self.kernel_file_handler is not None:
            self.kernel_file_handler.close()
            self.kernel_file_handler = None

    def __del__(self) -> None:
        self.close()

    def get_var_by_name(self, var_name: str, var_name_map: VarNameMap) -> VarKey | None:
        for var in var_name_map:
            if var_name_map[var] == var_name:
                return var
        return None

    def get_max_advance_num(self, insts: list[BsInst]) -> int:
        max_advance_offset = 0
        for inst in insts:
            if inst.type == BsInstType.ADVANCE:
                max_advance_offset += 1
        return max_advance_offset

    def estimate_group_cost(self, insts: list[BsInst], uses_warp_halo: bool) -> float:
        cost = 0.0
        for inst in insts:
            if isinstance(inst, BsIf):
                cost += self.estimate_group_cost(inst.body_1.body, uses_warp_halo)
                if getattr(inst, "body_2", None) is not None and inst.body_2 is not None:
                    cost += self.estimate_group_cost(inst.body_2.body, uses_warp_halo)
            elif inst.type == BsInstType.STREAMLOAD:
                cost += 3.0
            elif inst.type == BsInstType.ADVANCE:
                cost += 2.0 if uses_warp_halo else 4.0
            elif inst.type == BsInstType.MATCHSTAR:
                cost += 8.0
            elif inst.type == BsInstType.STREAMSTORE:
                cost += 2.0
            else:
                cost += 1.0
        if not uses_warp_halo:
            # Dynamic advance loops pay extra shared-memory and __syncthreads() overhead.
            cost *= 1.25
        return cost

    def _warp_halo_lanes(self, insts: list[BsInst]) -> int:
        """Return required per-warp halo lanes (1..8) for barrier-free warps, or 0.

        Requires no match_star, while, scan_thru, left-advance, or cc_advance
        shared-memory accesses. Static right-advance depth determines the number
        of invalidated leading lanes per warp: ceil(max_depth / 32).
        """
        if cfg.GLOBAL_CONFIG["pass_graph_break"] != -1:
            return 0
        if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
            return 0
        total_adv = 0
        depth: dict[int, int] = {}
        max_depth = 0
        for idx, inst in enumerate(insts):
            if inst.type in (BsInstType.WHILE, BsInstType.MATCHSTAR, BsInstType.SCANTHRU, BsInstType.SCANTHRUSTREAM):
                return 0
            if isinstance(inst, BsIf):
                # Only allow the trailing store guard wrapping BsStreamStore.
                if idx != len(insts) - 1:
                    return 0
                for sub in inst.body_1.body:
                    if sub.type != BsInstType.STREAMSTORE:
                        return 0
                    if getattr(sub, "use_or", False) or getattr(sub, "use_atomic_or", False):
                        return 0
                    if getattr(sub, "stream_index", "") != "idx":
                        return 0
                if inst.body_2 is not None and len(inst.body_2.body) > 0:
                    return 0
                continue
            if inst.type == BsInstType.STR:
                s = getattr(inst, "str", "")
                if "advance_memory[" in s:
                    return 0
                continue
            if isinstance(inst, BsAdvance):
                if not inst.operation.startswith("BSAdvanceRightFunctionSync"):
                    return 0
                if inst.operand2 != 1 or inst.dymatic_offset is not None:
                    return 0
                if inst.shared_adv_mem_offset != "0":
                    return 0
                total_adv += 1
                in_depth = depth.get(inst.operand1, 0) if isinstance(inst.operand1, int) else 0
                out_depth = in_depth + inst.operand2
                if isinstance(inst.ret, int) and inst.ret >= 0:
                    depth[inst.ret] = out_depth
                if out_depth > max_depth:
                    max_depth = out_depth
            elif isinstance(inst.ret, int) and inst.ret >= 0:
                if inst.type == BsInstType.STREAMLOAD:
                    depth[inst.ret] = 0
                else:
                    in_depth = max(
                        (
                            depth.get(op, 0)
                            for op in inst.operands[: inst.n_operand]
                            if isinstance(op, int)
                        ),
                        default=0,
                    )
                    depth[inst.ret] = in_depth
        if total_adv == 0 or max_depth == 0:
            return 0
        halo_lanes = (max_depth + 31) // 32
        max_allowed = 8
        if int(cfg.GLOBAL_CONFIG["input_chunks"]) > 1:
            max_allowed = min(max_allowed, int(cfg.GLOBAL_CONFIG["input_chunk_halo"]))
        return halo_lanes if halo_lanes <= max_allowed else 0

    def _is_warp_halo_eligible(self, insts: list[BsInst]) -> bool:
        """Return True if a fused-loop kernel can use barrier-free overlapping warps."""
        return self._warp_halo_lanes(insts) > 0

    def lower_kernel_wrapper(self) -> None:
        template_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "backend",
            "cuda",
            "template",
            (
                "template_dyn_stat.py"
                if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]
                else "template.py"
            ),
        )
        if self.kernel_wrapper_file_handler:
            with open(template_path, "r", encoding="utf-8") as f:
                template = f.read()
                self.kernel_wrapper_file_handler.write(template + "\n\n")
            if self.tmp_streams_num == 0:
                self.tmp_streams_num = 1
            self.kernel_wrapper_file_handler.write(
                f"tmp_streams_num = {self.tmp_streams_num}\n"
            )
            self.kernel_wrapper_file_handler.write(
                f"use_utf8_index = {bool(getattr(self, 'uses_utf8_index', False))}\n"
            )
        if cfg.GLOBAL_CONFIG["pass_inst_stats"]:
            global_timer.inst_result["tmem"] = (
                global_timer.inst_result.get("tmem", 0) + self.tmp_streams_num
            )

        if self.kernel_wrapper_file_handler:
            self.kernel_wrapper_file_handler.write(
                f"grid_size = {cfg.GLOBAL_CONFIG['grid_size']}  # regex_num, input_num, 1\n"
            )
            self.kernel_wrapper_file_handler.write(
                f"block_size = {cfg.GLOBAL_CONFIG['block_size']}\n"
            )

    def low_insts(
        self,
        insts: list[BsInst],
        var_name_map: VarNameMap,
        var_define_map: VarDefineMap | None,
        indent: str,
        file_handler: TextIOWrapper,
    ) -> None:
        use_shfl_adv = bool(cfg.GLOBAL_CONFIG["shfl_sync_advance"])
        use_warp_halo = bool(getattr(self, "_active_warp_halo", False))
        use_prefetch = bool(getattr(self, "_active_prefetch_basis", False))
        block_size = cfg.GLOBAL_CONFIG["block_size"][0]
        max_advance_offset_all = cfg.GLOBAL_CONFIG["pass_cc_advanced_max"]
        n_warps = (block_size + 31) // 32
        carry_base = block_size * (max_advance_offset_all + 1)
        code_lines: list[str] = []
        for _, inst in enumerate(insts):
            if (
                use_warp_halo
                and isinstance(inst, BsAdvance)
                and inst.operation.startswith("BSAdvanceRightFunctionSync")
                and inst.operand2 == 1
                and inst.dymatic_offset is None
                and inst.shared_adv_mem_offset == "0"
            ):
                inst.use_warp_halo = True
                try:
                    inst_string = inst.lower_to_cuda(var_name_map, indent, var_define_map)
                finally:
                    inst.use_warp_halo = False
            elif (
                use_shfl_adv
                and isinstance(inst, BsAdvance)
                and inst.operation.startswith("BSAdvanceRightFunctionSync")
                and inst.operand2 == 1
                and inst.dymatic_offset is None
                and inst.shared_adv_mem_offset == "0"
            ):
                parity = getattr(self, "_shfl_adv_parity", 0)
                inst.carry_buf_offset = f"{carry_base + parity * n_warps}"
                self._shfl_adv_parity = parity ^ 1
                try:
                    inst_string = inst.lower_to_cuda(var_name_map, indent, var_define_map)
                finally:
                    inst.carry_buf_offset = None
            elif (
                use_prefetch
                and isinstance(inst, BsStreamLoad)
                and (inst.stream_index == "idx" or inst.stream_index.startswith("idx "))
            ):
                ret_name = inst.get_var_name_cuda(var_name_map, inst.ret)
                op1_name = inst.get_var_name_cuda(var_name_map, inst.operand1)
                pf_expr = inst.stream_index.replace("idx", "_pf_idx", 1)
                inst_string = (
                    f"{indent}{inst.ret_type}{ret_name} = _pf_{ret_name};\n"
                    f"{indent}_pf_{ret_name} = (_pf_idx < n_unit_basic) ? {op1_name}[{pf_expr}] : 0U;"
                )
            else:
                inst_string = inst.lower_to_cuda(var_name_map, indent, var_define_map)
                if use_warp_halo and inst.type == BsInstType.STR and "block_all_zeros_" in inst_string:
                    # Keep warp_halo barrier-free by using warp-uniform __any_sync instead of __syncthreads_or.
                    inst_string = re.sub(
                        r"block_all_zeros_\w+\(([^,]+),\s*&zero_flag\)",
                        r"warp_all_zeros(\1)",
                        inst_string,
                    )
            if inst.ret is not None and var_name_map.get(inst.ret) == "SOT":
                # Also set bit 31 of SOT's source advance (Advance(~mBarrier, 1)) so downstream
                # ~(mIndexing_0 | advance) -> ScanTo does not fabricate a line start at threadIdx.x == 0.
                # Only do this when SOT is defined by BsNot (not when loaded from SOT_stream under graph break).
                adv_op = inst.operands[0]
                if inst.type == BsInstType.NOT and not isinstance(adv_op, BsInst):
                    adv_name = inst.get_var_name_cuda(var_name_map, adv_op)
                    inst_string += (
                        f"\n{indent}if (idx > 0 && threadIdx.x == 0) {{ "
                        f"{adv_name} |= 0x80000000U; SOT &= ~0x80000000U; }}"
                    )
                else:
                    inst_string += f"\n{indent}if (idx > 0 && threadIdx.x == 0) SOT &= ~0x80000000U;"
            # First 8 instructions are for bistream assignment
            # if inst_id < 8:
            #     comment_pos = inst_string.find("//")
            #     if comment_pos == -1:
            #         comment_pos = len(inst_string)
            #     inst_string = (
            #         inst_string[:comment_pos].rstrip()[:-2]
            #         + " * n_unit_basic + i];"
            #         + inst_string[comment_pos:]
            #     )
            if inst_string != "":
                code_lines.append(inst_string)
        self.add_lines(file_handler, code_lines)

    def lower_subgraph_scanthru(
        self,
        insts: list[BsInst],
        var_name_map: VarNameMap,
        var_define_map: VarDefineMap | None,
        output_var: None,
        indent: str,
        file_handler: TextIOWrapper,
    ) -> None:
        inst_scanthru: BsScanThru | None = None
        for _, inst in enumerate(insts):
            if isinstance(inst, BsScanThru):
                inst_scanthru = inst
                break
        assert inst_scanthru is not None
        op1_name = var_name_map[inst_scanthru.operand1]
        op2_name = var_name_map[inst_scanthru.operand2]
        ret_name = var_name_map[inst_scanthru.ret]
        op1_stream_id = self.get_var_by_name(op1_name + "_stream", var_name_map)
        op2_stream_id = self.get_var_by_name(op2_name + "_stream", var_name_map)
        ret_stream_id = self.get_var_by_name(ret_name + "_stream", var_name_map)
        assert isinstance(op1_stream_id, int)
        assert isinstance(op2_stream_id, int)
        assert isinstance(ret_stream_id, int)
        inst_scanthru_stream = BsScanThruStream(
            (op1_stream_id, op2_stream_id),
            ret_stream_id,
            advance_first=inst_scanthru.advance_first,
        )
        self.low_insts(
            [inst_scanthru_stream], var_name_map, var_define_map, indent, file_handler
        )

    def lower_subgraph(
        self, insts: list[BsInst], var_name_map: dict[int | str | tuple[int, ...], str], var_define_map: dict[int | str | tuple[int, ...], int] | None, output_var: None, indent: str, file_handler: TextIOWrapper
    ) -> None:
        graph_break_type = cfg.GLOBAL_CONFIG["pass_graph_break"]
        indent2 = indent + "    "
        max_advance_num = self.get_max_advance_num(insts)
        max_advance_offset = math.ceil(max_advance_num / 32)
        block_size = cfg.GLOBAL_CONFIG["block_size"][0]

        if cfg.GLOBAL_CONFIG["pass_inst_stats"]:
            global_timer.inst_result["static_advance_num_total"] = (
                global_timer.inst_result.get("static_advance_num_total", 0) + max_advance_num
            )
            global_timer.inst_result["loop"] = (
                global_timer.inst_result.get("loop", 0) + 1
            )

        warp_halo_lanes = (
            self._warp_halo_lanes(insts)
            if cfg.GLOBAL_CONFIG["warp_halo_advance"]
            else 0
        )
        warp_halo_eligible = warp_halo_lanes > 0
        self._active_warp_halo = warp_halo_eligible

        use_chunking = int(cfg.GLOBAL_CONFIG["input_chunks"]) > 1
        if graph_break_type == -1 and warp_halo_eligible:
            if insts and isinstance(insts[-1], BsIf):
                for sub in insts[-1].body_1.body:
                    if sub.type == BsInstType.STREAMSTORE:
                        sub.warp_halo = True  # type: ignore[attr-defined]
                        sub.warp_halo_lanes = warp_halo_lanes  # type: ignore[attr-defined]
                        if use_chunking:
                            sub.chunk_guard = True  # type: ignore[attr-defined]
            use_prefetch = bool(cfg.GLOBAL_CONFIG["prefetch_basis"])
            self._active_prefetch_basis = use_prefetch
            init_idx_var = "_init_idx" if use_chunking else "_lane_off"
            bound_var = "_chunk_end" if use_chunking else "n_unit_basic"
            base_init = "_scan_start" if use_chunking else "0U"
            pf_decls: list[str] = []
            pf_step_line: list[str] = []
            if use_prefetch:
                pf_step_line = [f"{indent2}uint32_t _pf_idx = idx + _step;"]
                for inst in insts:
                    if isinstance(inst, BsStreamLoad) and (
                        inst.stream_index == "idx"
                        or inst.stream_index.startswith("idx ")
                    ):
                        ret_name = inst.get_var_name_cuda(var_name_map, inst.ret)
                        op1_name = inst.get_var_name_cuda(var_name_map, inst.operand1)
                        init_expr = inst.stream_index.replace("idx", init_idx_var, 1)
                        pf_decls.append(
                            f"{indent}uint32_t _pf_{ret_name} = ({init_idx_var} < {bound_var}) ? {op1_name}[{init_expr}] : 0U;"
                        )
            init_idx_decl = (
                [f"{indent}uint32_t _init_idx = _scan_start + _lane_off;"]
                if use_chunking
                else []
            )
            # Keep warps adjacent at _base so they share L1/L2 cache lines.
            valid_lanes = 32 - warp_halo_lanes
            input_loop_start = [
                f"{indent}uint32_t _step = (blockDim.x >> 5) * {valid_lanes}U;",
                f"{indent}uint32_t _lane_off = (threadIdx.x >> 5) * {valid_lanes}U + (threadIdx.x & 31U);",
                *init_idx_decl,
                *pf_decls,
                f"{indent}for (uint32_t _base = {base_init}; _base < {bound_var}; _base += _step) {{",
                f"{indent2}uint32_t idx = _base + _lane_off;",
                *pf_step_line,
            ]
            input_loop_end = [
                f"{indent}}}",
            ]
        elif graph_break_type == -1:
            # Fuse all.
            if insts and isinstance(insts[-1], BsIf):
                for sub in insts[-1].body_1.body:
                    if sub.type == BsInstType.STREAMSTORE:
                        if max_advance_num == 0:
                            sub.use_or = True
                        if use_chunking:
                            sub.chunk_guard = True  # type: ignore[attr-defined]
            ms_insts = [inst for inst in insts if inst.type == BsInstType.MATCHSTAR]
            for carry_idx, ms_inst in enumerate(ms_insts):
                ms_inst.carry_id = carry_idx
            num_ms = len(ms_insts)
            self.max_num_ms = max(getattr(self, "max_num_ms", 0), num_ms)
            ms_carry_decl = (
                [
                    f"{indent}for (uint32_t _i = threadIdx.x; _i < {num_ms}; _i += blockDim.x) {{ ms_carry[_i] = 0U; }}",
                ]
                if num_ms > 0
                else []
            )
            # Match the 8-word-aligned _store_offset rounding so bs_match_star saves carries at the actual loop stride.
            base_store_off = (
                f"(blockDim.x > ((max(2u, ({max_advance_num} + 32) / 32 + 1) + 7u) & ~7u)"
                f" ? ((max(2u, ({max_advance_num} + 32) / 32 + 1) + 7u) & ~7u)"
                f" : (blockDim.x > 8u ? blockDim.x - 8u : 1u))"
            )
            step_setup = [
                f"{indent}uint32_t _ms_step = blockDim.x - {base_store_off};",
                *ms_carry_decl,
            ]
            dyn_idx_init = "_scan_start + threadIdx.x" if use_chunking else "threadIdx.x"
            dyn_bound = "_chunk_end" if use_chunking else "n_unit_basic"
            if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
                input_loop_start = [
                    *step_setup,
                    f"{indent}__shared__ uint32_t dynamic_adv_offset;",
                    f"{indent}__shared__ uint32_t zero_flag;",
                    f"{indent}uint32_t iter_number = 0;",
                    f"{indent}uint32_t loop_counter = 0;",
                    f"{indent}for (uint32_t idx = {dyn_idx_init}, _store_offset = 0U; idx < {dyn_bound} + threadIdx.x; _store_offset = (blockDim.x > ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) ? ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) : (blockDim.x > 8u ? blockDim.x - 8u : 1u)), idx = idx + (blockDim.x - _store_offset)) {{",
                    f"{indent2}__syncthreads();",
                    f"{indent2}if (threadIdx.x == 0) {{ dynamic_adv_offset = 0; }}",
                ]

                input_loop_end = [
                    f"{indent2}__syncthreads();", # Make sure dynamic_adv_offset is updated. 
                    f"{indent2}// assert (dynamic_adv_offset <= {block_size}*32);",
                    f'{indent2}// if (threadIdx.x == 0 && dynamic_adv_offset >= {block_size}*32) {{printf("dynamic_adv_offset error: %d\\n", dynamic_adv_offset);}}',
                    f'{indent2}// if (threadIdx.x == 0) {{printf("dynamic_adv_offset: %d\\n", dynamic_adv_offset);}}',
                    f"{indent2}if (threadIdx.x == 0) {{ dyn_stats[iter_number + 1] = dynamic_adv_offset; iter_number++;}}",
                    f"{indent}}}",
                    f"{indent}if (threadIdx.x == 0) {{ dyn_stats[0] = iter_number; }}",
                ]

            else:
                input_loop_start = [
                    *step_setup,
                    f"{indent}__shared__ uint32_t dynamic_adv_offset;",
                    f"{indent}__shared__ uint32_t zero_flag;",
                    f"{indent}uint32_t loop_counter = 0;",
                    f"{indent}for (uint32_t idx = {dyn_idx_init}, _store_offset = 0U; idx < {dyn_bound} + threadIdx.x; _store_offset = (blockDim.x > ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) ? ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) : (blockDim.x > 8u ? blockDim.x - 8u : 1u)), idx = idx + (blockDim.x - _store_offset)) {{",
                    f"{indent2}__syncthreads();",
                    f"{indent2}if (threadIdx.x == 0) {{ dynamic_adv_offset = 0; }}",
                ]

                input_loop_end = [
                    f"{indent2}__syncthreads();", # Make sure dynamic_adv_offset is updated. 
                    f"{indent2}// assert (dynamic_adv_offset <= {block_size}*32);",
                    f'{indent2}// if (threadIdx.x == 0 && dynamic_adv_offset >= {block_size}*32) {{printf("dynamic_adv_offset error: %d\\n", dynamic_adv_offset);}}',
                    f'{indent2}// if (threadIdx.x == 0) {{printf("dynamic_adv_offset: %d\\n", dynamic_adv_offset);}}',
                    f"{indent}}}",
                ]
        else:
            input_loop_start = [
                f"{indent}for (uint32_t i = 0, _store_offset = 0U; i < ceil(1.0 * n_unit_basic / (blockDim.x - {max_advance_offset})); i += 1, _store_offset = {max_advance_offset}) {{",
                f"{indent2}int idx = i * (blockDim.x - {max_advance_offset}) + threadIdx.x;",
            ]
            input_loop_end = [f"{indent2}__syncthreads();", f"{indent}}}"]

        insts_type = [inst.type for inst in insts]
        if graph_break_type != -1 and BsInstType.WHILE in insts_type:
            self.low_insts(insts, var_name_map, var_define_map, indent, file_handler)
        elif graph_break_type != -1 and BsInstType.SCANTHRU in insts_type:
            self.lower_subgraph_scanthru(
                insts, var_name_map, var_define_map, output_var, indent, file_handler
            )
        else:
            self.add_lines(file_handler, input_loop_start)
            self.low_insts(insts, var_name_map, var_define_map, indent2, file_handler)
            self.add_lines(file_handler, input_loop_end)
        self._active_warp_halo = False
        self._active_prefetch_basis = False
        self.add_lines(file_handler, f"{indent}__syncthreads();")

    # tmp_stream_map : offset, [var_stream_id]
    def reuse_tmp_stream(
        self,
        insts: list[BsInst],
        inst_id: int,
        var_name_map: VarNameMap,
        tmp_stream_map: dict[int | str, list[int]],
    ) -> int | str | None:
        if inst_id == 0:
            return None
        check_reuse_stream = insts[inst_id].ret
        check_reuse_stream_start = -1
        stream_name = var_name_map[check_reuse_stream]
        if stream_name.startswith("adv"):
            return None

        # Get the first definition of check_reuse_stream
        for iii, inst_iii in enumerate(insts):
            if isinstance(inst_iii, BsIf):
                for sub_inst in inst_iii.body_1.body:
                    if (
                        sub_inst.type == BsInstType.STREAMSTORE
                        and sub_inst.ret == check_reuse_stream
                    ):
                        check_reuse_stream_start = iii
                        break

        if check_reuse_stream_start == -1:
            return None
        for tmp_offset in reversed(tmp_stream_map.keys()):
            for var_stream_id in tmp_stream_map[tmp_offset]:
                # After definition of check_reuse_stream, var_stream_id cannot be used
                for iii in range(check_reuse_stream_start, len(insts)):
                    inst_iii = insts[iii]
                    if inst_iii.type == BsInstType.WHILE:
                        continue
                    for operand_idx in range(inst_iii.n_operand):
                        if inst_iii.operands[operand_idx] == var_stream_id:
                            return None
            return tmp_offset
        return None

    # Return the number of stream define insts
    def lower_graph(
        self,
        insts: list[BsInst] | None,
        var_name_map: VarNameMap,
        var_define_map: VarDefineMap,
        indent: str,
        file_handler: TextIOWrapper,
    ) -> None:
        if insts is None or len(insts) == 0:
            return

        # Lower stream define insts before sub-graph
        stream_define_insts: list[BsInst] = []
        tmp_stream_map: dict[int | tuple[int, ...], list[int | tuple[int, ...]]] = {}
        for _, inst in enumerate(insts):
            if inst.type == BsInstType.STREAMDEFINE:
                tmp_offset: int | None = None
                if tmp_offset is None:
                    tmp_offset = self.tmp_streams_num
                    self.tmp_streams_num += 1
                inst.stream_index = f"n_unit_basic * {tmp_offset}"
                if tmp_offset in tmp_stream_map:
                    tmp_stream_map[tmp_offset].append(inst.ret)
                else:
                    tmp_stream_map[tmp_offset] = [inst.ret]
                stream_define_insts.append(inst)
            elif isinstance(inst, BsWhile):
                for _, sub_inst in enumerate(inst.body.body):
                    if isinstance(sub_inst, BsStreamDefine):
                        sub_inst.stream_index = f"n_unit_basic * {self.tmp_streams_num}"
                        self.tmp_streams_num += 1
        self.low_insts(
            stream_define_insts, var_name_map, var_define_map, indent, file_handler
        )

        # Group insts by graph break
        insts = insts[len(stream_define_insts):]
        insts_break_group = break_insts(insts)
        if cfg.GLOBAL_CONFIG["pass_graph_break"] == -1:
            assert len(insts_break_group) == 1

        # Generate code for each group
        for insts_break in insts_break_group:
            output_var = None
            var_define_map_subgraph = var_define_map.copy()
            self.lower_subgraph(
                insts_break,
                var_name_map,
                var_define_map_subgraph,
                output_var,
                indent,
                file_handler,
            )

    def lower_regex_function(self) -> None:
        for insts_id in range(len(self.insts_list)):
            if self.parallel_compile:
                # print(f"Lower regex_{insts_id}")
                kernel_file_path = self.get_kernel_path(f"kernel_regex_{insts_id}.cu")
                kernel_regex_file_handler = open(
                    kernel_file_path, "w", encoding="utf-8"
                )
                block_size = cfg.GLOBAL_CONFIG["block_size"][0]
                kernel_regex_file_handler.write(f"#define BLOCK_SIZE {block_size}\n")
                template_path = os.path.join(
                    os.path.dirname(__file__),
                    "../backend/cuda/template/template.cu",
                )
                with open(template_path, "r", encoding="utf-8") as f:
                    template = f.read()
                    kernel_regex_file_handler.write(template + "\n\n")
            else:
                assert self.kernel_file_handler is not None
                kernel_regex_file_handler = self.kernel_file_handler

            insts = self.insts_list[insts_id]
            regex_entry = self.regex_list[insts_id] if self.regex_list is not None else []
            if isinstance(regex_entry, list):
                regex_str = "[" + ", ".join(f'"{regex}"' for regex in regex_entry) + "]"
            else:
                regex_str = f'["{regex_entry}"]'
            var_name_map = self.var_name_map_list[insts_id]
            var_define_map: dict[int | str | tuple[int, ...], int] = {}
            var_result_stream = self.get_var_by_name("bs_result_stream", var_name_map)
            # print("var_result_stream", var_result_stream)
            if var_result_stream is not None:
                var_define_map[var_result_stream] = 1

            use_chunking = int(cfg.GLOBAL_CONFIG["input_chunks"]) > 1
            chunk_sig = ", uint32_t _chunk_start, uint32_t _chunk_end, uint32_t _scan_start" if use_chunking else ""
            if  cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
                string_kernel_start = [
                    f"// Regex: {(regex_str)}",
                    f'extern "C" __noinline__ __device__ void regex_{insts_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry, uint32_t* dyn_stats{chunk_sig}) {{',
                ]
            else:
                string_kernel_start = [
                    f"// Regex: {(regex_str)}",
                    f'extern "C" __noinline__ __device__ void regex_{insts_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry{chunk_sig}) {{',
                ]

            self.add_lines(kernel_regex_file_handler, string_kernel_start)
            self._shfl_adv_parity = 0
            self.lower_graph(
                insts,
                var_name_map,
                var_define_map,
                indent="    ",
                file_handler=kernel_regex_file_handler,
            )
            string_kernel_end = [
                "}",
                "",
            ]
            self.add_lines(kernel_regex_file_handler, string_kernel_end)
            if self.parallel_compile and kernel_regex_file_handler:
                kernel_regex_file_handler.close()

    def lower_kernel(self) -> None:
        # Write pre-defined template.
        if not self.parallel_compile:
            block_size = cfg.GLOBAL_CONFIG["block_size"][0]
            if self.kernel_file_handler:
                self.kernel_file_handler.write(f"#define BLOCK_SIZE {block_size}\n")
            template_path = os.path.join(
                os.path.dirname(__file__),
                "../backend/cuda/template/template.cu",
            )
            with open(template_path, "r", encoding="utf-8") as f:
                template = f.read()
                if self.kernel_file_handler:
                    self.kernel_file_handler.write(template + "\n\n")
        # Generate regex as device function.
        self.uses_utf8_index: bool = any(
            "mIndexing_0" in vmap.values() for vmap in self.var_name_map_list
        )
        if self.uses_utf8_index and self.tmp_streams_num == 0:
            self.tmp_streams_num = 1
        self.lower_regex_function()

        # In cuda backend, one block process 1 regex and 1 input stream (or chunk along blockIdx.z)
        regex_num = len(self.insts_list)
        input_num = cfg.GLOBAL_CONFIG["multi_input"]
        input_chunks = max(1, int(cfg.GLOBAL_CONFIG["input_chunks"]))
        use_chunking = input_chunks > 1
        chunk_halo = max(1, int(cfg.GLOBAL_CONFIG["input_chunk_halo"])) if use_chunking else 0
        cfg.GLOBAL_CONFIG["grid_size"] = (regex_num, input_num, input_chunks)
        if cfg.GLOBAL_CONFIG["pass_inst_stats"]:
            global_timer.inst_result["regex_group_num"] = (
                global_timer.inst_result.get("regex_group_num", 0) + regex_num
            )

        max_advance_offset_all = cfg.GLOBAL_CONFIG["pass_cc_advanced_max"]
        if max_advance_offset_all < 1:
            raise NotImplementedError("max_advance_offset_all < 1")

        chunk_sig = ", uint32_t _chunk_start, uint32_t _chunk_end, uint32_t _scan_start" if use_chunking else ""
        if self.parallel_compile:
            kernel_link_code = [
                f"typedef unsigned int uint32_t;",
            ]
            for regex_id in range(regex_num):
                if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
                    kernel_link_code.append(
                        f'extern "C" __device__ void regex_{regex_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry, uint32_t* dyn_stats{chunk_sig});'
                    )
                else:
                    kernel_link_code.append(
                        f'extern "C" __device__ void regex_{regex_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry{chunk_sig});'
                    )

            assert self.kernel_file_handler != None
            self.add_lines(self.kernel_file_handler, kernel_link_code)

        block_size = cfg.GLOBAL_CONFIG["block_size"][0]

        max_num_ms = max(1, getattr(self, "max_num_ms", 0))
        extra_shfl_carry = (
            2 * ((block_size + 31) // 32)
            if cfg.GLOBAL_CONFIG["shfl_sync_advance"]
            else 0
        )
        adv_mem_words = block_size * (max_advance_offset_all + 1) + extra_shfl_carry

        group_costs: list[tuple[int, float, bool]] = []
        for regex_id, insts in enumerate(self.insts_list):
            uses_wh = bool(
                cfg.GLOBAL_CONFIG["warp_halo_advance"]
                and self._is_warp_halo_eligible(insts)
            )
            group_costs.append((regex_id, self.estimate_group_cost(insts, uses_wh), uses_wh))
        sort_by_cost = bool(cfg.GLOBAL_CONFIG["sort_groups_by_cost"])
        if sort_by_cost and regex_num > 1:
            dispatch_order = sorted(group_costs, key=lambda t: t[1], reverse=True)
            costs_only = sorted(t[1] for t in group_costs)
            avg_cost = sum(costs_only) / len(costs_only)
            n_wh = sum(1 for _, _, wh in group_costs if wh)
            top5 = ", ".join(
                f"g{rid}={c:.0f}({'wh' if wh else 'dyn'})" for rid, c, wh in dispatch_order[:5]
            )
            print(
                f"[group-cost] groups={regex_num} (warp_halo={n_wh}, dyn={regex_num - n_wh}) "
                f"min={costs_only[0]:.0f} med={costs_only[len(costs_only) // 2]:.0f} "
                f"max={costs_only[-1]:.0f} max/avg={costs_only[-1] / max(avg_cost, 1e-6):.2f} top5=[{top5}]"
            )
        else:
            dispatch_order = group_costs

        result_block_off = "" if sort_by_cost else " + blockIdx.x * (n_unit_basic + 1)"
        dyn_block_off = "" if sort_by_cost else " + blockIdx.x * n_unit_basic"
        string_kernel_start = [
            """extern "C" __global__ void KernelGenerated(uint32_t* input_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* tmp_streams, uint32_t* dyn_stats) {""" if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"] else """extern "C" __global__ void KernelGenerated(uint32_t* input_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* tmp_streams) {""",
            f"    __shared__ uint32_t advance_memory[{adv_mem_words}];", # 0 preserve for sync advance.
            f"    __shared__ uint32_t ms_carry[{max_num_ms}];",
            f"    input_stream = input_stream + 8 * n_unit_basic * blockIdx.y;",
            f"    tmp_streams = tmp_streams + blockIdx.y * {self.tmp_streams_num} * n_unit_basic;",
            f"    bs_result_stream = bs_result_stream + blockIdx.y * {regex_num} * (n_unit_basic + 1){result_block_off};",
            "",
        ]
        if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
            string_kernel_start.append(
                f"    dyn_stats = dyn_stats + blockIdx.y * {regex_num} * n_unit_basic{dyn_block_off};"
            )
        if use_chunking:
            # Enforce at least 1 word of lookback for chunk_start > 0 so warp_halo lane 0 never drops chunk_start.
            string_kernel_start.extend([
                "    uint32_t _chunk_words = (n_unit_basic + gridDim.z - 1U) / gridDim.z;",
                "    uint32_t _chunk_start = blockIdx.z * _chunk_words;",
                "    uint32_t _chunk_end = (_chunk_start + _chunk_words < n_unit_basic) ? (_chunk_start + _chunk_words) : n_unit_basic;",
                f"    uint32_t _scan_start = (_chunk_start > {chunk_halo}U) ? (_chunk_start - {chunk_halo}U) : 0U;",
                "    if (_chunk_start >= n_unit_basic) return;",
            ])
        
        assert self.kernel_file_handler != None
        self.add_lines(self.kernel_file_handler, string_kernel_start)

        chunk_args = ", _chunk_start, _chunk_end, _scan_start" if use_chunking else ""
        for dispatch_slot, (regex_id, est_cost, _) in enumerate(dispatch_order):
            string_if = "if" if dispatch_slot == 0 else "else if"
            if sort_by_cost:
                res_arg = f"bs_result_stream + {regex_id} * (n_unit_basic + 1)"
                dyn_arg = f"dyn_stats + {regex_id} * n_unit_basic"
            else:
                res_arg = "bs_result_stream"
                dyn_arg = "dyn_stats"
            call_line = (
                f"    regex_{regex_id}(input_stream, n_unit_basic, n_char, {res_arg}, advance_memory, tmp_streams, ms_carry, {dyn_arg}{chunk_args});"
                if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]
                else f"    regex_{regex_id}(input_stream, n_unit_basic, n_char, {res_arg}, advance_memory, tmp_streams, ms_carry{chunk_args});"
            )
            string_invoke_function = [
                f"{string_if} (blockIdx.x == {dispatch_slot}) {{    // regex_{regex_id} (est_cost={est_cost:.0f})",
                call_line,
                f"    return;",
                "}",
            ]
            self.add_lines(
                self.kernel_file_handler,
                string_invoke_function,
                indent="    ",
            )

        string_kernel_end = "}\n"
        self.add_lines(self.kernel_file_handler, string_kernel_end)

        if self.uses_utf8_index:
            utf8_kernel_lines = [
                'extern "C" __global__ void ComputeUTF8Index(uint32_t* input_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* tmp_streams) {',
                "    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;",
                "    if (idx >= n_unit_basic) return;",
                "    input_stream = input_stream + 8 * n_unit_basic * blockIdx.y;",
                f"    tmp_streams = tmp_streams + blockIdx.y * {self.tmp_streams_num} * n_unit_basic;",
                "    uint32_t s[8], sp[8];",
                "    for (int i = 0; i < 8; ++i) {",
                "        uint32_t plane = 7 - i;",
                "        s[i] = input_stream[idx + plane * n_unit_basic];",
                "        sp[i] = (idx > 0) ? input_stream[(idx - 1) + plane * n_unit_basic] : 0U;",
                "    }",
                "    auto adv1 = [](uint32_t c, uint32_t p) -> uint32_t { return (c >> 1) | (p << 31); };",
                "    auto adv2 = [](uint32_t c, uint32_t p) -> uint32_t { return (c >> 2) | (p << 30); };",
                "    auto adv3 = [](uint32_t c, uint32_t p) -> uint32_t { return (c >> 3) | (p << 29); };",
                "    uint32_t mBarrier = (~(s[7] | s[6] | s[5] | s[4] | s[2] | s[0])) & (s[3] & s[1]);",
                "    uint32_t byte_c0_ff = s[6] & s[7];",
                "    uint32_t byte_c0_ff_p = sp[6] & sp[7];",
                "    uint32_t or_01 = s[0] | s[1];",
                "    uint32_t or_23 = s[2] | s[3];",
                "    uint32_t not_5 = ~s[5], not_4 = ~s[4], not_6 = ~s[6];",
                "    uint32_t byte_c2_df = (byte_c0_ff & not_5) & (s[4] | s[1] | or_23);",
                "    uint32_t byte_c2_df_p = (byte_c0_ff_p & ~sp[5]) & (sp[4] | sp[1] | (sp[2] | sp[3]));",
                "    uint32_t anyscope_1 = adv1(byte_c2_df, byte_c2_df_p);",
                "    uint32_t byte_e0_ef = byte_c0_ff & (s[5] & not_4);",
                "    uint32_t byte_e0_ef_p = byte_c0_ff_p & (sp[5] & ~sp[4]);",
                "    uint32_t adv_e_1 = adv1(byte_e0_ef, byte_e0_ef_p);",
                "    uint32_t adv_e_2 = adv2(byte_e0_ef, byte_e0_ef_p);",
                "    uint32_t non_final_1 = byte_c0_ff | adv_e_1;",
                "    uint32_t anyscope_2 = anyscope_1 | adv_e_1 | adv_e_2;",
                "    uint32_t byte_e0 = byte_e0_ef & ~(or_01 | or_23);",
                "    uint32_t byte_e0_p = byte_e0_ef_p & ~((sp[0] | sp[1]) | (sp[2] | sp[3]));",
                "    uint32_t e0_invalid = adv1(byte_e0, byte_e0_p) & (not_5 & (s[7] & not_6));",
                "    uint32_t byte_ed = byte_e0_ef & ((s[0] & ~s[1]) & (s[2] & s[3]));",
                "    uint32_t byte_ed_p = byte_e0_ef_p & ((sp[0] & ~sp[1]) & (sp[2] & sp[3]));",
                "    uint32_t ed_invalid = adv1(byte_ed, byte_ed_p) & (s[5] & (s[7] & not_6));",
                "    uint32_t ef_invalid_1 = e0_invalid | ed_invalid;",
                "    uint32_t and_14 = byte_c0_ff & (s[4] & s[5]);",
                "    uint32_t and_14_p = byte_c0_ff_p & (sp[4] & sp[5]);",
                "    uint32_t byte_f0_f4 = (~s[3] & and_14) & ~(s[2] & or_01);",
                "    uint32_t byte_f0_f4_p = (~sp[3] & and_14_p) & ~(sp[2] & (sp[0] | sp[1]));",
                "    uint32_t u8scope42 = adv1(byte_f0_f4, byte_f0_f4_p);",
                "    uint32_t u8scope43 = adv2(byte_f0_f4, byte_f0_f4_p);",
                "    uint32_t u8scope44 = adv3(byte_f0_f4, byte_f0_f4_p);",
                "    uint32_t or_9 = u8scope42 | u8scope43;",
                "    uint32_t non_final_2 = non_final_1 | or_9;",
                "    uint32_t anyscope_3 = anyscope_2 | u8scope44 | or_9;",
                "    uint32_t or_13 = s[4] | s[5];",
                "    uint32_t byte_80_8f = (~or_13) & (s[7] & not_6);",
                "    uint32_t byte_f0 = and_14 & ~(or_01 | or_23);",
                "    uint32_t byte_f0_p = and_14_p & ~((sp[0] | sp[1]) | (sp[2] | sp[3]));",
                "    uint32_t byte_90_bf = or_13 & (s[7] & not_6);",
                "    uint32_t byte_f4 = and_14 & ((s[2] & ~s[3]) & ~or_01);",
                "    uint32_t byte_f4_p = and_14_p & ((sp[2] & ~sp[3]) & ~(sp[0] | sp[1]));",
                "    uint32_t ef_invalid = ef_invalid_1 | (byte_80_8f & adv1(byte_f0, byte_f0_p)) | (byte_90_bf & adv1(byte_f4, byte_f4_p));",
                "    uint32_t or_18 = byte_f0_f4 | byte_c2_df | byte_e0_ef;",
                "    uint32_t u8suffix = s[7] & not_6;",
                "    uint32_t u8valid = ~((byte_c0_ff ^ or_18) | ef_invalid | (anyscope_3 ^ u8suffix));",
                "    uint32_t non_final = non_final_2 & u8valid;",
                "    tmp_streams[idx] = (~non_final) | mBarrier;",
                "}\n",
            ]
            self.add_lines(self.kernel_file_handler, utf8_kernel_lines)

    def lower(self, input_path: str | None = None) -> str:
        # Initialize kernel file
        kerne_wrapper_file_name = "kernel_0.py"
        kerne_wrapper_file_path = self.get_kernel_path(kerne_wrapper_file_name)
        kernel_file_name = "kernel_0.cu"
        kernel_file_path = self.get_kernel_path(kernel_file_name)
        if cfg.GLOBAL_CONFIG["use_cached_code"]:
            print(f"Use cached code: {kerne_wrapper_file_path}")
            print(f"Use cached code: {kernel_file_path}")
            return kerne_wrapper_file_path
        else:
            self.kernel_wrapper_file_handler = open(
                kerne_wrapper_file_path, "w", encoding="utf-8"
            )
            self.kernel_file_handler = open(kernel_file_path, "w", encoding="utf-8")
            print(f"Generate code: {kerne_wrapper_file_path}")
            print(f"Generate code: {kernel_file_path}")

        self.lower_kernel()
        # Must be called after lower_kernel because of tmp_streams_num
        self.lower_kernel_wrapper()
        self.gen_kernel_module_file([kerne_wrapper_file_name])
        return kerne_wrapper_file_path
