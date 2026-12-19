from io import TextIOWrapper
import os
import math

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

    def _is_warp_halo_eligible(self, insts: list[BsInst]) -> bool:
        """Return True if a fused-loop kernel can use barrier-free overlapping warps.

        Requires no match_star, while, scan_thru, left-advance, or cc_advance
        shared-memory accesses, and total static right-advance depth < 32 bits so
        that only lane 0 of each warp is invalidated as a halo word.
        """
        if cfg.GLOBAL_CONFIG["pass_graph_break"] != -1:
            return False
        if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
            return False
        total_adv = 0
        depth: dict[int, int] = {}
        max_depth = 0
        for idx, inst in enumerate(insts):
            if inst.type in (BsInstType.WHILE, BsInstType.MATCHSTAR, BsInstType.SCANTHRU, BsInstType.SCANTHRUSTREAM):
                return False
            if isinstance(inst, BsIf):
                # Only allow the trailing store guard wrapping BsStreamStore.
                if idx != len(insts) - 1:
                    return False
                for sub in inst.body_1.body:
                    if sub.type != BsInstType.STREAMSTORE:
                        return False
                    if getattr(sub, "use_or", False) or getattr(sub, "use_atomic_or", False):
                        return False
                    if getattr(sub, "stream_index", "") != "idx":
                        return False
                if inst.body_2 is not None and len(inst.body_2.body) > 0:
                    return False
                continue
            if inst.type == BsInstType.STR:
                s = getattr(inst, "str", "")
                if "advance_memory[" in s or "goto " in s:
                    return False
                continue
            if isinstance(inst, BsAdvance):
                if not inst.operation.startswith("BSAdvanceRightFunctionSync"):
                    return False
                if inst.operand2 != 1 or inst.dymatic_offset is not None:
                    return False
                if inst.shared_adv_mem_offset != "0":
                    return False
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
        return total_adv > 0 and max_depth < 32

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
                carry_idx = getattr(self, "_wh_carry_idx", 0)
                self._wh_carry_idx = carry_idx + 1
                inst.use_warp_halo = True
                inst.warp_halo_carry_var = f"_wh_carry_{carry_idx}"
                try:
                    inst_string = inst.lower_to_cuda(var_name_map, indent, var_define_map)
                finally:
                    inst.use_warp_halo = False
                    inst.warp_halo_carry_var = None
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
                    f"{indent}_pf_{ret_name} = (_pf_idx < _warp_end) ? {op1_name}[{pf_expr}] : 0U;"
                )
            else:
                inst_string = inst.lower_to_cuda(var_name_map, indent, var_define_map)
            if inst.ret is not None and var_name_map.get(inst.ret) == "SOT":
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
            (op1_stream_id, op2_stream_id), ret_stream_id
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

        warp_halo_eligible = bool(
            cfg.GLOBAL_CONFIG["warp_halo_advance"]
            and self._is_warp_halo_eligible(insts)
        )
        self._active_warp_halo = warp_halo_eligible

        if graph_break_type == -1 and warp_halo_eligible:
            if insts and isinstance(insts[-1], BsIf):
                for sub in insts[-1].body_1.body:
                    if sub.type == BsInstType.STREAMSTORE:
                        sub.warp_halo = True  # type: ignore[attr-defined]
            num_wh_carries = sum(
                1
                for inst in insts
                if isinstance(inst, BsAdvance)
                and inst.operation.startswith("BSAdvanceRightFunctionSync")
                and inst.operand2 == 1
                and inst.dymatic_offset is None
                and inst.shared_adv_mem_offset == "0"
            )
            use_prefetch = bool(cfg.GLOBAL_CONFIG["prefetch_basis"])
            self._active_prefetch_basis = use_prefetch
            self._wh_carry_idx = 0
            carry_decls = [
                f"{indent2}uint32_t _wh_carry_{k} = 0U;"
                for k in range(num_wh_carries)
            ]
            indent3 = indent2 + "    "
            pf_decls: list[str] = []
            pf_step_line: list[str] = []
            if use_prefetch:
                pf_step_line = [f"{indent3}uint32_t _pf_idx = _base + 32U + _lane_id;"]
                for inst in insts:
                    if isinstance(inst, BsStreamLoad) and (
                        inst.stream_index == "idx"
                        or inst.stream_index.startswith("idx ")
                    ):
                        ret_name = inst.get_var_name_cuda(var_name_map, inst.ret)
                        op1_name = inst.get_var_name_cuda(var_name_map, inst.operand1)
                        init_expr = inst.stream_index.replace("idx", "_init_idx", 1)
                        pf_decls.append(
                            f"{indent2}uint32_t _pf_{ret_name} = (_init_idx < _warp_end) ? {op1_name}[{init_expr}] : 0U;"
                        )
            # Keep every warp load/store 32-word (128B) aligned; warps > 0 run one
            # aligned prologue block at _warp_start - 32U to seed carry registers.
            input_loop_start = [
                f"{indent}__shared__ uint32_t zero_flag;",
                f"{indent}uint32_t _num_warps = blockDim.x >> 5;",
                f"{indent}uint32_t _warp_id = threadIdx.x >> 5;",
                f"{indent}uint32_t _lane_id = threadIdx.x & 31U;",
                f"{indent}uint32_t _chunk = ((n_unit_basic + _num_warps - 1U) / _num_warps + 31U) & ~31U;",
                f"{indent}uint32_t _warp_start = _warp_id * _chunk;",
                f"{indent}uint32_t _warp_end = (_warp_start + _chunk < n_unit_basic) ? (_warp_start + _chunk) : n_unit_basic;",
                f"{indent}if (_warp_start < n_unit_basic) {{",
                f"{indent2}uint32_t _loop_start = (_warp_start > 0U) ? (_warp_start - 32U) : 0U;",
                *([f"{indent2}uint32_t _init_idx = _loop_start + _lane_id;"] if use_prefetch else []),
                *carry_decls,
                *pf_decls,
                f"{indent2}for (uint32_t _base = _loop_start; _base < _warp_end; _base += 32U) {{",
                f"{indent3}uint32_t idx = _base + _lane_id;",
                f"{indent3}bool _do_store = (_base >= _warp_start);",
                *pf_step_line,
            ]
            input_loop_end = [
                f"{indent2}}}",
                f"{indent}}}",
            ]
        elif graph_break_type == -1:
            # Fuse all.
            if max_advance_num == 0 and insts and isinstance(insts[-1], BsIf):
                for sub in insts[-1].body_1.body:
                    if sub.type == BsInstType.STREAMSTORE:
                        sub.use_or = True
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
            step_setup = [
                f"{indent}uint32_t _ms_step = (blockDim.x > max(2u, ({max_advance_num} + 32) / 32 + 1) ? blockDim.x - max(2u, ({max_advance_num} + 32) / 32 + 1) : 1);",
                *ms_carry_decl,
            ]
            if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
                input_loop_start = [
                    *step_setup,
                    f"{indent}__shared__ uint32_t dynamic_adv_offset;",
                    f"{indent}__shared__ uint32_t zero_flag;",
                    f"{indent}uint32_t iter_number = 0;",
                    f"{indent}uint32_t loop_counter = 0;",
                    f"{indent}for (uint32_t idx = threadIdx.x, _store_offset = 0U; idx < n_unit_basic + threadIdx.x; _store_offset = (blockDim.x > ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) ? ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) : (blockDim.x > 8u ? blockDim.x - 8u : 1u)), idx = idx + (blockDim.x - _store_offset)) {{",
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
                    f"{indent}for (uint32_t idx = threadIdx.x, _store_offset = 0U; idx < n_unit_basic + threadIdx.x; _store_offset = (blockDim.x > ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) ? ((max(2u, (dynamic_adv_offset + {max_advance_num} + 32) / 32 + 1) + 7u) & ~7u) : (blockDim.x > 8u ? blockDim.x - 8u : 1u)), idx = idx + (blockDim.x - _store_offset)) {{",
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
            body_indent = indent2 + "    " if (graph_break_type == -1 and warp_halo_eligible) else indent2
            self.low_insts(insts, var_name_map, var_define_map, body_indent, file_handler)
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

            if  cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
                string_kernel_start = [
                    f"// Regex: {(regex_str)}",
                    f'extern "C" __noinline__ __device__ void regex_{insts_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry, uint32_t* dyn_stats) {{',
                ]
            else:
                string_kernel_start = [
                    f"// Regex: {(regex_str)}",
                    f'extern "C" __noinline__ __device__ void regex_{insts_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry) {{',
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

        # In cuda backend, one block process 1 regex and 1 input stream
        regex_num = len(self.insts_list)
        input_num = cfg.GLOBAL_CONFIG["multi_input"]
        cfg.GLOBAL_CONFIG["grid_size"] = (regex_num, input_num, 1)
        if cfg.GLOBAL_CONFIG["pass_inst_stats"]:
            global_timer.inst_result["regex_group_num"] = (
                global_timer.inst_result.get("regex_group_num", 0) + regex_num
            )

        max_advance_offset_all = cfg.GLOBAL_CONFIG["pass_cc_advanced_max"]
        if max_advance_offset_all < 1:
            raise NotImplementedError("max_advance_offset_all < 1")

        if self.parallel_compile:
            kernel_link_code = [
                f"typedef unsigned int uint32_t;",
            ]
            for regex_id in range(regex_num):
                if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
                    kernel_link_code.append(
                        f'extern "C" __device__ void regex_{regex_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry, uint32_t* dyn_stats);'
                    )
                else:
                    kernel_link_code.append(
                        f'extern "C" __device__ void regex_{regex_id}(uint32_t* basic_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* advance_memory, uint32_t* tmp_streams, uint32_t* ms_carry);'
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
        string_kernel_start = [
            """extern "C" __global__ void KernelGenerated(uint32_t* input_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* tmp_streams, uint32_t* dyn_stats) {""" if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"] else """extern "C" __global__ void KernelGenerated(uint32_t* input_stream, uint32_t n_unit_basic, uint32_t n_char, uint32_t* bs_result_stream, uint32_t* tmp_streams) {""",
            f"    __shared__ uint32_t advance_memory[{adv_mem_words}];", # 0 preserve for sync advance.
            f"    __shared__ uint32_t ms_carry[{max_num_ms}];",
            # f"    uint32_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;",
            # f"    uint32_t thread_id_in_block = threadIdx.x;",
            f"    input_stream = input_stream + 8 * n_unit_basic * blockIdx.y;",
            f"    tmp_streams = tmp_streams + blockIdx.y * {self.tmp_streams_num} * n_unit_basic;",
            f"    bs_result_stream = bs_result_stream + blockIdx.y * {regex_num} * (n_unit_basic + 1) + blockIdx.x * (n_unit_basic + 1);",
            "",
        ]
        if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"]:
            string_kernel_start.append(
                f"    dyn_stats = dyn_stats + blockIdx.y * {regex_num} * n_unit_basic + blockIdx.x * n_unit_basic;"
            )
        
        assert self.kernel_file_handler != None
        self.add_lines(self.kernel_file_handler, string_kernel_start)

        for regex_id in range(regex_num):
            string_if = "if" if regex_id == 0 else "else if"
            string_invoke_function = [
                f"{string_if} (blockIdx.x == {regex_id}) {{    // regex_{regex_id}",
                f"    regex_{regex_id}(input_stream, n_unit_basic, n_char, bs_result_stream, advance_memory, tmp_streams, ms_carry, dyn_stats);" if cfg.GLOBAL_CONFIG["pass_inst_stats_dyn"] else f"    regex_{regex_id}(input_stream, n_unit_basic, n_char, bs_result_stream, advance_memory, tmp_streams, ms_carry);",
                # "if(threadIdx.x == 0) { printf(\"regex_id: %d end\\n\", blockIdx.x); }",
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
