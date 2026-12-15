# Parse bitstream code generated from icgrep

from ..inst import (
    BsAdvance,
    BsAnd,
    BsAssign,
    BsBlock,
    BsIf,
    BsInst,
    BsInstType,
    BsMatchStar,
    BsNot,
    BsOr,
    BsScanThru,
    BsSel,
    BsStreamLoad,
    BsStreamStore,
    BsWhile,
    BsXor,
    VarNameMap,
)
from .. import config as cfg

import re
from enum import Enum
import lark

operation_name_map: dict[str, BsInstType] = {
    "~": BsInstType.NOT,
    "&": BsInstType.AND,
    "|": BsInstType.OR,
    "^": BsInstType.XOR,
    "pablo.Advance": BsInstType.ADVANCE,
    "pablo.MatchStar": BsInstType.MATCHSTAR,
    "pablo.ScanThru": BsInstType.SCANTHRU,
}


class expr_type(Enum):
    VARIABLE = 0
    UNARY = 1
    BINARY = 2
    FUNCTION = 3
    SELECT = 5


class BitstreamParser:

    def __init__(self) -> None:
        self.var_name_map: VarNameMap = {}
        self.name_var_map: dict[str, int] = {}

    def add_var(self, var_name: str) -> int:
        if var_name not in self.name_var_map:
            var_id = len(self.name_var_map)
            self.name_var_map[var_name] = var_id
            self.var_name_map[var_id] = var_name
        return self.name_var_map[var_name]

    def get_var(self, var_name: str) -> int:
        if var_name in self.name_var_map:
            return self.name_var_map[var_name]
        else:
            raise ValueError("Invalid variable name: " + var_name)

    def parse_expr(
        self, expr: str
    ) -> tuple[expr_type, list[str | BsInstType]]:
        # Remove parenthesis
        expr = expr.strip()
        if expr[0] == "(" and expr[-1] == ")":
            expr = expr[1:-1]
            expr = expr.strip()

        # Parse fucntion call
        pattern = r"^\s*([\w\.]+)\s*\(\s*(.*?)\s*\)\s*$"
        match = re.match(pattern, expr)
        if match:
            function_name = match.group(1)
            arguments: list[str | BsInstType] = [
                arg.strip() for arg in match.group(2).split(",")
            ]

            if function_name in operation_name_map:
                return expr_type.FUNCTION, [
                    operation_name_map[function_name],
                    *arguments,
                ]
            elif function_name == "Next":
                return expr_type.VARIABLE, arguments
            else:
                raise ValueError("Invalid function call:" + function_name)

        tokens = expr.split()
        if len(tokens) == 5:
            if tokens[1] == "?":
                return expr_type.SELECT, [BsInstType.SEL, tokens[0], tokens[2], tokens[4]]
            else:
                raise ValueError("Invalid expression")
        elif len(tokens) == 3:
            # binary operation
            if tokens[1] in operation_name_map:
                return expr_type.BINARY, [
                    operation_name_map[tokens[1]],
                    tokens[0],
                    tokens[2],
                ]
            else:
                raise ValueError("Invalid binary operation")
        elif len(tokens) == 2:
            # unary operation
            if tokens[0] in operation_name_map:
                return expr_type.UNARY, [operation_name_map[tokens[0]], tokens[1]]
            else:
                raise ValueError("Invalid unary operation")
        elif len(tokens) == 1:
            if tokens[0][0] == '~':
                return expr_type.UNARY, [BsInstType.NOT, tokens[0][1:]]
            return expr_type.VARIABLE, [tokens[0]]
        else:
            raise ValueError("Invalid expression: " + str(tokens))

    def get_indent(self, line: str) -> int:
        indent = len(line) - len(line.lstrip(" "))
        return indent

    def get_block_end(self, codes: list[str], block_start: int, indent_out: int) -> int:
        for i in range(block_start, len(codes)):
            line_next = codes[i]
            indent_next = self.get_indent(line_next)
            if indent_next == indent_out:
                return i
        return -1

    def parse_branch_while(self, codes: list[str], line_id: int) -> tuple[int, BsWhile]:
        line = codes[line_id].strip()
        assert line.startswith("while")
        condition = line.split("while")[1].strip().split(":")[0].strip()
        condition_id = self.add_var(condition)
        indent_out = self.get_indent(codes[line_id])
        body_1_start = line_id + 1
        body_1_end = self.get_block_end(codes, body_1_start, indent_out)
        body_1_insts = self.parse_lines(codes[body_1_start:body_1_end])
        body_1_inst = BsBlock((body_1_insts,), body_1_insts[-1].ret)
        inst = BsWhile((body_1_inst,), condition_id)
        return body_1_end, inst

    def parse_branch_if(self, codes: list[str], line_id: int) -> tuple[int, BsIf]:
        line = codes[line_id].strip()
        assert line.startswith("if")
        condition = line.split("if")[1].strip().split(":")[0].strip()
        condition_id = self.add_var(condition)
        indent_out = self.get_indent(codes[line_id])
        body_1_start = line_id + 1
        body_1_end = self.get_block_end(codes, body_1_start, indent_out)
        body_1_insts = self.parse_lines(codes[body_1_start:body_1_end])
        body_1_inst = BsBlock((body_1_insts,), body_1_insts[-1].ret)
        body_2_inst: BsBlock | None = None
        body_2_end = body_1_end
        if codes[body_1_end].strip().startswith("else"):
            # Parse else block
            body_2_start = body_1_end + 1
            body_2_end = self.get_block_end(codes, body_2_start, indent_out)
            body_2_insts = self.parse_lines(codes[body_2_start:body_2_end])
            body_2_inst = BsBlock((body_2_insts,), body_1_insts[-1].ret)
        if_rets: int | tuple[int, ...]
        if body_2_inst:
            if isinstance(body_1_inst.ret, int) and isinstance(body_2_inst.ret, int):
                if_rets = (body_1_inst.ret, body_2_inst.ret)
            else:
                r1 = (body_1_inst.ret,) if isinstance(body_1_inst.ret, int) else body_1_inst.ret
                r2 = (body_2_inst.ret,) if isinstance(body_2_inst.ret, int) else body_2_inst.ret
                if_rets = (*r1, *r2)
        else:
            if_rets = body_1_inst.ret  # unique ret list
        inst = BsIf((body_1_inst, body_2_inst), condition_id, if_rets)
        return body_2_end, inst

    def parse_line(self, codes: list[str], line_id: int) -> tuple[int, list[BsInst] | BsInst | None]:
        # print(f"Parse line {line_id}:", codes[line_id])

        line = codes[line_id].strip()
        index = line.find("#")
        if index != -1:
            line = line[:index].strip()
        if line == "":
            return line_id + 1, None

        # Parse branch
        if line.startswith("while"):
            next_line_id, while_inst = self.parse_branch_while(codes, line_id)
            return next_line_id, while_inst
        if line.startswith("if"):
            next_line_id, if_inst = self.parse_branch_if(codes, line_id)
            return next_line_id, if_inst

        # Parse statement
        expr_left, expr_right = line.split("=")
        type_left, arguments_left = self.parse_expr(expr_left)
        type_right, arguments_right = self.parse_expr(expr_right)
        assert type_left == expr_type.VARIABLE
        # print("arguments_left:", arguments_left)
        assert isinstance(arguments_left[0], str)

        var_left = self.add_var(arguments_left[0])
        inst: BsInst

        if type_right == expr_type.VARIABLE:
            assert isinstance(arguments_right[0], str)
            var_right = self.get_var(arguments_right[0])
            inst = BsAssign((var_right,), var_left)
        elif type_right == expr_type.UNARY:
            if arguments_right[0] == BsInstType.NOT:
                assert isinstance(arguments_right[1], str)
                var_right = self.get_var(arguments_right[1])
                inst = BsNot((var_right,), var_left)
            else:
                raise ValueError("Invalid unary operation")
        elif type_right == expr_type.BINARY:
            assert isinstance(arguments_right[1], str)
            assert isinstance(arguments_right[2], str)

            var_right_1 = self.get_var(arguments_right[1])
            var_right_2 = self.get_var(arguments_right[2])
            if arguments_right[0] == BsInstType.AND:
                inst = BsAnd((var_right_1, var_right_2), var_left)
            elif arguments_right[0] == BsInstType.OR:
                inst = BsOr((var_right_1, var_right_2), var_left)
            elif arguments_right[0] == BsInstType.XOR:
                inst = BsXor((var_right_1, var_right_2), var_left)
            else:
                raise ValueError("Invalid binary operation")
        elif type_right == expr_type.FUNCTION:
            assert isinstance(arguments_right[1], str)
            if arguments_right[0] == BsInstType.ADVANCE:
                var_right_1 = self.get_var(arguments_right[1])
                var_right_2_str = arguments_right[2]
                assert isinstance(var_right_2_str, str)
                inst = BsAdvance((var_right_1, int(var_right_2_str)), var_left)
            elif arguments_right[0] == BsInstType.MATCHSTAR:
                assert isinstance(arguments_right[2], str)
                var_right_1 = self.get_var(arguments_right[1])
                var_right_2 = self.get_var(arguments_right[2])
                inst = BsMatchStar((var_right_1, var_right_2), var_left)
                # raise NotImplementedError("MatchStar is not implemented")
            elif arguments_right[0] == BsInstType.SCANTHRU:
                assert isinstance(arguments_right[2], str)
                var_right_1 = self.get_var(arguments_right[1])
                var_right_2 = self.get_var(arguments_right[2])
                inst = BsScanThru((var_right_1, var_right_2), var_left)
                raise NotImplementedError("ScanThru is not implemented")
            else:
                raise ValueError("Invalid function call")
        elif type_right == expr_type.SELECT:
            assert isinstance(arguments_right[1], str)
            assert isinstance(arguments_right[2], str)
            assert isinstance(arguments_right[3], str)

            condition = self.get_var(arguments_right[1])
            var_right_2 = self.get_var(arguments_right[2])
            var_right_3 = self.get_var(arguments_right[3])
            if cfg.GLOBAL_CONFIG["backend"] == "cuda":
                # Separate it into three operations
                not_condition = self.add_var("sel_not_" + arguments_right[1])
                mask_var_right_2 = self.add_var("sel_mask_" + arguments_right[2])
                mask_var_right_3 = self.add_var("sel_mask_" + arguments_right[3])
                inst_not = BsNot((condition,), not_condition)
                inst_mask_2 = BsAnd((condition, var_right_2), mask_var_right_2)
                inst_mask_3 = BsAnd((not_condition, var_right_3), mask_var_right_3)
                inst_mask_other = BsOr((mask_var_right_2, mask_var_right_3), var_left)
                return line_id + 1, [inst_not, inst_mask_2, inst_mask_3, inst_mask_other]
            else:
                inst = BsSel((var_right_2, var_right_3), condition, var_left)
        else:
            raise ValueError("Invalid expression")
        return line_id + 1, inst

    def parse_lines(self, codes: list[str]) -> list[BsInst]:
        insts: list[BsInst] = []
        line_id = 0
        while line_id < len(codes):
            next_line_id, inst = self.parse_line(codes, line_id)
            line_id = next_line_id
            if inst is not None:
                if isinstance(inst, list):
                    insts.extend(inst)
                else:
                    insts.append(inst)
        return insts

    def parse_file(self, file_path: str) -> list[BsInst]:
        insts: list[BsInst] = []
        if cfg.GLOBAL_CONFIG["backend"] == "cuda":
            basis_stream_var = self.add_var("basic_stream")
            for i in range(8):
                basis_var = self.add_var(f"basis{i}")
                load_inst = BsStreamLoad((basis_stream_var,), basis_var)
                load_inst.stream_index = f"idx + {i} * n_unit_basic"
                insts.append(load_inst)
        elif cfg.GLOBAL_CONFIG["backend"] == "torch":
            for i in range(8):
                basis_var = self.add_var(f"basis{i}")
                assign_inst = BsAssign((f"basic_stream[{i}]",), basis_var)
                insts.append(assign_inst)

        self.add_var("0")
        self.add_var("1")
        with open(file_path, "r") as f:
            codes = f.read().split("\n")
            insts.extend(self.parse_lines(codes))

        parser: lark.Lark = lark.Lark.open("icgrep2.lark") # pyright: ignore[reportUnknownMemberType]
        tree: lark.ParseTree = parser.parse(open(file_path, "r").read()) # pyright: ignore[reportUnknownMemberType]
        insts.extend(TreeToBitstream().transform(tree))

        if cfg.GLOBAL_CONFIG["backend"] == "cuda":
            var_result_stream = self.add_var("bs_result_stream")
            assert isinstance(insts[-1].ret, int)
            inst_stream_store = BsStreamStore((insts[-1].ret,), var_result_stream)
            inst_stream_store.use_or = True
            # inst_stream_store.use_atomic_or = True
            inst_stream_store.stream_index = "idx"
            insts.append(inst_stream_store)

        # print("insts:", insts)
        return insts

@lark.v_args(inline=True) # pyright: ignore[reportUnknownMemberType]
class TreeToBitstream(lark.Transformer[lark.Token, list[tuple[str, list[BsInst]]]]):
    INT = int
    int_literal = int
    IDENT = str
    KERNEL_NAME = str
    BINDING_NAME = str
    TYPE_NAME = str

    def __init__(self) -> None:
        self.var_name_map: VarNameMap = {}
        self.name_var_map: dict[str, int] = {}

    def add_var(self, var_name: str) -> int:
        if var_name not in self.name_var_map:
            var_id = len(self.name_var_map)
            self.name_var_map[var_name] = var_id
            self.var_name_map[var_id] = var_name
        return self.name_var_map[var_name]

    def get_var(self, var_name: str) -> int:
        if var_name in self.name_var_map:
            return self.name_var_map[var_name]
        else:
            raise ValueError("Invalid variable name: " + var_name)

    def var(self, name: str) -> int:
        return self.add_var(name)

    def bit_not(self, op1: int) -> tuple[BsInstType, int]:
        return (BsInstType.NOT, op1)

    def bit_or(self, op1: int, op2: int) -> tuple[BsInstType, int, int]:
        return (BsInstType.OR, op1, op2)

    def bit_and(self, op1: int, op2: int) -> tuple[BsInstType, int, int]:
        return (BsInstType.AND, op1, op2)

    def bit_xor(self, op1: int, op2: int) -> tuple[BsInstType, int, int]:
        return (BsInstType.XOR, op1, op2)

    def Advance(self, op1: int, op2: int) -> tuple[BsInstType, int, int]:
        return (BsInstType.ADVANCE, op1, op2)

    def MatchStar(self, op1: int, op2: int) -> tuple[BsInstType, int, int]:
        return (BsInstType.MATCHSTAR, op1, op2)

    def ScanThru(self, op1: int, op2: int) -> tuple[BsInstType, int, int]:
        return (BsInstType.SCANTHRU, op1, op2)

    def extract(self, var: str, i: int) -> int:
        return self.add_var(f"{var}[{str(i)}]")

    def ones(self, *args) -> int:
        return self.add_var("1")

    def zeroes(self, *args) -> int:
        return self.add_var("0")

    def empty_arg(self) -> int:
        return -1

    def call_args(self, *args) -> tuple[int, ...]:
        for arg in args:
            assert isinstance(arg, int), f"{args}"
        return tuple(args)

    def call(self, operation: str, args: tuple[int, ...]) -> int | tuple[str, tuple[int, ...]]:
        if operation == "Int8" or operation == "Int16":
            return args[0]
        
        for arg in args:
            assert isinstance(arg, int), f"{args}"
        return (operation, args)

    def assign_stmt(self, ret: int, operation: int | tuple[BsInstType | str, int] | tuple[BsInstType | str, int, int] = -1) -> BsInst | str:
        if isinstance(operation, tuple):
            match operation[0]:
                case BsInstType.NOT:
                    assert len(operation) == 2
                    return BsNot((operation[1],), ret)
                case BsInstType.OR:
                    assert len(operation) == 3
                    return BsOr((operation[1], operation[2]), ret)
                case BsInstType.AND:
                    assert len(operation) == 3
                    return BsAnd((operation[1], operation[2]), ret)
                case BsInstType.XOR:
                    assert len(operation) == 3
                    return BsXor((operation[1], operation[2]), ret)
                case BsInstType.ADVANCE:
                    assert len(operation) == 3
                    return BsAdvance((operation[1], operation[2]), ret)
                case BsInstType.MATCHSTAR:
                    assert len(operation) == 3
                    return BsMatchStar((operation[1], operation[2]), ret)
                case BsInstType.SCANTHRU:
                    assert len(operation) == 3
                    return BsScanThru((operation[1], operation[2]), ret)
                case "Advance":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 2
                    return BsAdvance(operation[1], ret)
                case "MatchStar":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 2
                    return BsMatchStar(operation[1], ret)
                case "ScanThru":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 2
                    return BsScanThru(operation[1], ret)
                case "InFile":
                    assert len(operation) == 2
                    return BsAssign((operation[1],), ret)
                case "TerminateAt":
                    if len(operation) == 3:
                        return BsInst(BsInstType.TERMINATEAT, (operation[1], operation[2],), ret)
                    else:
                        return BsInst(BsInstType.TERMINATEAT, (operation[1],), ret)
                case "AtEOF":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 1
                    return BsInst(BsInstType.ATEOF, operation[1], ret)
                case "Sel":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 3 and isinstance(operation[1][0], int) and isinstance(operation[1][1], int) and isinstance(operation[1][2], int)
                    return BsSel((operation[1][1], operation[1][2]), operation[1][0], ret) # pyright: ignore[reportUnknownArgumentType]
                case "inclusivespan":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 2
                    return BsInst(BsInstType.INCLUSIVESPAN, operation[1], ret)
                case "Lookahead":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 2
                    return BsInst(BsInstType.LOOKAHEAD, operation[1], ret)
                case "Ternary":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 4
                    return BsInst(BsInstType.TERNARY, operation[1], ret)
                case "Repeat":
                    assert isinstance(operation[1], tuple) and len(operation[1]) == 2
                    return BsInst(BsInstType.REPEAT, operation[1], ret)
                case _:
                    raise AssertionError(f"Unmatched operation stmt {operation}")
        else:
            return BsAssign((operation,), ret)

    def binding_list(self, *args):
        return BsInst(BsInstType.PASS, (), -1)

    def stream_binding(self, *args):
        return BsInst(BsInstType.PASS, (), -1)

    def if_stmt(self, condition: int, *args) -> BsIf:
        return BsIf((BsBlock((args,)), None), condition)

    def kernel(self, name: str, *args) -> tuple[str, tuple[BsInst, ...]]:
        return (name, args)

if __name__ == "__main__":
    parser: lark.Lark = lark.Lark.open("icgrep2.lark") # pyright: ignore[reportUnknownMemberType]
    tree: lark.ParseTree = parser.parse(open("icgrep2-example.pablo", "r").read()) # pyright: ignore[reportUnknownMemberType]
    transformer = TreeToBitstream() # pyright: ignore[reportUnknownVariableType]
    tree_kernels: lark.tree.Tree[list[tuple[str, list[BsInst]]]] = transformer.transform(tree) # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    kernels: dict[str, list[BsInst]] = {}
    for kernel in tree_kernels.children: # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        kernels[kernel[0]] = kernel[1] # type: ignore
        if kernel[0].startswith("ic"):
            print(kernel[1])
    # print(kernels)
    # print(kernels.pretty())
    # print(kernels.children[0]) # type: ignore
