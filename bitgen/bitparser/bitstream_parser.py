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

import os
import re
import threading
from enum import Enum
import lark

_ICGREP2_PARSER: lark.Lark | None = None
_ICGREP2_PARSER_LOCK = threading.Lock()


def _get_icgrep2_parser() -> lark.Lark:
    global _ICGREP2_PARSER
    if _ICGREP2_PARSER is None:
        with _ICGREP2_PARSER_LOCK:
            if _ICGREP2_PARSER is None:
                lark_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "icgrep2.lark"
                )
                with open(lark_path, "r", encoding="utf-8") as f:
                    _ICGREP2_PARSER = lark.Lark(f.read(), parser="lalr")
    return _ICGREP2_PARSER


_CPP_KEYWORDS: frozenset[str] = frozenset({
    "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
    "case", "catch", "char", "class", "compl", "const", "continue",
    "default", "delete", "do", "double", "else", "enum", "extern",
    "false", "float", "for", "goto", "if", "inline", "int", "long",
    "namespace", "new", "not", "not_eq", "operator", "or", "or_eq",
    "private", "protected", "public", "register", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "template", "this",
    "throw", "true", "try", "typedef", "typename", "union", "unsigned",
    "using", "virtual", "void", "volatile", "while", "xor", "xor_eq",
})


def _sanitize_var_name(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if sanitized in _CPP_KEYWORDS or (sanitized and sanitized[0].isdigit()):
        sanitized = f"v_{sanitized}"
    return sanitized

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
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        if "kernel " in text:
            parser = _get_icgrep2_parser()
            tree = parser.parse(text)
            ic_kernel_tree: lark.Tree[lark.Token] | None = None
            for child in tree.children:
                if (
                    isinstance(child, lark.Tree)
                    and child.data == "kernel"
                    and str(child.children[0]).startswith("ic")
                ):
                    ic_kernel_tree = child
                    break
            if ic_kernel_tree is None:
                raise ValueError(f"No ic* regex kernel found in {file_path}")
            transformer = TreeToBitstream(self)
            _, kernel_insts = transformer.transform(ic_kernel_tree)  # type: ignore[misc]
            if transformer.uses_indexing:
                mindexing_stream_var = self.add_var("tmp_streams")
                mindexing_var = self.add_var("mIndexing_0")
                load_inst = BsStreamLoad((mindexing_stream_var,), mindexing_var)
                load_inst.stream_index = "idx"
                insts.append(load_inst)
            if transformer.uses_barrier:
                insts.extend(transformer.build_barrier_init())
            if transformer.used_cc_streams:
                insts.extend(transformer.build_cc_stream_inits())
            insts.extend(kernel_insts)
        else:
            codes = text.split("\n")
            insts.extend(self.parse_lines(codes))

        if cfg.GLOBAL_CONFIG["backend"] == "cuda":
            var_result_stream = self.add_var("bs_result_stream")
            assert isinstance(insts[-1].ret, int)
            inst_stream_store = BsStreamStore((insts[-1].ret,), var_result_stream)
            has_while = any(inst.type == BsInstType.WHILE for inst in insts)
            inst_stream_store.use_or = (
                cfg.GLOBAL_CONFIG["pass_graph_break"] != -1 or has_while
            )
            # inst_stream_store.use_atomic_or = True
            inst_stream_store.stream_index = "idx"
            insts.append(inst_stream_store)

        # print("insts:", insts)
        return insts


def _flatten_insts(items: tuple[object, ...] | list[object]) -> list[BsInst]:
    flat: list[BsInst] = []
    for item in items:
        if isinstance(item, list):
            flat.extend(item)
        elif isinstance(item, BsInst):
            flat.append(item)
    return flat


@lark.v_args(inline=True)  # pyright: ignore[reportUnknownMemberType]
class TreeToBitstream(lark.Transformer[lark.Token, object]):
    INT = int
    int_literal = int
    IDENT = str
    KERNEL_NAME = str
    BINDING_NAME = str
    TYPE_NAME = str

    def __init__(self, parser: BitstreamParser | None = None) -> None:
        super().__init__()
        self._parser: BitstreamParser = parser if parser is not None else BitstreamParser()
        self.var_name_map: VarNameMap = self._parser.var_name_map
        self.name_var_map: dict[str, int] = self._parser.name_var_map
        self.uses_barrier: bool = False
        self.uses_indexing: bool = False
        self.used_cc_streams: set[str] = set()
        self._tmp_counter: int = 0
        self._i8_repeats: dict[int, int] = {}

    def _new_tmp(self, prefix: str = "tmp") -> int:
        self._tmp_counter += 1
        return self._parser.add_var(f"_{prefix}_{self._tmp_counter}")

    def add_var(self, var_name: str) -> int:
        return self._parser.add_var(_sanitize_var_name(var_name))

    def build_barrier_init(self) -> list[BsInst]:
        """Compute newline (0x0a = 0b00001010) mask into mBarrier_0.

        BitGen's basis0..basis7 are MSB-first (basis0 = bit 7, basis7 = bit 0),
        so 0x0a has basis4=1, basis6=1 and all other basis bits = 0.
        """
        b = [self._parser.add_var(f"basis{i}") for i in range(8)]
        or01 = self._parser.add_var("_nl_or01")
        or23 = self._parser.add_var("_nl_or23")
        or03 = self._parser.add_var("_nl_or03")
        or57 = self._parser.add_var("_nl_or57")
        or_z = self._parser.add_var("_nl_or_zero")
        not_z = self._parser.add_var("_nl_not_zero")
        and_o = self._parser.add_var("_nl_and_one")
        barrier = self._parser.add_var("mBarrier_0")
        return [
            BsOr((b[0], b[1]), or01),
            BsOr((b[2], b[3]), or23),
            BsOr((or01, or23), or03),
            BsOr((b[5], b[7]), or57),
            BsOr((or03, or57), or_z),
            BsNot((or_z,), not_z),
            BsAnd((b[4], b[6]), and_o),
            BsAnd((not_z, and_o), barrier),
        ]

    def var(self, name: str) -> int:
        return self.add_var(name)

    def bit_not(self, op1: object) -> tuple[BsInstType, object]:
        return (BsInstType.NOT, op1)

    def bit_or(self, op1: object, op2: object) -> tuple[BsInstType, object, object]:
        return (BsInstType.OR, op1, op2)

    def bit_and(self, op1: object, op2: object) -> tuple[BsInstType, object, object]:
        return (BsInstType.AND, op1, op2)

    def bit_xor(self, op1: object, op2: object) -> tuple[BsInstType, object, object]:
        return (BsInstType.XOR, op1, op2)

    def build_cc_stream_inits(self) -> list[BsInst]:
        """Compute ASCII character-class input streams from basis0..basis7 (MSB-first)."""
        b = [self._parser.add_var(f"basis{i}") for i in range(8)]
        insts: list[BsInst] = []

        def _not(x: int) -> int:
            r = self._new_tmp("cc")
            insts.append(BsNot((x,), r))
            return r

        def _and(x: int, y: int) -> int:
            r = self._new_tmp("cc")
            insts.append(BsAnd((x, y), r))
            return r

        def _or(x: int, y: int) -> int:
            r = self._new_tmp("cc")
            insts.append(BsOr((x, y), r))
            return r

        def _emit_to(x: int, target_name: str) -> None:
            t = self._parser.add_var(target_name)
            insts.append(BsAssign((x,), t))

        nb0 = _not(b[0])
        nb1 = _not(b[1])
        nb2 = _not(b[2])
        nb3 = _not(b[3])
        nb4 = _not(b[4])
        nb5 = _not(b[5])
        nb6 = _not(b[6])
        nb7 = _not(b[7])

        def _is_digit() -> int:
            # 0x30..0x39: ~b0 & ~b1 & b2 & b3 & (~b4 | (~b5 & ~b6))
            hi = _and(_and(nb0, nb1), _and(b[2], b[3]))
            lo = _or(nb4, _and(nb5, nb6))
            return _and(hi, lo)

        if "General_Category:Decimal_Number" in self.used_cc_streams:
            _emit_to(_is_digit(), "General_Category_Decimal_Number_0")

        if "whitespace" in self.used_cc_streams:
            # 0x20: ~b0 & ~b1 & b2 & ~b3 & ~b4 & ~b5 & ~b6 & ~b7
            sp = _and(_and(_and(nb0, nb1), _and(b[2], nb3)), _and(_and(nb4, nb5), _and(nb6, nb7)))
            # 0x09..0x0d: ~b0 & ~b1 & ~b2 & ~b3 & b4 & ((~b5 & (b6 | b7)) | (b5 & ~b6))
            hi0 = _and(_and(nb0, nb1), _and(nb2, nb3))
            lo_ws = _or(_and(nb5, _or(b[6], b[7])), _and(b[5], nb6))
            ws_ctrl = _and(hi0, _and(b[4], lo_ws))
            _emit_to(_or(sp, ws_ctrl), "whitespace_0")

        if "word" in self.used_cc_streams:
            digit = _is_digit()
            # 0x41..0x5a and 0x61..0x7a: ~b0 & b1 & ((~b3 & (b4|b5|b6|b7)) | (b3 & (~b4 | (~b5 & ~(b6 & b7)))))
            any_4567 = _or(_or(b[4], b[5]), _or(b[6], b[7]))
            lo_a = _and(nb3, any_4567)
            lo_b = _and(b[3], _or(nb4, _and(nb5, _not(_and(b[6], b[7])))))
            alpha = _and(_and(nb0, b[1]), _or(lo_a, lo_b))
            # 0x5f: ~b0 & b1 & ~b2 & b3 & b4 & b5 & b6 & b7
            under = _and(_and(_and(nb0, b[1]), _and(nb2, b[3])), _and(_and(b[4], b[5]), _and(b[6], b[7])))
            _emit_to(_or(_or(digit, alpha), under), "word_0")

        if "Byte_78,88" in self.used_cc_streams:
            # 0x78: ~b0 & b1 & b2 & b3 & b4 & ~b5 & ~b6 & ~b7
            b78 = _and(_and(_and(nb0, b[1]), _and(b[2], b[3])), _and(_and(b[4], nb5), _and(nb6, nb7)))
            _emit_to(b78, "Byte_78_88_0")

        return insts

    def extract(self, var: str, i: int) -> int:
        if var in ("UTF8_basis", "Byte_basis"):
            # Modern icgrep uses LSB-first UTF8_basis/Byte_basis[0..7]; BitGen uses MSB-first basis0..7
            return self._parser.add_var(f"basis{7 - i}")
        if var == "mIndexing" and i == 0:
            self.uses_indexing = True
            return self._parser.add_var("mIndexing_0")
        if var == "mBarrier" and i == 0:
            self.uses_barrier = True
            return self._parser.add_var("mBarrier_0")
        if var in ("whitespace", "word", "General_Category:Decimal_Number", "Byte_78,88") and i == 0:
            self.used_cc_streams.add(var)
            return self._parser.add_var(f"{_sanitize_var_name(var)}_0")
        if var == "matches" and i == 0:
            return self._parser.add_var("output.matches")
        return self.add_var(f"{var}_{i}")

    def ones(self, *args: object) -> int:
        return self._parser.add_var("1")

    def zeroes(self, *args: object) -> int:
        return self._parser.add_var("0")

    def empty_arg(self) -> int:
        return -1

    def call_args(self, *args: object) -> tuple[object, ...]:
        return tuple(args)

    def call(self, operation: str, args: tuple[object, ...] = ()) -> object:
        if operation in ("Int8", "Int16", "Int32", "Int64"):
            return args[0]
        return (operation, args)

    def _emit_i8_lt(self, threshold: int, ret: int, negate: bool = False) -> list[BsInst]:
        """Emit unsigned 8-bit comparison `basis < threshold` (or its negation) over MSB-first basis0..7."""
        if threshold <= 0:
            const_var = self._parser.add_var("1" if negate else "0")
            return [BsAssign((const_var,), ret)]
        if threshold > 255:
            const_var = self._parser.add_var("0" if negate else "1")
            return [BsAssign((const_var,), ret)]

        insts: list[BsInst] = []
        # Walk LSB (i=7, bit 0) -> MSB (i=0, bit 7):
        #   bit == 1: lt_i = ~b[i] | lt_{i+1}
        #   bit == 0: lt_i = ~b[i] & lt_{i+1}
        acc: int | None = None
        for i in range(7, -1, -1):
            bit = (threshold >> (7 - i)) & 1
            if acc is None and bit == 0:
                continue
            b_var = self._parser.add_var(f"basis{i}")
            not_b = self._new_tmp("i8_not")
            insts.append(BsNot((b_var,), not_b))
            if acc is None:
                acc = not_b
            else:
                out_var = ret if (i == 0 and not negate) else self._new_tmp("i8_lt")
                if bit:
                    insts.append(BsOr((not_b, acc), out_var))
                else:
                    insts.append(BsAnd((not_b, acc), out_var))
                acc = out_var

        assert acc is not None
        if negate:
            insts.append(BsNot((acc,), ret))
        elif acc != ret:
            insts.append(BsAssign((acc,), ret))
        return insts

    def _emit_cmp_op(self, tree: lark.Tree[object], ret: int) -> list[BsInst]:
        lhs, op_tok, rhs = tree.children
        assert isinstance(lhs, int) and isinstance(rhs, int)
        op_str = str(op_tok)
        basis7_var = self._parser.add_var("basis7")
        i8_val: int | None = None
        swapped = False
        if lhs == basis7_var and rhs in self._i8_repeats:
            i8_val = self._i8_repeats[rhs]
        elif rhs == basis7_var and lhs in self._i8_repeats:
            i8_val = self._i8_repeats[lhs]
            swapped = True
        if i8_val is not None:
            if swapped:
                flip_map = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
                op_str = flip_map.get(op_str, op_str)
            if op_str in ("<", "<=", ">", ">="):
                if op_str == "<":
                    return self._emit_i8_lt(i8_val, ret, negate=False)
                if op_str == "<=":
                    return self._emit_i8_lt(i8_val + 1, ret, negate=False)
                if op_str == ">=":
                    return self._emit_i8_lt(i8_val, ret, negate=True)
                return self._emit_i8_lt(i8_val + 1, ret, negate=True)
            insts: list[BsInst] = []
            terms: list[int] = []
            for i in range(8):
                b_var = self._parser.add_var(f"basis{i}")
                if (i8_val >> (7 - i)) & 1:
                    terms.append(b_var)
                else:
                    not_tmp = self._new_tmp("i8_not")
                    insts.append(BsNot((b_var,), not_tmp))
                    terms.append(not_tmp)
            acc = terms[0]
            for idx_t, t in enumerate(terms[1:]):
                is_last = idx_t == len(terms) - 2
                out_var = ret if (is_last and op_str == "==") else self._new_tmp("i8_and")
                insts.append(BsAnd((acc, t), out_var))
                acc = out_var
            if op_str == "!=":
                insts.append(BsNot((acc,), ret))
            elif op_str != "==":
                raise AssertionError(f"Unsupported cmp_op: {op_str}")
            return insts
        if op_str == "==":
            xor_tmp = self._new_tmp("cmp_xor")
            return [
                BsXor((lhs, rhs), xor_tmp),
                BsNot((xor_tmp,), ret),
            ]
        if op_str == "!=":
            return [BsXor((lhs, rhs), ret)]
        raise AssertionError(f"Unsupported cmp_op: {op_str}")

    def _emit_operand(self, expr: object, target: int | None = None) -> tuple[list[BsInst], int]:
        if isinstance(expr, int):
            return [], expr
        if isinstance(expr, lark.Tree) and getattr(expr, "data", None) == "cmp_op":
            out_id = target if target is not None else self._new_tmp("cmp")
            return self._emit_cmp_op(expr, out_id), out_id
        if isinstance(expr, tuple):
            op = expr[0]
            out_id = target if target is not None else self._new_tmp("bin")
            if op == BsInstType.NOT:
                assert len(expr) == 2
                inner_insts, inner_id = self._emit_operand(expr[1])
                return [*inner_insts, BsNot((inner_id,), out_id)], out_id
            return self._emit_binary_chain(op, expr[1], expr[2], out_id), out_id
        raise AssertionError(f"Unexpected expression operand: {expr!r}")

    def _emit_binary_chain(
        self, op_type: BsInstType, lhs: object, rhs: object, ret: int
    ) -> list[BsInst]:
        lhs_insts, lhs_id = self._emit_operand(lhs)
        rhs_insts, rhs_id = self._emit_operand(rhs)
        insts: list[BsInst] = [*lhs_insts, *rhs_insts]
        if op_type == BsInstType.AND:
            insts.append(BsAnd((lhs_id, rhs_id), ret))
        elif op_type == BsInstType.OR:
            insts.append(BsOr((lhs_id, rhs_id), ret))
        elif op_type == BsInstType.XOR:
            insts.append(BsXor((lhs_id, rhs_id), ret))
        else:
            raise ValueError(f"Unsupported binary op: {op_type}")
        return insts

    def assign_stmt(self, *args: object) -> BsInst | list[BsInst] | object:
        # Unnamed statement (` = expr`) has only 1 child; discard it
        if len(args) == 1:
            return lark.Discard
        ret, operation = args[0], args[1]
        assert isinstance(ret, int)

        if isinstance(operation, int):
            return BsAssign((operation,), ret)

        if isinstance(operation, lark.Tree) and getattr(operation, "data", None) == "cmp_op":
            cmp_insts = self._emit_cmp_op(operation, ret)
            return cmp_insts[0] if len(cmp_insts) == 1 else cmp_insts

        if isinstance(operation, tuple):
            op = operation[0]
            match op:
                case BsInstType.NOT:
                    assert len(operation) == 2
                    inner_insts, inner_id = self._emit_operand(operation[1])
                    if not inner_insts:
                        return BsNot((inner_id,), ret)
                    return [*inner_insts, BsNot((inner_id,), ret)]
                case BsInstType.OR | BsInstType.AND | BsInstType.XOR:
                    assert len(operation) == 3
                    chain = self._emit_binary_chain(op, operation[1], operation[2], ret)
                    return chain[0] if len(chain) == 1 else chain
                case "Advance":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 2
                    assert isinstance(call_args[0], int) and isinstance(call_args[1], int)
                    return BsAdvance((call_args[0], call_args[1]), ret)
                case "IndexedAdvance":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) in (2, 3)
                    strm, index_strm = call_args[0], call_args[1]
                    shift_amount = call_args[2] if len(call_args) == 3 else 1
                    assert (
                        isinstance(strm, int)
                        and isinstance(index_strm, int)
                        and isinstance(shift_amount, int)
                    )
                    # BitGen lowers mIndexing_0/all-ones advances as fixed byte-stride advances.
                    if index_strm in (self._parser.add_var("1"), self._parser.add_var("mIndexing_0")):
                        return BsAdvance((strm, shift_amount), ret)
                    raise AssertionError(
                        f"Unsupported IndexedAdvance index stream: {self.var_name_map.get(index_strm, index_strm)}"
                    )
                case "AdvanceThenScanTo":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 2
                    assert isinstance(call_args[0], int) and isinstance(call_args[1], int)
                    # Only all-ones index streams are fixed 1-byte advances; mIndexing_0 skips multi-byte UTF-8 continuations.
                    if call_args[1] == self._parser.add_var("1"):
                        return BsAdvance((call_args[0], 1), ret)
                    return BsScanThru((call_args[0], call_args[1]), ret, advance_first=True)
                case "ScanTo":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 2
                    assert isinstance(call_args[0], int) and isinstance(call_args[1], int)
                    # Only all-ones index streams are no-ops; mIndexing_0 can be 0 (e.g. UTF-8 multi-byte / invalid lead bytes).
                    if call_args[1] == self._parser.add_var("1"):
                        return BsAssign((call_args[0],), ret)
                    return BsScanThru((call_args[0], call_args[1]), ret, advance_first=False)
                case "MatchStar":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 2
                    assert isinstance(call_args[0], int) and isinstance(call_args[1], int)
                    return BsMatchStar((call_args[0], call_args[1]), ret)
                case "ScanThru":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 2
                    assert isinstance(call_args[0], int) and isinstance(call_args[1], int)
                    return BsScanThru((call_args[0], call_args[1]), ret)
                case "InFile":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 1
                    raw_arg = call_args[0]
                    if isinstance(raw_arg, lark.Tree) and raw_arg.data == "cmp_op":
                        cmp_insts = self._emit_cmp_op(raw_arg, ret)
                        return cmp_insts[0] if len(cmp_insts) == 1 else cmp_insts
                    arg = (
                        self._parser.add_var(raw_arg)
                        if isinstance(raw_arg, str)
                        else raw_arg
                    )
                    assert isinstance(arg, int), f"Unexpected InFile arg: {raw_arg!r}"
                    return BsAssign((arg,), ret)
                case "Sel":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 3
                    cond, true_val, false_val = call_args
                    assert isinstance(cond, int) and isinstance(true_val, int) and isinstance(false_val, int)
                    if cfg.GLOBAL_CONFIG["backend"] == "cuda":
                        not_cond = self._new_tmp("sel_not")
                        mask_true = self._new_tmp("sel_t")
                        mask_false = self._new_tmp("sel_f")
                        return [
                            BsNot((cond,), not_cond),
                            BsAnd((cond, true_val), mask_true),
                            BsAnd((not_cond, false_val), mask_false),
                            BsOr((mask_true, mask_false), ret),
                        ]
                    return BsSel((true_val, false_val), cond, ret)
                case "Repeat":
                    call_args = operation[1]
                    assert isinstance(call_args, tuple) and len(call_args) == 2
                    width, val = call_args
                    assert isinstance(width, int) and isinstance(val, int)
                    if width == 8:
                        self._i8_repeats[ret] = val
                    if val == 0:
                        return BsAssign((self._parser.add_var("0"),), ret)
                    if val == (1 << width) - 1:
                        return BsAssign((self._parser.add_var("1"),), ret)
                    if width == 8:
                        return BsAssign((self._parser.add_var("0"),), ret)
                    raise AssertionError(f"Unsupported Repeat({width}, {val})")
                case _:
                    raise AssertionError(f"Unmatched operation stmt {operation}")

        raise AssertionError(f"Unexpected assignment RHS: {operation}")

    def binding_list(self, *args: object) -> object:
        return lark.Discard

    def stream_binding(self, *args: object) -> object:
        return lark.Discard

    def scalar_binding(self, *args: object) -> object:
        return lark.Discard

    def if_stmt(self, condition: int, *args: object) -> BsIf:
        body_insts = _flatten_insts(args)
        body_ret = body_insts[-1].ret if body_insts else 0
        body_block = BsBlock((body_insts,), body_ret)
        return BsIf((body_block, None), condition, body_ret)

    def while_stmt(self, condition: int, *args: object) -> BsWhile:
        body_insts = _flatten_insts(args)
        body_ret = body_insts[-1].ret if body_insts else 0
        body_block = BsBlock((body_insts,), body_ret)
        return BsWhile((body_block,), condition)

    def kernel(self, name: str, *args: object) -> tuple[str, list[BsInst]]:
        return (name, _flatten_insts(args))


if __name__ == "__main__":
    parser = _get_icgrep2_parser()
    example_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "icgrep2-example.pablo"
    )
    with open(example_path, "r", encoding="utf-8") as f:
        tree = parser.parse(f.read())
    for child in tree.children:
        if isinstance(child, lark.Tree) and child.data == "kernel" and str(child.children[0]).startswith("ic"):
            name, stmts = TreeToBitstream().transform(child)  # type: ignore[misc]
            print(f"Kernel {name}: {len(stmts)} instructions")
