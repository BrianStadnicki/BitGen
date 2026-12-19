from ..inst import BsAdvance, BsAnd, BsAssign, BsIf, BsInst, BsInstType, BsNot, BsOr, BsScanThru, BsWhile, VarNameMap


def _collect_uses(insts: list[BsInst], uses: dict[int, list[BsInst]]) -> None:
    """Record every instruction referencing each integer operand, recursing into nested blocks."""
    for inst in insts:
        if isinstance(inst, BsIf):
            if isinstance(inst.condition, int):
                uses.setdefault(inst.condition, []).append(inst)
            _collect_uses(inst.body_1.body, uses)
            if inst.body_2 is not None:
                _collect_uses(inst.body_2.body, uses)
        elif isinstance(inst, BsWhile):
            if isinstance(inst.condition, int):
                uses.setdefault(inst.condition, []).append(inst)
            _collect_uses(inst.body.body, uses)
        else:
            for op in inst.operands[: inst.n_operand]:
                if isinstance(op, int):
                    uses.setdefault(op, []).append(inst)


def _compute_ascii_sets(
    insts: list[BsInst], var_name_map: VarNameMap
) -> tuple[set[int], set[int]]:
    """Return (implies_ascii, implies_non_ascii) var IDs using the MSB plane (basis0).

    In BitGen's transposed layout, plane 0 (basis0) is byte bit 7 (0x80..0xff).
    A var in implies_ascii is guaranteed 0 on all bytes >= 0x80 (including every byte
    of a valid multi-byte UTF-8 sequence). A var in implies_non_ascii is guaranteed 1
    on all bytes >= 0x80.
    """
    implies_ascii: set[int] = set()
    implies_non_ascii: set[int] = set()

    for var_id, name in var_name_map.items():
        if not isinstance(var_id, int):
            continue
        if name == "basis0":
            implies_non_ascii.add(var_id)
        elif name == "mBarrier_0":
            implies_ascii.add(var_id)

    for inst in insts:
        if isinstance(inst, (BsIf, BsWhile)):
            continue
        ret = inst.ret
        if not isinstance(ret, int) or ret < 0:
            continue
        if isinstance(inst, BsNot):
            op = inst.operand1
            if op in implies_non_ascii:
                implies_ascii.add(ret)
            elif op in implies_ascii:
                implies_non_ascii.add(ret)
        elif isinstance(inst, BsAnd):
            op1, op2 = inst.operand1, inst.operand2
            if op1 in implies_ascii or op2 in implies_ascii:
                implies_ascii.add(ret)
            elif op1 in implies_non_ascii and op2 in implies_non_ascii:
                implies_non_ascii.add(ret)
        elif isinstance(inst, BsOr):
            op1, op2 = inst.operand1, inst.operand2
            if op1 in implies_non_ascii or op2 in implies_non_ascii:
                implies_non_ascii.add(ret)
            elif op1 in implies_ascii and op2 in implies_ascii:
                implies_ascii.add(ret)
        elif isinstance(inst, BsAssign):
            op = inst.operand1
            if op in implies_ascii:
                implies_ascii.add(ret)
            elif op in implies_non_ascii:
                implies_non_ascii.add(ret)

    return implies_ascii, implies_non_ascii


class ascii_advscanto_pass:
    """Lower AdvanceThenScanTo(x, mIndexing_0) to Advance(x, 1) when every consumer is ASCII-only.

    In valid UTF-8, every skipped non-boundary byte and its landing boundary byte have
    basis0 == 1 (>= 0x80). On invalid UTF-8 and EOF, mIndexing_0 == 1 so ScanTo is already
    a no-op. Therefore (AdvanceThenScanTo(x, mIndexing_0) & cc) == (Advance(x, 1) & cc)
    whenever cc provably implies ~basis0.
    """

    def __init__(self) -> None:
        self.pass_name: str = "ascii_advscanto"

    def run(
        self, insts: list[BsInst], var_name_map: VarNameMap
    ) -> tuple[list[BsInst], VarNameMap]:
        implies_ascii, _ = _compute_ascii_sets(insts, var_name_map)
        if not implies_ascii:
            return insts, var_name_map

        uses: dict[int, list[BsInst]] = {}
        _collect_uses(insts, uses)

        new_insts: list[BsInst] = []
        for inst in insts:
            if (
                isinstance(inst, BsScanThru)
                and inst.advance_first
                and isinstance(inst.ret, int)
                and var_name_map.get(inst.operand2) == "mIndexing_0"
            ):
                ret_uses = uses.get(inst.ret, [])
                if ret_uses and all(
                    isinstance(u, BsAnd)
                    and u.type == BsInstType.AND
                    and (
                        (u.operand1 == inst.ret and u.operand2 in implies_ascii)
                        or (u.operand2 == inst.ret and u.operand1 in implies_ascii)
                    )
                    for u in ret_uses
                ):
                    adv = BsAdvance((inst.operand1, 1), inst.ret)
                    adv.comment = inst.comment
                    new_insts.append(adv)
                    continue
            new_insts.append(inst)

        return new_insts, var_name_map
