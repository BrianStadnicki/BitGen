from .inst import BsInst, BsInstType
from itertools import chain


class BsBlock(BsInst):

    def __init__(self, operands: tuple[list[BsInst]], ret: int | tuple[int, ...] = 0, name: str = "") -> None:
        super().__init__(BsInstType.BLOCK, operands, ret)
        self.n_operand = 1
        self.name: str = str(name)
        self.body: list[BsInst] = operands[0]
        self.ret = ret

    def lower_to_bitstream(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        codes: list[str] = []
        codes.append(f"{indent}{{")
        body_insts = list(chain(self.body))
        for inst in body_insts:
            codes.append(inst.lower_to_python(var_map, indent + "    "))
        codes.append(f"{indent}}}")
        code = "\n".join(codes)
        return code

    def lower_to_python(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        codes: list[str] = []
        body_insts = list(chain(self.body))
        indent += "    "
        # codes.append(f"{indent}# block {self.name} start")
        for inst in body_insts:
            codes.append(inst.lower_to_python(var_map, indent))
        # codes.append(f"{indent}# block {self.name} end")
        code = "\n".join(codes)
        return code
    
    def lower_to_torch(self, var_map: dict[int | str | tuple[int, ...], str], indent: str = "") -> str:
        codes: list[str] = []
        body_insts = list(chain(self.body))
        indent += "    "
        # codes.append(f"{indent}# block {self.name} start")
        for inst in body_insts:
            codes.append(inst.lower_to_torch(var_map, indent))
        # codes.append(f"{indent}# block {self.name} end")
        code = "\n".join(codes)
        return code
    
    def get_torch_module(self) -> str:
        return "BSBlock"

    def lower_to_cuda(self, var_map: dict[int | str | tuple[int, ...], str] | None, indent: str = "", var_define_map: dict[int | str | tuple[int, ...], int] | None = None) -> str:
        assert var_define_map is not None
        var_define_map_bk = var_define_map.copy()
        # super().lower_to_cuda(var_map, indent, var_define_map)
        codes: list[str] = []
        body_insts = list(chain(self.body))
        for inst in body_insts:
            codes.append(inst.lower_to_cuda(var_map, indent, var_define_map))
        var_define_map.clear()
        var_define_map.update(var_define_map_bk)
        code = "\n".join(codes)
        return code

    def __str_body__(self) -> str:
        block_string = ""
        for idx, inst in enumerate(self.body):
            block_string += str(inst)
            if idx != len(self.body) - 1:
                block_string += ", "
        block_string = "[" + block_string + "]"
        return block_string

    def __str__(self) -> str:
        # body_name = ""
        # if self.name != None and len(self.name) != 0:
        #     body_name = f"\"{self.name}\""

        return "Block" + self.__str_body__()

    def __repr__(self) -> str:
        return self.__str__()
