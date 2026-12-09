from io import TextIOWrapper

from ..inst import BsInst, VarNameMap
from .gen import Generator


class PythonGenerator(Generator):

    def __init__(
        self,
        insts_list: list[list[BsInst]],
        var_name_map_list: list[VarNameMap],
        regex_list: list[list[str]] | list[str] | None = None,
    ) -> None:
        super().__init__(insts_list, var_name_map_list, regex_list)
        self.file_handler: TextIOWrapper | None = None

    def close(self) -> None:
        if self.file_handler is not None:
            self.file_handler.close()
            self.file_handler = None

    def lower_insts_with_map(
        self, insts: list[BsInst] | None, var_name_map: VarNameMap, indent: str = ""
    ) -> None:
        if insts is None or len(insts) == 0:
            return
        assert self.file_handler is not None
        code_lines: list[str] = []
        for inst in insts:
            code_lines.append(inst.lower_to_python(var_name_map, indent))
        code_lines.append("")
        self.file_handler.write("\n".join(code_lines))

    def lower(self, input_path: str | None = None) -> str:
        kernel_file_name = "kernel_0.py"
        kernel_file_path = self.get_kernel_path(kernel_file_name)
        self.file_handler = open(kernel_file_path, "w", encoding="utf-8")
        with open("bitgen/template/template.py", "r", encoding="utf-8") as f:
            template = f.read()
            self.file_handler.write(template)

        indent = "      "
        string_define = [
            "@mytimer(warmup_runs=3, runs=1)",
            "def kernel_generated(basic_stream, bs_result: np.array) -> np.array:",
            f"{indent}basis0 = basic_stream[0]",
            f"{indent}basis1 = basic_stream[1]",
            f"{indent}basis2 = basic_stream[2]",
            f"{indent}basis3 = basic_stream[3]",
            f"{indent}basis4 = basic_stream[4]",
            f"{indent}basis5 = basic_stream[5]",
            f"{indent}basis6 = basic_stream[6]",
            f"{indent}basis7 = basic_stream[7]",
            "",
        ]
        self.file_handler.write("\n".join(string_define))

        for insts, var_name_map in zip(self.insts_list, self.var_name_map_list):
            self.lower_insts_with_map(insts, var_name_map, indent)

        string_kernel_end = [
            f"{indent}return bs_result\n",
            "basic_stream = transpose_byte_to_bitstream(input_stream)",
            "bs_result = create_zeros(len(input_stream) + 1)",
            "result, execution_time = kernel_generated(basic_stream, bs_result)",
            "",
        ]
        self.file_handler.write("\n".join(string_kernel_end))
        self.close()
        return kernel_file_path
