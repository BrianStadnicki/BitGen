from io import TextIOWrapper
import os

from ..inst import BsInst, VarNameMap
from .. import config as cfg


class Generator:

    def __init__(
        self,
        insts_list: list[list[BsInst]],
        var_name_map_list: list[VarNameMap],
        regex_list: list[list[str]] | list[str] | None = None,
    ) -> None:
        assert len(insts_list) == len(var_name_map_list)
        if (regex_list is not None) and (not cfg.GLOBAL_CONFIG["use_cached_code"]):
            assert len(insts_list) == len(regex_list)
        self.insts_list: list[list[BsInst]] = insts_list
        self.var_name_map_list: list[VarNameMap] = var_name_map_list
        self.regex_list: list[list[str]] | list[str] | None = regex_list

    def close(self) -> None:
        pass

    def get_kernel_path(self, kerne_file_name: str) -> str:
        __cached_module_path = cfg.GLOBAL_CONFIG["__cached_module_path"]
        kernel_file_path = os.path.join(
            os.getcwd(), __cached_module_path, "kernels/", kerne_file_name
        )
        os.makedirs(os.path.dirname(kernel_file_path), exist_ok=True)
        return kernel_file_path

    def gen_kernel_module_file(self, kernel_file_name_list: list[str]) -> None:
        __cached_module_path = cfg.GLOBAL_CONFIG["__cached_module_path"]
        module_file = os.path.join(
            os.getcwd(), __cached_module_path, "kernels/", "__init__.py"
        )
        with open(module_file, "w") as f:
            for kernel_file_name in kernel_file_name_list:
                kernel_file_name = kernel_file_name.split(".")[0]
                f.write(f"import kernels.{kernel_file_name} as {kernel_file_name}\n")

    def add_lines(
        self, file_handle: TextIOWrapper, lines: list[str] | str, indent: str = ""
    ) -> None:
        if isinstance(lines, list):
            indented_lines = [indent + line + "\n" for line in lines]
            file_handle.write("".join(indented_lines))
        else:
            file_handle.write(indent + lines + "\n")

    def lower_insts(self, insts: list[BsInst], indent: str = "") -> None:
        pass

    def lower(self, input_path: str | None = None) -> str:
        return ""
