import argparse
import os
import subprocess
from .command_tool import exe_command
import bitgen.config as cfg


cuurent_dir: str = os.path.dirname(os.path.abspath(__file__))
small_input: str = os.path.join(cuurent_dir, "../datasets_small/input/abcde.txt")


def _prepare_input_file(text: str, repeat: int, input_size: int) -> str:
    if (input_size <= 0) and (repeat <= 1):
        return text
    with open(text, "rb") as f:
        data = f.read()
    if input_size > 0:
        data = data[:input_size]
    if repeat > 1:
        data = data * repeat
    tmp_path = "/tmp/icgrep_val_input.bin"
    with open(tmp_path, "wb") as f:
        f.write(data)
    return tmp_path


def pcre2pablo(pcre: str, pablo: str) -> str:

    icgrep_cmd = [
        "icgrep",
        "-e=" + pcre,
        "--countall",
        "--if-insertion-gap=2147483647",
        f"--ShowOptimizedPablo={pablo}",
        "--enable-object-cache=0",
        *(["--DisableMatchStar"] if not cfg.GLOBAL_CONFIG["matchstar"] else []),
        small_input,
    ]
    exe_command(icgrep_cmd, check=False, shell=False)
    return pablo


def pcrefile2pablo(pcre_file_path: str, pablo: str) -> subprocess.CompletedProcess[str]:
    icgrep_cmd = [
        "icgrep",
        "-f=" + pcre_file_path,
        "--countall",
        "--if-insertion-gap=2147483647",
        f"--ShowOptimizedPablo={pablo}",
        "--enable-object-cache=0",
        *(["--DisableMatchStar"] if not cfg.GLOBAL_CONFIG["matchstar"] else []),
        small_input,
    ]
    output = exe_command(icgrep_cmd, check=False, shell=False)
    return output


def run_icgrep(
    pcre: str,
    text: str,
    repeat: int = 1,
    input_size: int = -1,
    verbose: bool = True,
) -> subprocess.CompletedProcess[str]:
    input_file = _prepare_input_file(text, repeat, input_size)
    icgrep_cmd = [
        "icgrep",
        "-e=" + pcre,
        "--countall",
        input_file,
    ]
    output = exe_command(icgrep_cmd, check=False, shell=False, verbose=verbose)
    return output


def run_icgrep_from_file(
    file_path: str,
    text: str,
    repeat: int = 1,
    input_size: int = -1,
    verbose: bool = True,
) -> subprocess.CompletedProcess[str]:
    input_file = _prepare_input_file(text, repeat, input_size)
    icgrep_cmd = [
        "icgrep",
        "-f=" + file_path,
        "--countall",
        input_file,
    ]
    output = exe_command(icgrep_cmd, check=False, shell=False, verbose=verbose)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PCRE to Pablo")
    args = parser.parse_args()
