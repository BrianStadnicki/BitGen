import argparse
import os
import subprocess
from .command_tool import exe_command
import bitgen.config as cfg


cuurent_dir: str = os.path.dirname(os.path.abspath(__file__))
small_input: str = os.path.join(cuurent_dir, "../datasets_small/input/abcde.txt")


def pcre2pablo(pcre: str, pablo: str) -> str:

    icgrep_cmd = [
        "icgrep",
        # '-e="' + pcre + '"',
        "-e=" + pcre,
        f"-print-pablo={pablo}",
        "-c",
        "-if-insertion-gap=2147483647",
        "-disable-matchstar" if not cfg.GLOBAL_CONFIG["matchstar"] else "",
        "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
        small_input,
    ]
    exe_command(icgrep_cmd, check=False, shell=False)
    return pablo


def pcrefile2pablo(pcre_file_path: str, pablo: str) -> subprocess.CompletedProcess[str]:
    icgrep_cmd = [
        "icgrep",
        # '-e="' + pcre + '"',
        "-f=" + pcre_file_path,
        f"-print-pablo={pablo}",
        "-c",
        "-if-insertion-gap=2147483647",
        "-disable-matchstar" if not cfg.GLOBAL_CONFIG["matchstar"] else "",
        "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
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
    icgrep_cmd = [
        "icgrep",
        "-e=" + pcre,
        "-c",
        # "-if-insertion-gap=2147483647",
        # "-disable-matchstar",
        # "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
        f"-d={repeat}",
        f"-s={input_size}",
        text,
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
    icgrep_cmd = [
        "icgrep",
        "-f=" + file_path,
        "-c",
        # "-if-insertion-gap=2147483647",
        # "-disable-matchstar",
        # "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
        f"-d={repeat}",
        f"-s={input_size}",
        text,
    ]
    output = exe_command(icgrep_cmd, check=False, shell=False, verbose=verbose)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PCRE to Pablo")
    args = parser.parse_args()
