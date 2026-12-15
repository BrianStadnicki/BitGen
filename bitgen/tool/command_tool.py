import subprocess
import shlex
import os
from ..log import MyLogger
import bitgen.config as cfg

BS_HOME: str | None = os.environ.get("BS_HOME")

def exe_command(
    command: str | list[str],
    check: bool = True,
    shell: bool = True,
    verbose: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd: str | list[str]
    if not shell:
        if isinstance(command, str):
            cmd = shlex.split(command)
        else:
            cmd = command
        # command = [c.replace("${BS_HOME}", BS_HOME) for c in command]
        if verbose:
            command_str = " ".join(cmd)
            MyLogger.debug(f"Execute: {command_str}")
    else:
        if isinstance(command, list):
            cmd = " ".join(command)
        else:
            cmd = command
        # command = command.replace("${BS_HOME}", BS_HOME)
        if verbose:
            MyLogger.debug(f"Execute: {cmd}")


    os.makedirs(
        os.path.join(os.getcwd(), cfg.GLOBAL_CONFIG["__cached_module_path"]),
        exist_ok=True,
    )

    cmd_err = os.path.join(
            os.getcwd(), cfg.GLOBAL_CONFIG["__cached_module_path"], "cmd_err.txt"
        )


    with open(cmd_err, "a", encoding="utf-8") as f_err:
        f_err.write(f"#########################\n{cmd}\n\n")
        result = subprocess.run(
            cmd,
            capture_output=False,
            text=True,
            check=False,
            shell=False,
            env=os.environ,
            stderr=f_err
        )

    
    return result