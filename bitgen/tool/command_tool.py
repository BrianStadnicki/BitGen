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

    cached_module_path = cfg.GLOBAL_CONFIG.get("__cached_module_path")
    if cached_module_path:
        log_dir = os.path.join(os.getcwd(), cached_module_path)
        os.makedirs(log_dir, exist_ok=True)
        cmd_err = os.path.join(log_dir, "cmd_err.txt")
        result = subprocess.run(
            cmd,
            capture_output=False,
            text=True,
            check=check,
            shell=shell,
            env=os.environ,
            stderr=open(cmd_err, "a"),
        )
    else:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=check,
            shell=shell,
            env=os.environ,
        )

    
        with open(cmd_err, "a", encoding="utf-8") as f_err:
            f_err.write(f"#########################\n{cmd}\n{result.stderr or ''}\n")

    return result