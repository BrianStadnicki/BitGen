import argparse
from typing import Any
import yaml
import sys
import os
import pandas as pd
import io
from itertools import product

from bitgen.tool.timer import global_timer
from bitgen.tool.command_tool import exe_command

from run_bitgen import main as main_ac
from run_icgrep import main as main_icgrep
from run_hs import main as main_hs
from run_ngap import main as main_ngap

from plot.process_result import process_two_stage


exec_input_flags: dict[str, str] = {
    "input_regex_file_flag": "f",
    "input_regex_str_flag": "e",
    "input_stream_flag": "i",
}


def gen_flag_string(name: str, value: Any) -> str:
    if value is None:
        return ""
    if len(name) == 1:
        return f"-{name}={value}"
    elif len(name) == 0:
        return f"{value}"
    else:
        return f"--{name}={value}"


def gen_cmd(
    app_config: dict[str, Any], exec_config: dict[str, Any], options: str
) -> list[dict[str, Any]]:
    cmds: list[dict[str, Any]] = []
    options_list: list[str] = []
    if len(options) > 2:
        options = options[1:-1]  # remove ""
        options_list = options.split(",")
        print(f"Adding options: {options_list}")
    for app in app_config["apps"]:
        for exe in exec_config["schemes"]:
            cmd: list[str] = [exe["env"]]
            # Set input regex file
            if app["type"] == "str":
                # Write all str regexes to a file
                regex = app["regex"]
                if not isinstance(regex, list):
                    regex = [regex]
                tmp_regex_file = f"/tmp/regex_str_{app['name']}.txt"
                with open(tmp_regex_file, "w") as f:
                    for r_id, r in enumerate(regex):
                        if r_id != 0:
                            f.write("\n")
                        r = "/" + r + "/"
                        f.write(r)
                cmd.append(
                    gen_flag_string(
                        exec_input_flags["input_regex_file_flag"], tmp_regex_file
                    )
                )
            elif app["type"] == "xml":
                cmd.append("--xml")
            else:
                regex_path = os.path.join(app_config["root"], app["regex"])
                cmd.append(
                    gen_flag_string(
                        exec_input_flags["input_regex_file_flag"], regex_path
                    )
                )
            # Set input stream file
            input_file = os.path.join(app_config["root"], app["input"])
            cmd.append(gen_flag_string(exec_input_flags["input_stream_flag"], input_file))

            # Set parameters
            param_value_list: list[tuple[str, list[Any]]] = []
            for param_name, param_value in exec_config["common_params"].items():
                if isinstance(param_value, list):
                    param_value_list.append((param_name, param_value))
                else:
                    cmd.append(gen_flag_string(param_name, param_value))
            if exe["params"] is not None:
                for param_name, param_value in exe["params"].items():
                    if isinstance(param_value, list):
                        param_value_list.append((param_name, param_value))
                    else:
                        cmd.append(gen_flag_string(param_name, param_value))
            if app.get("params") is not None:
                for param_name, param_value in app["params"].items():
                    if isinstance(param_value, list):
                        param_value_list.append((param_name, param_value))
                    else:
                        cmd.append(gen_flag_string(param_name, param_value))

            # Generate combinations of parameter values in list
            if len(param_value_list) > 0:
                for param_values in product(*[pv[1] for pv in param_value_list]):
                    exec_params_name: str = exe["name"]
                    cmd_params = cmd.copy()
                    for v_id, v in enumerate(param_values):
                        exec_params_name += f"_{v}"
                        cmd_params.append(gen_flag_string(param_value_list[v_id][0], v))
                    cmd_params = process_cmd(app["name"], exec_params_name, exe["type"], cmd_params)
                    if len(options_list) > 0:
                        for option in options_list:
                            cmd_params.append(option)
                    if "app" not in exe or app["name"] in exe["app"]:
                        cmds.append(
                            {
                                "app": app["name"],
                                "exec": exec_params_name,
                                "type": exe["type"],
                                "cmd": cmd_params,
                                "params": (tuple(pv[0] for pv in param_value_list), param_values),
                            }
                        )
            else:
                cmd = process_cmd(app["name"], exe["name"], exe["type"], cmd)
                if len(options_list) > 0:
                    for option in options_list:
                        cmd.append(option)
                if "app" not in exe or app["name"] in exe["app"]:
                    cmds.append(
                        {
                            "app": app["name"],
                            "exec": exe["name"],
                            "type": exe["type"],
                            "cmd": cmd,
                        }
                    )
    return cmds


def process_cmd(app: str, exe: str, exec_type: str, cmd: list[str]) -> list[str]:
    # Environment variable in command
    BITGEN_ROOT = os.environ.get("BITGEN_ROOT", "")
    if BITGEN_ROOT:
        cmd = [arg.replace("${BITGEN_ROOT}", BITGEN_ROOT) for arg in cmd]
    else:
        raise EnvironmentError("BITGEN_ROOT environment variable not set")
    if app == "Snort" and exe.startswith("ac"):
        cmd.append("--check=0")
    if app == "Protomata" and exe == "ngap":
        cmd.append("--precompute-depth=2")
    return cmd


metrics: list[str] = [
    "sm__inst_executed.sum",
    "sm__inst_executed_pipe_alu.sum",  # Arithmetic Logic Unit
    "sm__inst_executed_pipe_cbu.sum",  # Convergence Barrier Unit.
    "sm__inst_executed_pipe_cbu_pred_off_all.sum",
    "sm__inst_executed_pipe_cbu_pred_on_any.sum",
    "sm__inst_executed_pipe_lsu.sum",  # Load/Store Unit
    "sm__throughput.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.per_cycle_active",
    "smsp__warps_issue_stalled_barrier.sum",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_membar_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_dispatch_per_warp_active.pct",  # SM dispatch stall
    "l1tex__t_sector_hit_rate.pct",  # L1/TEX hit rate
    "lts__t_sector_hit_rate.pct",  # L2 hit rate
    "smsp__thread_inst_executed_per_inst_executed.pct",  # of active threads per instruction executed
    "dram__bytes.sum",  # of bytes accessed in DRAM
    "dram__bytes_read.sum",  # of bytes read from DRAM
    "dram__bytes_write.sum",  # of bytes written to DRAM
    "sm__sass_data_bytes_mem_shared.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",  # L1/TEX shared memory
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_cmd_read.sum",  # L1/TEX shared memory read
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_cmd_write.sum",  # L1/TEX shared memory write
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",  # L1/TEX shared memory bank conflicts
]


def cuda_profile() -> list[str]:
    kernel_name = '"KernelGenerated"'
    _metrics_str = ",".join(metrics)
    profile_cmd = [
        "ncu",
        "--kernel-name",
        kernel_name,
        "--launch-skip",  # skip times
        "5",
        "--launch-count",  # profile times after skipping
        "1",
        "--csv",
    ]
    return profile_cmd


def parse_ncu_csv(output_str: str) -> pd.DataFrame:

    csv_start = output_str.find('"ID","Process ID"')
    if csv_start == -1:
        raise ValueError("CSV header not found in ncu output.")

    csv_data = output_str[csv_start:]
    df = pd.read_csv(io.StringIO(csv_data))
    if "Metric Value" in df.columns:
        df["Metric Value"] = df["Metric Value"].astype(str).str.replace(",", "")
        df["Metric Value"] = pd.to_numeric(df["Metric Value"], errors="coerce")
    return df


def call_run(app: str, exe: str, exec_type: str, cmd: list[str]) -> None:
    sys.argv = cmd
    if exec_type == "ac":
        main_ac()
    elif exec_type == "icgrep":
        main_icgrep()
    elif exec_type == "hs":
        main_hs()
    elif exec_type == "ngap":
        main_ngap()
    else:
        raise ValueError(f"Unknown type {exec_type}")


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--app", type=str, required=True)
    arg_parser.add_argument("--exec", type=str, required=True)
    arg_parser.add_argument("-d", "--dry-run", default=False, action="store_true")
    arg_parser.add_argument("--profile", default=False, action="store_true")

    arg_parser.add_argument("--options", type=str, default="")
    args = arg_parser.parse_args()

    with open(args.app, "r") as f:
        app_config: dict[str, Any] = yaml.safe_load(f)
    with open(args.exec, "r") as f:
        exec_config: dict[str, Any] = yaml.safe_load(f)
    print("Apps:", [app["name"] for app in app_config["apps"]])
    print("Execs:", [scheme["name"] for scheme in exec_config["schemes"]])

    cmds = gen_cmd(app_config, exec_config, args.options)
    print(f"Total commands: {len(cmds)}")

    try:
        global_timer.reset_timings()
        for cmd in cmds:
            app: str = cmd["app"]
            exe: str = cmd["exec"]
            exec_type: str = cmd["type"]
            command: list[str] = cmd["cmd"]
            if "params" in cmd:
                print(f"\033[96mAPP: {app}, EXEC: {exe}, PARAMS: {cmd['params']}\033[0m")
            else:
                print(f"\033[96mAPP: {app}, EXEC: {exe}\033[0m")
            if args.profile:
                command = cuda_profile() + command
            print(f"Command: {' '.join(command)}")
            if not args.dry_run:
                if "params" in cmd:
                    global_timer.set_params(cmd["params"])
                global_timer.set_app(cmd["app"])
                global_timer.set_exe(cmd["exec"])

                if args.profile:
                    output = exe_command(command)
                    print("stdout", output.stdout)
                    print("stderr", output.stderr)
                    ncu_output = parse_ncu_csv(output.stdout)
                    print(ncu_output)
                else:
                    call_run(app, exe, exec_type, command)
                global_timer.display_timings()

    finally:
        if not args.dry_run:
            global_timer.display_timings()
            if global_timer.timing_data:
                result_path = os.path.join(os.environ["BITGEN_ROOT"], "raw_results/ac")
                print(process_two_stage(df=global_timer.get_pd_data()))
                global_timer.save_to_file(result_path)
                global_timer.reset_timings()

            # Save inst stats
            if global_timer.inst_result_config is not None:
                inst_result_config_pd = pd.DataFrame(
                    global_timer.inst_result_config
                )
                print("\n------ Inst Stats ------")
                print(inst_result_config_pd)
                print("-------------------------")
                inst_result_config_path = os.path.join(
                    os.environ["BITGEN_ROOT"], "raw_results/ac_inst_stats"
                )
                global_timer.save_to_file(
                    inst_result_config_path, inst_result_config_pd
                )
            if global_timer.profile_data is not None:
                profile_result_pd = pd.DataFrame(global_timer.profile_data)
                print("\n------ Profile Stats ------")
                print(profile_result_pd)
                print("-------------------------")
                profile_result_path = os.path.join(
                    os.environ["BITGEN_ROOT"], "raw_results/ac_profile"
                )
                global_timer.save_to_file(profile_result_path, profile_result_pd)
