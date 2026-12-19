from typing import Literal, TypedDict

type zbs_config =  Literal["default", "syncthreads_or"]

class Config(TypedDict):
    warmup_iters: int
    exec_iters: int
    dry_run: bool
    only_output_groupings: bool

    # Regex config
    regex_num: int
    regex_group_number: int
    regex_group_serial: int 
    balance_regex_groups: str

    # Input config
    input_size: int
    repeat_input: int
    multi_input: int
    split_input: int

    #  Compilation config
    pass_cc_advanced: int
    pass_cc_advanced_max: int
    pass_cc_advanced_merge_cc: int
    pass_short_circuit: int
    pass_short_circuit_start: int
    pass_short_circuit_interval: int
    pass_short_circuit_interval_disable: int
    pass_short_circuit_syncpoint: int
    pass_remat_bitwise: bool
    pass_graph_break: int
    pass_print_graph: int
    pass_inst_stats: int
    pass_inst_stats_dyn: int
    parallel_compile_parabix: int
    parallel_compile_cuda: int
    parallel_compile_cuda_lto: int
    backend: str
    pass_zbs_skipping: zbs_config
    funnelshift_r: bool
    shfl_sync_advance: bool
    warp_halo_advance: bool
    prefetch_basis: bool
    matchstar: bool
    

    sort_groups_by_cost: bool
    input_chunks: int
    input_chunk_halo: int
    scanto_impl: Literal["iter", "bitwise", "bitwise_inline"]

    # Backend config: CUDA
    block_size: tuple[int, int, int]
    cuda_register_num: int
    grid_size: tuple[int, int, int]
    cuda_register_usage_level: bool

    # Backend config: Torch
    torch_compile: int
    debug_torch: int

    # Debug config
    profile: bool
    print_bitstream: bool
    print_bit_start: int
    print_zeros: bool
    validation: int
    use_cached_code: bool
    use_pablo_cache: bool
    cached_code_dir: str
    __cached_module_path: str
    __cached_path: str
    cache_dir: str

GLOBAL_CONFIG: Config = {
    "warmup_iters": 0,
    "exec_iters": 0,
    "dry_run": False,
    "only_output_groupings": False,

    # Regex config
    "regex_num": 0,
    "regex_group_number": 0,
    "regex_group_serial": 0, 
    "balance_regex_groups": "",

    # Input config
    "input_size": 0,
    "repeat_input": 0,
    "multi_input": 0,
    "split_input": 0,

    #  Compilation config
    "pass_cc_advanced": 0,
    "pass_cc_advanced_max": 0,
    "pass_cc_advanced_merge_cc": 0,
    "pass_short_circuit": 0,
    "pass_short_circuit_start": 0,
    "pass_short_circuit_interval": 0,
    "pass_short_circuit_interval_disable": 0,
    "pass_short_circuit_syncpoint": 0,
    "pass_remat_bitwise": False,
    "pass_graph_break": 0,
    "pass_print_graph": 0,
    "pass_inst_stats": 0,
    "pass_inst_stats_dyn": 0,
    "parallel_compile_parabix": 0,
    "parallel_compile_cuda": 0,
    "parallel_compile_cuda_lto": 0,
    "pass_zbs_skipping": "default",
    "funnelshift_r": False,
    "shfl_sync_advance": False,
    "warp_halo_advance": False,
    "prefetch_basis": False,
    "backend": "cuda",
    "matchstar": False,

    "sort_groups_by_cost": False,
    "input_chunks": 1,
    "input_chunk_halo": 0,
    "scanto_impl": "bitwise_inline",

    # Backend config: CUDA
    "block_size": (0, 0, 0),
    "cuda_register_num": 0,
    "grid_size": (0, 0, 0),
    "cuda_register_usage_level": False,

    # Backend config: Torch
    "torch_compile": 0,
    "debug_torch": 0,

    # Debug config
    "profile": True,
    "print_bitstream": True,
    "print_bit_start": 0,
    "print_zeros": True,
    "validation": 0,
    "use_cached_code": False,
    "use_pablo_cache": True,
    "cached_code_dir": ".cache_bitgen",
    "__cached_module_path": "kernels/pablo",
    "__cached_path": "",
    "cache_dir": ".cache_bitgen"
}
