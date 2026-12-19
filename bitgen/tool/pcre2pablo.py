import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Literal
from .command_tool import exe_command
from ..log import MyLogger
import bitgen.config as cfg


cuurent_dir: str = os.path.dirname(os.path.abspath(__file__))
small_input: str = os.path.join(cuurent_dir, "../datasets_small/input/abcde.txt")

_stats_lock = threading.Lock()
_cache_hits = 0
_cache_misses = 0


def reset_pablo_cache_stats() -> None:
    global _cache_hits, _cache_misses
    with _stats_lock:
        _cache_hits = 0
        _cache_misses = 0


def get_pablo_cache_stats() -> tuple[int, int]:
    """Return (hits, misses) since the last reset."""
    with _stats_lock:
        return (_cache_hits, _cache_misses)


def _record_cache_hit() -> None:
    global _cache_hits
    with _stats_lock:
        _cache_hits += 1


def _record_cache_miss() -> None:
    global _cache_misses
    with _stats_lock:
        _cache_misses += 1


def _is_pablo_cache_enabled() -> bool:
    return bool(cfg.GLOBAL_CONFIG.get("use_pablo_cache", True)) and not os.environ.get(
        "BITGEN_NO_PABLO_CACHE"
    )


@functools.lru_cache(maxsize=4)
def _query_icgrep_version(resolved_path: str, mtime_ns: int, size: int) -> str | None:
    # Keyed on stat metadata so local rebuilds on the same git revision re-query --version.
    del mtime_ns, size
    try:
        res = subprocess.run(
            [resolved_path, "--version"],
            capture_output=True,
            text=True,
            check=False,
            env=os.environ,
        )
    except OSError:
        return None
    if res.returncode != 0:
        return None
    return res.stdout


def _get_icgrep_identity() -> dict[str, Any] | None:
    resolved = shutil.which("icgrep")
    if resolved is None:
        return None
    try:
        st = os.stat(resolved)
    except OSError:
        return None
    version = _query_icgrep_version(resolved, st.st_mtime_ns, st.st_size)
    if version is None:
        return None
    return {
        "path": resolved,
        "mtime_ns": st.st_mtime_ns,
        "size": st.st_size,
        "version": version,
    }


def _compute_pablo_cache_key(
    mode: Literal["expr", "file"],
    content_bytes: bytes,
    flags: list[str],
    identity: dict[str, Any],
) -> str:
    payload = json.dumps(
        {
            "mode": mode,
            "content_sha256": hashlib.sha256(content_bytes).hexdigest(),
            "flags": flags,
            "icgrep": identity,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pablo_cache_path(key: str) -> Path:
    return Path(cfg.GLOBAL_CONFIG["cache_dir"]) / "pablo" / f"{key}.pablo"


def _store_pablo_cache(cache_path: Path, src_pablo: str) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_path.parent, prefix=".tmp_", suffix=".pablo", delete=False
        ) as tmp_file:
            tmp_path = tmp_file.name
        shutil.copyfile(src_pablo, tmp_path)
        os.replace(tmp_path, cache_path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _icgrep_pablo_flags() -> list[str]:
    return [
        "--countall",
        "--if-insertion-gap=2147483647",
        "--BitMovement=Advance",
        "--enable-object-cache=0",
        *(["--DisableMatchStar"] if not cfg.GLOBAL_CONFIG["matchstar"] else []),
    ]


def _run_pcre2pablo(
    mode: Literal["expr", "file"],
    content_bytes: bytes | None,
    icgrep_cmd: list[str],
    flags: list[str],
    pablo: str,
) -> subprocess.CompletedProcess[str]:
    cache_key: str | None = None
    cache_path: Path | None = None

    if content_bytes is not None and _is_pablo_cache_enabled():
        identity = _get_icgrep_identity()
        if identity is not None:
            cache_key = _compute_pablo_cache_key(mode, content_bytes, flags, identity)
            cache_path = _pablo_cache_path(cache_key)
            if cache_path.is_file() and cache_path.stat().st_size > 0:
                pablo_dir = os.path.dirname(pablo)
                if pablo_dir:
                    os.makedirs(pablo_dir, exist_ok=True)
                shutil.copy2(cache_path, pablo)
                _record_cache_hit()
                MyLogger.debug(f"[pablo-cache] HIT {cache_key}")
                return subprocess.CompletedProcess(
                    args=icgrep_cmd, returncode=0, stdout="", stderr=""
                )
            _record_cache_miss()
            MyLogger.debug(f"[pablo-cache] MISS {cache_key}")

    output = exe_command(icgrep_cmd, check=False, shell=False)
    if (
        cache_path is not None
        and output.returncode in (0, 1)
        and os.path.exists(pablo)
        and os.path.getsize(pablo) > 0
    ):
        _store_pablo_cache(cache_path, pablo)
    return output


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
    flags = _icgrep_pablo_flags()
    icgrep_cmd = [
        "icgrep",
        "-e=" + pcre,
        *flags,
        f"--ShowOptimizedPablo={pablo}",
        small_input,
    ]
    content_bytes = pcre.encode("utf-8") if _is_pablo_cache_enabled() else None
    _run_pcre2pablo("expr", content_bytes, icgrep_cmd, flags, pablo)
    return pablo


def pcrefile2pablo(pcre_file_path: str, pablo: str) -> subprocess.CompletedProcess[str]:
    flags = _icgrep_pablo_flags()
    icgrep_cmd = [
        "icgrep",
        "-f=" + pcre_file_path,
        *flags,
        f"--ShowOptimizedPablo={pablo}",
        small_input,
    ]
    content_bytes: bytes | None = None
    if _is_pablo_cache_enabled():
        try:
            content_bytes = Path(pcre_file_path).read_bytes()
        except OSError:
            content_bytes = None
    return _run_pcre2pablo("file", content_bytes, icgrep_cmd, flags, pablo)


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
