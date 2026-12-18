#!/usr/bin/env python3
"""Monitor regex match count correctness and regressions on small test cases."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = ROOT / "tests" / "count_cases.json"
DEFAULT_BASELINE = ROOT / "tests" / "count_baseline.json"

PASS_RE = re.compile(r"Validation Passed:\s+count\s+(\d+)")
FAIL_RE = re.compile(r"Validation Failed:\s+bs_count:\s+(\d+),\s+icgrep_count:\s+(\d+)")
MISMATCH_RE = re.compile(r"Count array\s+(\d+):\s+(\d+)\s+Expected:\s+(\d+)")


def parse_validation_output(output: str) -> tuple[int | None, int | None, list[dict]]:
    m_pass = PASS_RE.search(output)
    if m_pass:
        count = int(m_pass.group(1))
        return count, count, []

    m_fail = FAIL_RE.search(output)
    if m_fail:
        bs_count = int(m_fail.group(1))
        ref_count = int(m_fail.group(2))
        mismatches = [
            {
                "id": int(m.group(1)),
                "actual": int(m.group(2)),
                "expected": int(m.group(3)),
            }
            for m in MISMATCH_RE.finditer(output)
        ]
        return bs_count, ref_count, mismatches

    return None, None, []


def run_case(case: dict, timeout: int, no_cache: bool) -> dict:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_bitgen.py"),
        f"-f={ROOT / case['regex_file']}",
        f"-i={ROOT / case['input_file']}",
        *case.get("args", []),
        "--check",
        "1",
    ]
    env = os.environ.copy()
    if no_cache:
        env["BITGEN_NO_ICGREP_CACHE"] = "1"

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.monotonic() - t0
    except subprocess.TimeoutExpired:
        return {
            "status": "ERROR",
            "bs_count": None,
            "icgrep_count": None,
            "mismatches": [],
            "elapsed": time.monotonic() - t0,
            "error": f"timeout after {timeout}s",
        }

    combined = proc.stdout + "\n" + proc.stderr
    bs_count, ref_count, mismatches = parse_validation_output(combined)
    if bs_count is None or ref_count is None:
        return {
            "status": "ERROR",
            "bs_count": None,
            "icgrep_count": None,
            "mismatches": [],
            "elapsed": elapsed,
            "error": f"exit={proc.returncode}, validation output not found",
        }

    return {
        "status": "PASS" if bs_count == ref_count else "FAIL",
        "bs_count": bs_count,
        "icgrep_count": ref_count,
        "mismatches": mismatches,
        "elapsed": elapsed,
        "error": None,
    }


def classify_result(res: dict, base: dict | None) -> str:
    if res["status"] == "ERROR":
        return "ERROR"
    matched = res["bs_count"] == res["icgrep_count"]
    if base is None:
        return "PASS" if matched else "FAIL"
    base_matched = base.get("bs_count") == base.get("icgrep_count")
    if matched:
        return "PASS" if base_matched else "FIXED"
    if not base_matched and base.get("bs_count") == res["bs_count"] and base.get("icgrep_count") == res["icgrep_count"]:
        return "KNOWN_MISMATCH"
    return "REGRESSION"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--filter", default="", help="Only run cases matching substring")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="Bypass icgrep count cache")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.filter:
        cases = [c for c in cases if args.filter in c["name"]]

    baseline = {}
    if args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    new_baseline = dict(baseline)
    has_regression = False

    print(f"{'Case':<26} {'Status':<15} {'BS':>10} {'Ref':>10} {'Delta':>8} {'Time':>7}")
    print("-" * 80)

    for case in cases:
        name = case["name"]
        res = run_case(case, timeout=args.timeout, no_cache=args.no_cache)
        verdict = classify_result(res, baseline.get(name))

        if verdict in ("REGRESSION", "ERROR", "FAIL") and not args.update_baseline:
            if verdict in ("REGRESSION", "ERROR"):
                has_regression = True

        bs_str = str(res["bs_count"]) if res["bs_count"] is not None else "-"
        ref_str = str(res["icgrep_count"]) if res["icgrep_count"] is not None else "-"
        delta_str = (
            f"{res['bs_count'] - res['icgrep_count']:+d}"
            if res["bs_count"] is not None and res["icgrep_count"] is not None
            else "-"
        )
        print(f"{name:<26} {verdict:<15} {bs_str:>10} {ref_str:>10} {delta_str:>8} {res['elapsed']:>6.2f}s")

        if res["error"]:
            print(f"  error: {res['error']}")
        for m in res["mismatches"][:5]:
            print(f"  regex[{m['id']}]: bs={m['actual']} expected={m['expected']}")

        if res["status"] != "ERROR":
            new_baseline[name] = {
                "bs_count": res["bs_count"],
                "icgrep_count": res["icgrep_count"],
            }

    if args.update_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(new_baseline, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated baseline: {args.baseline}")

    return 1 if has_regression else 0


if __name__ == "__main__":
    raise SystemExit(main())
