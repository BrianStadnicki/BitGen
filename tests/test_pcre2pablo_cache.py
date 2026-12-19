import concurrent.futures
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any
import unittest
from unittest import mock

import bitgen.config as cfg
from bitgen.tool import pcre2pablo as p2p


class TestPcre2PabloCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self._orig_cache_dir = cfg.GLOBAL_CONFIG["cache_dir"]
        self._orig_use_cache = cfg.GLOBAL_CONFIG["use_pablo_cache"]
        self._orig_matchstar = cfg.GLOBAL_CONFIG["matchstar"]
        self._orig_env = os.environ.get("BITGEN_NO_PABLO_CACHE")

        cfg.GLOBAL_CONFIG["cache_dir"] = str(self.tmp / "cache")
        cfg.GLOBAL_CONFIG["use_pablo_cache"] = True
        cfg.GLOBAL_CONFIG["matchstar"] = False
        os.environ.pop("BITGEN_NO_PABLO_CACHE", None)
        p2p.reset_pablo_cache_stats()

        self.identity: dict[str, Any] = {
            "path": "/usr/local/bin/icgrep",
            "mtime_ns": 1000,
            "size": 4096,
            "version": "Parabix revision git-deadbeef\n",
        }

    def tearDown(self) -> None:
        cfg.GLOBAL_CONFIG["cache_dir"] = self._orig_cache_dir
        cfg.GLOBAL_CONFIG["use_pablo_cache"] = self._orig_use_cache
        cfg.GLOBAL_CONFIG["matchstar"] = self._orig_matchstar
        if self._orig_env is None:
            os.environ.pop("BITGEN_NO_PABLO_CACHE", None)
        else:
            os.environ["BITGEN_NO_PABLO_CACHE"] = self._orig_env
        self._tmpdir.cleanup()

    def _fake_exe(
        self, payload: str = "pablo-ir-body", returncode: int = 0
    ) -> mock.MagicMock:
        def side_effect(
            cmd: list[str], check: bool = False, shell: bool = False
        ) -> subprocess.CompletedProcess[str]:
            del check, shell
            for arg in cmd:
                if arg.startswith("--ShowOptimizedPablo="):
                    out_path = arg.split("=", 1)[1]
                    Path(out_path).write_text(payload, encoding="utf-8")
            return subprocess.CompletedProcess(
                args=cmd, returncode=returncode, stdout="", stderr=""
            )

        return mock.MagicMock(side_effect=side_effect)

    def test_pcre2pablo_miss_then_hit_copies_output(self) -> None:
        fake = self._fake_exe("expr-pablo")
        out1 = self.tmp / "out1.pablo"
        out2 = self.tmp / "nested" / "out2.pablo"

        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=self.identity),
            mock.patch.object(p2p, "exe_command", fake),
        ):
            p2p.pcre2pablo("abc+", str(out1))
            out1.unlink()
            p2p.pcre2pablo("abc+", str(out2))

        self.assertEqual(fake.call_count, 1)
        self.assertEqual(out2.read_text(encoding="utf-8"), "expr-pablo")
        self.assertEqual(p2p.get_pablo_cache_stats(), (1, 1))

    def test_pcrefile2pablo_miss_then_hit_across_temp_paths(self) -> None:
        fake = self._fake_exe("file-pablo")
        grp1 = self.tmp / "grp1.txt"
        grp2 = self.tmp / "grp2.txt"
        grp1.write_text("foo\nbar", encoding="utf-8")
        grp2.write_text("foo\nbar", encoding="utf-8")
        out1 = self.tmp / "c1.pablo"
        out2 = self.tmp / "c2.pablo"

        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=self.identity),
            mock.patch.object(p2p, "exe_command", fake),
        ):
            r1 = p2p.pcrefile2pablo(str(grp1), str(out1))
            r2 = p2p.pcrefile2pablo(str(grp2), str(out2))

        self.assertEqual(r1.returncode, 0)
        self.assertEqual(r2.returncode, 0)
        self.assertEqual(fake.call_count, 1)
        self.assertEqual(out2.read_text(encoding="utf-8"), "file-pablo")
        self.assertEqual(p2p.get_pablo_cache_stats(), (1, 1))

    def test_invalidates_on_flag_content_and_version_changes(self) -> None:
        fake = self._fake_exe("pablo")
        grp = self.tmp / "grp.txt"
        grp.write_text("alpha", encoding="utf-8")
        out = self.tmp / "out.pablo"

        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=self.identity),
            mock.patch.object(p2p, "exe_command", fake),
        ):
            p2p.pcrefile2pablo(str(grp), str(out))
            # Flag change
            cfg.GLOBAL_CONFIG["matchstar"] = True
            p2p.pcrefile2pablo(str(grp), str(out))
            # Content change
            grp.write_text("beta", encoding="utf-8")
            p2p.pcrefile2pablo(str(grp), str(out))

        # Binary rebuild change (same version string, different mtime_ns)
        rebuilt = dict(self.identity, mtime_ns=2000)
        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=rebuilt),
            mock.patch.object(p2p, "exe_command", fake),
        ):
            p2p.pcrefile2pablo(str(grp), str(out))

        # Version string change
        upgraded = dict(rebuilt, version="Parabix revision git-cafebabe\n")
        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=upgraded),
            mock.patch.object(p2p, "exe_command", fake),
        ):
            p2p.pcrefile2pablo(str(grp), str(out))

        self.assertEqual(fake.call_count, 5)
        self.assertEqual(p2p.get_pablo_cache_stats(), (0, 5))

    def test_does_not_cache_failures(self) -> None:
        fail_rc = self._fake_exe("bad", returncode=2)
        out = self.tmp / "fail.pablo"

        def no_output(
            cmd: list[str], check: bool = False, shell: bool = False
        ) -> subprocess.CompletedProcess[str]:
            del check, shell
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="", stderr=""
            )

        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=self.identity),
            mock.patch.object(p2p, "exe_command", fail_rc),
        ):
            p2p.pcre2pablo("broken", str(out))
            p2p.pcre2pablo("broken", str(out))
        self.assertEqual(fail_rc.call_count, 2)

        missing_mock = mock.MagicMock(side_effect=no_output)
        out_missing = self.tmp / "missing.pablo"
        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=self.identity),
            mock.patch.object(p2p, "exe_command", missing_mock),
        ):
            p2p.pcre2pablo("missing", str(out_missing))
            p2p.pcre2pablo("missing", str(out_missing))
        self.assertEqual(missing_mock.call_count, 2)

    def test_bypass_via_env_and_config(self) -> None:
        fake = self._fake_exe("pablo")
        out = self.tmp / "out.pablo"

        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=self.identity),
            mock.patch.object(p2p, "exe_command", fake),
        ):
            os.environ["BITGEN_NO_PABLO_CACHE"] = "1"
            p2p.pcre2pablo("abc", str(out))
            p2p.pcre2pablo("abc", str(out))
            self.assertEqual(fake.call_count, 2)

            os.environ.pop("BITGEN_NO_PABLO_CACHE", None)
            cfg.GLOBAL_CONFIG["use_pablo_cache"] = False
            p2p.pcre2pablo("abc", str(out))
            p2p.pcre2pablo("abc", str(out))
            self.assertEqual(fake.call_count, 4)

        self.assertEqual(p2p.get_pablo_cache_stats(), (0, 0))

    def test_parallel_writes_and_reads(self) -> None:
        fake = self._fake_exe("concurrent-pablo")

        def run_one(i: int) -> str:
            out = self.tmp / f"par_{i}.pablo"
            p2p.pcre2pablo("a|b|c", str(out))
            return out.read_text(encoding="utf-8")

        with (
            mock.patch.object(p2p, "_get_icgrep_identity", return_value=self.identity),
            mock.patch.object(p2p, "exe_command", fake),
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                results = list(ex.map(run_one, range(16)))

        self.assertTrue(all(r == "concurrent-pablo" for r in results))
        hits, misses = p2p.get_pablo_cache_stats()
        self.assertEqual(hits + misses, 16)
        self.assertGreaterEqual(misses, 1)


if __name__ == "__main__":
    unittest.main()
