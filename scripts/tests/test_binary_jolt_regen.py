import hashlib
import json
import lzma
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts.binary_jolt_regen import (
    MANIFEST, SHAPE_ARCHIVE, SHAPE_GUEST, SHAPE_PLAN, Input, Manifest, _relative_on_fs,
    _run_locked, _signal_group, bootstrap_cpu, copy_checkout, cpu_commands, stage_inputs,
)


def artifact(path, stage="guests", generator="build-guests", **fields):
    return dict(path=path, stage=stage, generator=generator, sha256="a" * 64, **fields)


class ManifestTests(unittest.TestCase):
    def read(self, artifacts, inputs=()):
        document = {
            "format_epoch": 2,
            "base": "b" * 40,
            "toolchains": {"host_rustc": "host", "guest_rustc": "guest", "objdump": "llvm"},
            "inputs": list(inputs),
            "artifacts": artifacts,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return Manifest.read(path)

    def test_manifest_reads_artifacts_and_stage_scoped_external_inputs(self):
        manifest = self.read(
            [artifact("guests/guest.elf", unchanged=True)],
            [{"path": "$REGEN_INPUTS/block/input.bin", "sha256": "c" * 64, "stage": "frames"}],
        )
        guest, = manifest.select("guests")
        block, = manifest.inputs
        self.assertTrue(guest.unchanged)
        self.assertTrue(block.external)
        self.assertEqual(block.path.as_posix(), "block/input.bin")
        self.assertEqual(block.stages, ("frames",))

    def test_selection_filters_by_stage_and_path_in_manifest_order(self):
        manifest = self.read([
            artifact("guests/z.elf"),
            artifact("keys/base.bin", "keys"),
            artifact("guests/traps.json"),
            artifact("guests/a.elf"),
            artifact("guests/old.bin", "frozen", "frozen: negative control"),
        ])
        self.assertEqual(
            [row.path.as_posix() for row in manifest.select("guests", "*.elf")],
            ["guests/z.elf", "guests/a.elf"],
        )
        self.assertEqual(manifest.select("frames"), ())
        with self.assertRaisesRegex(ValueError, "no artifacts matching"):
            manifest.select("frames", "*.bin")

    def test_reader_rejects_paths_outside_checkout_and_duplicate_outputs(self):
        for path in ("../guest.elf", "/guest.elf", "guests/../guest.elf"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "invalid relative path"):
                self.read([artifact(path)])
        with self.assertRaisesRegex(ValueError, "duplicate artifact paths"):
            self.read([artifact("guest.elf"), artifact("guest.elf", "frames")])

    def test_frozen_artifact_requires_a_reason(self):
        with self.assertRaisesRegex(ValueError, "frozen reason"):
            self.read([artifact("old.bin", "frozen", "frozen: ")])


class ShapeInputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.checkout = Path(__file__).resolve().parents[2]
        self.manifest = Manifest.read(self.checkout / MANIFEST)

    def stage(self, inputs=None):
        scratch = Path(self.enterContext(tempfile.TemporaryDirectory()))
        return stage_inputs(self.root, self.manifest, "cpu", inputs, scratch)

    # keep: (a) CPU stages the pinned fixtures only when no override exists.
    def test_cpu_defaults_and_overrides(self):
        (self.root / "scripts").symlink_to(self.checkout / "scripts")
        inputs = self.stage()
        self.assertEqual((inputs / SHAPE_GUEST).stat().st_size, 34_174_472)
        self.assertFalse((self.root / "shape-inputs").exists())
        (self.root / "shape-inputs").mkdir()
        with self.assertRaises(FileNotFoundError):
            self.stage()
        self.assertEqual(self.stage(inputs), inputs)
        (inputs / SHAPE_PLAN).write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "expected SHA-256"):
            self.stage(inputs)

    # keep: (b) Missing, malformed, oversized and unpinned bundled inputs fail before generation.
    def test_cpu_bad_fixtures(self):
        fixtures = self.root / "scripts/fixtures"
        (fixtures / "shape-inputs").mkdir(parents=True)
        (fixtures / SHAPE_PLAN).symlink_to(self.checkout / "scripts/fixtures" / SHAPE_PLAN)
        with self.assertRaises(FileNotFoundError):
            self.stage()
        with patch("scripts.binary_jolt_regen.SHAPE_GUEST_BYTES", 4):
            fake = lzma.compress(b"fake")
            for data, error in [(fake[:-1], "truncated"), (fake + b"x", "trailing"),
                                (b"invalid data", "invalid XZ"),
                                (lzma.compress(b"large"), "exceeds"), (fake, "expected SHA-256")]:
                (fixtures / SHAPE_ARCHIVE).write_bytes(data)
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    self.stage()


class CheckoutTests(unittest.TestCase):
    # keep: (b) Guest-only runs can recover the pinned SDK without overriding supplied inputs.
    def test_guest_sdk_from_git(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rev = "b" * 40
            archive = b"pinned"
            item = Input(Path(f"binary-jolt-sdk-{rev}.tar.gz"), hashlib.sha256(archive).hexdigest(),
                         ("guests",), True)
            manifest = Manifest({"toolchains": {"sdk_cli_source": rev}}, (), (item,))

            def git_archive(argv, *, cwd, check):
                self.assertEqual(argv, ["git", "archive", "--format=tar.gz", "-o",
                                        root / "inputs" / item.path, rev])
                argv[4].write_bytes(archive)

            with patch("scripts.binary_jolt_regen.subprocess.run", git_archive):
                inputs = stage_inputs(root, manifest, "guests", None, root)
            self.assertEqual((inputs / item.path).read_bytes(), archive)
            (inputs / item.path).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "expected SHA-256"):
                stage_inputs(root, manifest, "guests", inputs, root)

    # keep: (b) A cached writer must not hide local edits or leak stale output.
    def test_git_sync_compares_both_copies_and_keeps_untracked_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            staged = root / "target" / "source"
            staged.mkdir(parents=True)
            source = root / "input"
            source.write_bytes(b"old")
            subprocess.run(["git", "add", "input"], cwd=root, check=True)
            (root / "helper").write_bytes(b"tool")
            copy_checkout(root, staged, staged.parent, git_sync=True)
            stable = (staged / "helper").stat().st_mtime_ns
            timestamp = source.stat().st_mtime_ns
            source.write_bytes(b"new")
            os.utime(source, ns=(timestamp, timestamp))
            copy_checkout(root, staged, staged.parent, git_sync=True)
            self.assertEqual((staged / "input").read_bytes(), b"new")
            self.assertEqual((staged / "helper").stat().st_mtime_ns, stable)
            (staged / "input").write_bytes(b"bad")
            (root / "helper").unlink()
            copy_checkout(root, staged, staged.parent, git_sync=True)
            self.assertEqual((staged / "input").read_bytes(), b"new")
            self.assertFalse((staged / "helper").exists())

    # keep: (a) A subset only invokes the requested writers, in manifest order.
    def test_cpu_glob_batches_one_driver(self):
        manifest = Manifest.read(Path(__file__).resolve().parents[2] / "scripts/binary-jolt-epoch-artifacts.json")
        for glob, expected in [("*transcript_policy.json", ["transcript"]),
                               ("*", ["mul", "continuations", "bitz", "family", "transcript",
                                      "registration", "digest", "routes", "decode", "shapes",
                                      "catalogue"])]:
            env = {}
            commands = dict.fromkeys(a.generator for a in manifest.select("cpu", glob))
            script, = cpu_commands(commands, env, Path("scratch"))
            self.assertEqual(env["REGEN_CPU_TASKS"].splitlines(), expected)
            self.assertEqual(script.count("cargo "), 1)
        changed = next(iter(commands)).replace("cargo nextest", "cargo nextest --verbose")
        self.assertEqual(cpu_commands([changed], {}, Path("scratch")), [changed])

    # keep: (b) rest embeds the fixtures that its independent recipes can restore
    def test_missing_cpu_inputs_precede_the_driver(self):
        root = Path(__file__).resolve().parents[2]
        manifest = Manifest.read(root / "scripts/binary-jolt-epoch-artifacts.json")
        names = ("session_vectors.json", "generated_mul_schedule.rs", "digest_vectors.json",
                 "wire-sha3.bin", "decode_digests.txt")
        rows = {a.path.name: a for a in manifest.select("cpu") if a.path.name in names}
        subset = Manifest({}, tuple(rows.values()), ())
        commands = dict.fromkeys(a.generator for a in subset.artifacts)
        with tempfile.TemporaryDirectory() as directory:
            early = bootstrap_cpu(subset, root, Path(directory), commands)
        self.assertEqual(early, [rows[name].generator for name in names[:3]])
        self.assertEqual(list(commands), [rows["decode_digests.txt"].generator])

    # keep: (a) Cached staging follows checkout contents and preserves unchanged file mtimes.
    def test_cached_checkout_refreshes_contents_and_removes_stale_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            staged = root / "build" / "source"
            staged.mkdir(parents=True)
            (root / "stable").write_bytes(b"same")
            (root / "changed").write_bytes(b"old")
            copy_checkout(root, staged, staged.parent)
            stable_mtime = (staged / "stable").stat().st_mtime_ns
            os.utime(root / "stable", (1, 1))
            (root / "changed").write_bytes(b"new")
            changed_mtime = (staged / "changed").stat().st_mtime_ns
            os.utime(root / "changed", ns=(changed_mtime, changed_mtime))
            (staged / "target").mkdir()
            copy_checkout(root, staged, staged.parent)
            self.assertEqual({path.name for path in staged.iterdir()}, {"stable", "changed"})
            self.assertEqual((staged / "stable").stat().st_mtime_ns, stable_mtime)
            self.assertEqual((staged / "changed").read_bytes(), b"new")

    # keep: (b) Target exclusion treats rsync metacharacters literally without harming siblings.
    def test_literal_target_exclusion_and_fs_containment(self):
        for target_name, sibling_name in (
            ("build[0]", None),
            ("build]", r"build\]"),
            (r"build\0", r"build\\0"),
        ):
            with self.subTest(target=target_name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                target = root / target_name
                staged = target / "scratch" / "source"
                staged.mkdir(parents=True)
                (root / "kept").write_bytes(b"ok")
                (target / "marker").write_bytes(b"skip")
                if sibling_name is not None:
                    sibling = root / sibling_name
                    sibling.mkdir()
                    (sibling / "input").write_bytes(b"keep")
                copy_checkout(root, staged, target)
                expected = {"kept"} | ({sibling_name} if sibling_name is not None else set())
                self.assertEqual({path.name for path in staged.iterdir()}, expected)
                if sibling_name is not None:
                    self.assertEqual((staged / sibling_name / "input").read_bytes(), b"keep")
                self.assertIsNotNone(_relative_on_fs(staged, staged / "nested"))
                alias = staged.parent / "SOURCE" / "nested"
                if (staged.parent / "SOURCE").exists():
                    self.assertIsNotNone(_relative_on_fs(staged, alias))

    # keep: (c) Target exclusion matches on-disk spelling on case-insensitive volumes.
    def test_case_alias_target_exclusion_uses_disk_spelling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "build"
            staged = target / "scratch" / "source"
            staged.mkdir(parents=True)
            (root / "kept").write_bytes(b"ok")
            (target / "marker").write_bytes(b"skip")
            alias_target = root / "BUILD"
            if alias_target.exists():
                self.assertEqual(_relative_on_fs(root, alias_target), "build")
                copy_checkout(root, staged, alias_target)
                self.assertEqual({path.name for path in staged.iterdir()}, {"kept"})

    # keep: (b) An unreaped group member does not abort macOS regeneration cleanup.
    @unittest.skipUnless(sys.platform == "darwin", "Darwin reports EPERM for zombie groups")
    def test_signal_group_with_only_a_zombie(self):
        pid = os.fork()
        if pid == 0:
            os.setpgid(0, 0)
            os._exit(0)
        try:
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
            self.assertFalse(_signal_group(pid, 0))
            self.assertFalse(_signal_group(pid, signal.SIGTERM))
        finally:
            os.waitpid(pid, 0)

    # keep: (d) Cancellation kills surviving process-group descendants before returning.
    def test_run_locked_kills_surviving_descendant_on_cancel(self):
        with tempfile.TemporaryDirectory() as temporary:
            pid_file = Path(temporary) / "grandchild.pid"
            script = (
                "import os, pathlib, signal, subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', "
                "\"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\"], "
                "close_fds=True)\n"
                "pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')\n"
                "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
                "time.sleep(60)\n"
            )
            prev_handler = signal.getsignal(signal.SIGUSR1)

            def _raise_cancel(_signum, _frame):
                raise SystemExit(143)

            signal.signal(signal.SIGUSR1, _raise_cancel)
            try:
                def _cancel_once_ready():
                    deadline = time.monotonic() + 5.0
                    while not pid_file.exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    os.kill(os.getpid(), signal.SIGUSR1)

                trigger = threading.Thread(target=_cancel_once_ready, daemon=True)
                trigger.start()
                with self.assertRaises(SystemExit):
                    _run_locked([sys.executable, "-c", script, str(pid_file)], grace=0.2)
                trigger.join(timeout=2.0)
            finally:
                signal.signal(signal.SIGUSR1, prev_handler)

            grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
            with self.assertRaises(ProcessLookupError):
                os.kill(grandchild_pid, 0)


if __name__ == "__main__":
    unittest.main()
