import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES_SH = ROOT / "BinaryJoltQed" / "scripts" / "fixtures" / "fixtures.sh"
PYTHON311_SH = ROOT / "BinaryJoltQed" / "scripts" / "python311.sh"
LOCKED_JOLT = ROOT / "scripts" / "locked_jolt.py"
JOLT_SOURCE = "git+https://github.com/a16z/jolt?branch=extension-points#"
REV_A = "a" * 40
REV_B = "b" * 40


def _lockfile(rev: str) -> str:
    return (
        "version = 4\n\n"
        "[[package]]\n"
        'name = "jolt-verifier"\n'
        'version = "0.1.0"\n'
        f'source = "{JOLT_SOURCE}{rev}"\n'
    )


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class FixtureWrapperTests(unittest.TestCase):
    # keep: (e) fixtures.sh enforces workspace/generator upstream Jolt pin parity before execution
    def test_jolt_pin_parity_in_check_and_write_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            fixtures_dir = repo / "BinaryJoltQed" / "scripts" / "fixtures"
            gen_dir = fixtures_dir / "generator"
            (gen_dir / "src").mkdir(parents=True)
            (repo / "crates").mkdir(parents=True)
            (repo / "scripts").mkdir(parents=True)

            shutil.copy2(LOCKED_JOLT, repo / "scripts" / "locked_jolt.py")
            shutil.copy2(PYTHON311_SH, fixtures_dir.parent / "python311.sh")
            shutil.copy2(FIXTURES_SH, fixtures_dir / "fixtures.sh")
            (repo / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
            (repo / "Cargo.lock").write_text(_lockfile(REV_A), encoding="utf-8")
            (repo / "crates" / "lib.rs").write_text("", encoding="utf-8")
            (gen_dir / "Cargo.toml").write_text(
                '[package]\nname = "bjq-fixtures"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
            (gen_dir / "Cargo.lock").write_text(_lockfile(REV_B), encoding="utf-8")
            (gen_dir / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)

            fake_bin_dir = base / "bin"
            fake_bin_dir.mkdir()
            cargo_log = base / "cargo.log"
            exec_log = base / "exec.log"
            fake_gen_bin = base / "fake-bjq-fixtures"
            _write_executable(
                fake_gen_bin,
                f"#!/usr/bin/env bash\n"
                f"printf '%s|%s\\n' \"$BJQ_FIXTURES_CHECKOUT\" \"$*\" >> '{exec_log}'\n",
            )
            _write_executable(
                fake_bin_dir / "cargo",
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"printf '%s\\n' \"$*\" >> '{cargo_log}'\n"
                "if [ -n \"${FAKE_CARGO_LOCK_CONTENT:-}\" ]; then\n"
                f"  printf '%s' \"$FAKE_CARGO_LOCK_CONTENT\" > '{gen_dir / 'Cargo.lock'}'\n"
                "fi\n"
                f"printf '{{\"reason\":\"compiler-artifact\",\"target\":{{\"name\":\"bjq-fixtures\"}},"
                f"\"executable\":\"{fake_gen_bin}\"}}\\n'\n",
            )

            env = dict(os.environ)
            env["PATH"] = f"{fake_bin_dir}{os.pathsep}{env.get('PATH', '')}"
            wrapper = str(fixtures_dir / "fixtures.sh")

            # Mismatched pin in --check mode fails before invoking Cargo or the generator.
            res = subprocess.run([wrapper, "--check"], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(REV_A, res.stderr)
            self.assertIn(REV_B, res.stderr)
            self.assertFalse(cargo_log.exists())
            self.assertFalse(exec_log.exists())

            # Mismatched pin in write mode fails after Cargo build and before executing the binary.
            res = subprocess.run([wrapper], env=env, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(REV_A, res.stderr)
            self.assertIn(REV_B, res.stderr)
            self.assertTrue(cargo_log.exists())
            self.assertFalse(exec_log.exists())

            # Write mode succeeds once Cargo aligns generator/Cargo.lock with root Cargo.lock.
            cargo_log.unlink()
            align_env = {**env, "FAKE_CARGO_LOCK_CONTENT": _lockfile(REV_A)}
            res = subprocess.run([wrapper], env=align_env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(exec_log.exists())
            self.assertIn(f"{repo.resolve()}|", exec_log.read_text(encoding="utf-8"))

            # Matching pin in --check mode builds with --locked and executes the binary with --check.
            cargo_log.unlink()
            exec_log.unlink()
            res = subprocess.run([wrapper, "--check"], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--locked", cargo_log.read_text(encoding="utf-8"))
            self.assertIn(f"{repo.resolve()}|--check", exec_log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
