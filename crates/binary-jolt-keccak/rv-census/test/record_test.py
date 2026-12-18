"""Build records from `build-guest.sh` distinguish every input that can change the ELF,
and the script refuses Cargo `--config` overrides before building.

Each test copies the producer into a scratch Git repository and runs it with stub
`cargo` and `rustc` that write a fixed ELF, so two records differ only through
the inputs the producer recorded.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CENSUS = Path(__file__).resolve().parents[1]
PRODUCER = ("build-guest.sh", "record-build.py")
GUEST_FILES = ("Cargo.toml", "Cargo.lock", "rv64im-census.json")
UNRELATED = ("CARGO_", "RUSTC", "RUSTUP_", "RUSTFLAGS", "BINARY_JOLT_")

CARGO = """#!/usr/bin/env bash
[[ "$1" == -V ]] && { echo "cargo 0.0.0-stub"; exit 0; }
args=" $* "
if [[ "$args" == *" --verbose "* && "$args" == *" --quiet "* ]]; then
  echo "error: cannot set both --verbose and --quiet" >&2
  exit 101
fi
printf 'ELF fixture' > "$STUB_ELF"
echo build >> "$STUB_ELF.calls"
if [[ "$args" == *" --message-format=json-render-diagnostics "* ]]; then
  printf '{"reason":"compiler-artifact","executable":"%s","target":{"name":"guest"},"features":[]}\\n' "$STUB_ELF"
  printf '{"reason":"build-finished","success":true}\\n'
fi
"""

RUSTC = """#!/usr/bin/env bash
case "$1" in
  -V) echo "rustc 0.0.0-stub" ;;
  --print) echo "$STUB_SYSROOT" ;;
esac
"""


class BuildRecordTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = root = Path(scratch.name).resolve()
        self.repo = root / "repo"
        census = self.repo / "rv-census"
        self.guest = census / "guest"
        (self.guest / "src").mkdir(parents=True)
        for name in PRODUCER:
            shutil.copy(CENSUS / name, census / name)
        for name in GUEST_FILES:
            shutil.copy(CENSUS / "guest" / name, self.guest / name)
        (self.guest / "src" / "main.rs").write_text("fn main() {}\n")
        (self.repo / ".gitignore").write_text("target/\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "guest")

        stubs = root / "bin"
        stubs.mkdir()
        for name, body in (("cargo", CARGO), ("rustc", RUSTC)):
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        sysroot = root / "sysroot"
        std = sysroot / "lib/rustlib/src/rust/library/std"
        std.mkdir(parents=True)
        (std / "Cargo.toml").write_text("")
        self.elf = self.repo / "target" / "guest"
        self.elf.parent.mkdir()
        self.environment = {
            name: value for name, value in os.environ.items() if not name.startswith(UNRELATED)
        }
        self.environment.update(
            PATH=f"{stubs}{os.pathsep}{os.environ['PATH']}",
            HOME=str(root),
            CARGO_HOME=str(root / "cargo-home"),
            CARGO_TARGET_DIR=str(self.repo / "target"),
            STUB_ELF=str(self.elf),
            STUB_SYSROOT=str(sysroot),
        )

    def git(self, *arguments):
        subprocess.run(("git", *arguments), cwd=self.repo, check=True, capture_output=True)

    def build(self, *arguments, **environment):
        return subprocess.run(
            ("bash", str(self.repo / "rv-census" / "build-guest.sh"), *arguments),
            cwd=self.guest,
            env={**self.environment, **environment},
            capture_output=True,
            text=True,
        )

    def record(self, *arguments, **environment):
        result = self.build(*arguments, **environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(Path(f"{self.elf}.build.json").read_text())

    def write_config(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return hashlib.sha256(text.encode()).hexdigest()

    def assert_refused(self, *arguments):
        result = self.build(*arguments)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--config", result.stderr)
        self.assertFalse(self.elf.exists())
        self.assertFalse(Path(f"{self.elf}.build.json").exists())
        return result

    # keep: (b) The same Cargo invocation links the image and reports its inputs.
    def test_one_build_writes_image_and_metadata(self):
        record = self.record()
        self.assertEqual(Path(f"{self.elf}.calls").read_text().splitlines(), ["build"])
        self.assertEqual(record["elf_sha256"], hashlib.sha256(self.elf.read_bytes()).hexdigest())

    def test_release_opt_level_override_is_recorded(self):
        two = self.record(CARGO_PROFILE_RELEASE_OPT_LEVEL="2")
        three = self.record(CARGO_PROFILE_RELEASE_OPT_LEVEL="3")
        self.assertEqual(two["elf_sha256"], three["elf_sha256"])
        self.assertNotEqual(two, three)

    def test_release_debug_override_is_recorded(self):
        default = self.record()
        lines = self.record(CARGO_PROFILE_RELEASE_DEBUG="line-tables-only")
        self.assertNotEqual(default, lines)

    def test_cargo_home_config_is_recorded(self):
        config = self.root / "cargo-home" / "config.toml"
        for level in (2, 3):
            digest = self.write_config(config, f"[profile.release]\nopt-level = {level}\n")
            self.assertEqual(self.record()["cargo_config"].get(str(config)), digest)

    def test_included_cargo_config_is_recorded(self):
        config = self.root / "cargo-home" / "config.toml"
        self.write_config(config, 'include = ["../base.toml", { path = "../profile.toml" }]\n')
        base = self.write_config(self.root / "base.toml", "[build]\njobs = 1\n")
        profile = self.root / "profile.toml"
        for level in (2, 3):
            digest = self.write_config(profile, f"[profile.release]\nopt-level = {level}\n")
            recorded = self.record()["cargo_config"]
            self.assertEqual(recorded.get(str(self.root / "base.toml")), base)
            self.assertEqual(recorded.get(str(profile)), digest)

    def test_symlinked_config_includes_resolve_through_the_link(self):
        home = self.root / "cargo-home"
        dotfiles = self.root / "dotfiles"
        self.write_config(dotfiles / "config.toml", 'include = ["extra.toml"]\n')
        self.write_config(dotfiles / "extra.toml", "[profile.release]\nopt-level = 1\n")
        home.mkdir()
        (home / "config.toml").symlink_to(dotfiles / "config.toml")
        records = []
        for level in (2, 3):
            text = f"[profile.release]\nopt-level = {level}\n"
            digest = self.write_config(home / "extra.toml", text)
            records.append(self.record())
            self.assertEqual(records[-1]["cargo_config"].get(str(home / "extra.toml")), digest)
        self.assertNotEqual(records[0], records[1])

    def test_config_hides_config_toml(self):
        home = self.root / "cargo-home"
        digest = self.write_config(home / "config", "[build]\njobs = 1\n")
        self.write_config(home / "config.toml", "invalid = [\n")
        recorded = self.record()["cargo_config"]
        self.assertEqual(recorded.get(str(home / "config")), digest)
        self.assertNotIn(str(home / "config.toml"), recorded)

    def test_config_file_override_is_refused(self):
        extra = self.root / "extra.toml"
        self.write_config(extra, "[profile.release]\nopt-level = 2\n")
        for arguments in (("--config", str(extra)), (f"--config={extra}",)):
            with self.subTest(arguments=arguments):
                self.assert_refused(*arguments)

    def test_inline_config_override_is_refused_without_echoing_it(self):
        proxy = 'http.proxy="http://user:fake-password@example.com:8080"'
        for arguments in (("--config", proxy), (f"--config={proxy}",)):
            with self.subTest(arguments=arguments):
                result = self.assert_refused(*arguments)
                self.assertNotIn("fake-password", result.stdout + result.stderr)

    def test_untracked_compiled_source_is_recorded(self):
        helper = self.guest / "src" / "helper.rs"
        helper.write_text("pub fn value() -> u64 { 1 }\n")
        first = self.record()
        helper.write_text("pub fn value() -> u64 { 2 }\n")
        second = self.record()
        self.assertNotEqual(first["source"], second["source"])

    def test_verbose_build_is_recorded(self):
        record = self.record("--verbose", "--no-default-features")
        self.assertEqual(record["cargo_args"], ["--verbose", "--no-default-features"])


if __name__ == "__main__":
    unittest.main()
