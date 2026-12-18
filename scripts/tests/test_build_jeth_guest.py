import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "build-jeth-guest.sh"
ELF = b"fixture ELF\n"


class BuildJethGuestTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=SCRIPT.parents[1])
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.checkout = self.root / "guest"
        guest = self.checkout / "crates" / "rv64-guest"
        guest.mkdir(parents=True)
        (guest / "build.sh").write_text('set -eu\ncargo "$1"\n')
        for args in (
            ["init", "--quiet", str(self.checkout)],
            # The fixture commit must not inherit the caller's signing configuration.
            ["-C", str(self.checkout), "config", "commit.gpgsign", "false"],
            ["-C", str(self.checkout), "config", "tag.gpgsign", "false"],
            ["-C", str(self.checkout), "add", "."],
            ["-C", str(self.checkout), "-c", "user.name=Test", "-c",
             "user.email=test@example.com", "commit", "--quiet", "-m", "fixture"],
            ["-C", str(self.checkout), "update-ref",
             "refs/replace/453ba68ee98c78e88f3d7b243487ac518ab3e154", "HEAD"],
        ):
            subprocess.run(["git", *args], check=True, capture_output=True)
        tools = self.root / "bin"
        tools.mkdir()
        cargo = tools / "cargo"
        cargo.write_text(
            '#!/usr/bin/env bash\nset -eu\n'
            'if [[ $1 == run ]]; then echo "{}"; exit; fi\n'
            ': > "$CARGO_MARKER"\nprintf "fixture ELF\\n" > "$1"\n'
        )
        cargo.chmod(0o755)
        self.marker = self.root / "cargo-ran"
        self.env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}",
                    "CARGO_MARKER": str(self.marker)}

    def build(self, output):
        return subprocess.run(
            ["bash", str(SCRIPT), "--worktree", str(self.checkout),
             "--expected-sha256", hashlib.sha256(ELF).hexdigest(), str(output)],
            cwd=self.root, env=self.env, capture_output=True, text=True,
        )

    def test_symlink_parent_preserves_requested_destination(self):
        (self.root / "actual" / "child").mkdir(parents=True)
        (self.root / "link").symlink_to("actual/child", target_is_directory=True)
        sentinel = self.root / "out.elf"
        sentinel.write_bytes(b"sentinel")

        result = self.build("link/../out.elf")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sentinel.read_bytes(), b"sentinel")
        self.assertEqual((self.root / "actual" / "out.elf").read_bytes(), ELF)
        self.assertEqual(list((self.root / "actual").glob(".*.build.*")), [])

    def test_cargo_template_path_is_rejected_before_build(self):
        output_dir = self.root / "{workspace-root}"
        output_dir.mkdir()

        result = self.build(output_dir / "out.elf")

        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Cargo", result.stderr)
        self.assertIn("{", result.stderr)
        self.assertIn("}", result.stderr)
        self.assertFalse(self.marker.exists())
        self.assertEqual(list(output_dir.rglob("*")), [])


if __name__ == "__main__":
    unittest.main()
