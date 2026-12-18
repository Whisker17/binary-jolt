"""The deleted `unchecked-test-prover` feature is absent from all manifests and graphs.

Positive controls verify that the `cargo tree` probe still observes forwarded
`test-utils` and dev-enabled `test-programs` features.
"""

from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
TEST_UTILS = 'binary-jolt-prover feature "test-utils"'
TEST_PROGRAMS = 'binary-jolt-prover feature "test-programs"'
UNCHECKED = 'binary-jolt-prover feature "unchecked-test-prover"'
NON_TEST = "normal,build,features"


def prover_features(package: str, features: str | None, edges: str) -> str:
    """The prover's enabled features when `package` is built over `edges`."""
    command = ["cargo", "tree", "-p", package, "--edges", edges,
               "--invert", "binary-jolt-prover", "--prefix", "none"]
    if features:
        command += ["--features", features]
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                          check=True).stdout


class UncheckedProverIsolation(unittest.TestCase):
    def test_arch_check_enables_test_utils_but_not_unchecked(self):
        graph = prover_features("binary-jolt-trace", "arch-check", NON_TEST)
        self.assertIn(TEST_UTILS, graph)
        self.assertNotIn(UNCHECKED, graph)

    def test_forwarded_test_utils_does_not_imply_unchecked(self):
        graph = prover_features("binary-jolt-bench-prod", "test-utils", NON_TEST)
        self.assertIn(TEST_UTILS, graph)
        self.assertNotIn(UNCHECKED, graph)

    def test_unchecked_prover_feature_is_absent_from_manifests_and_graphs(self):
        self.assertNotIn(UNCHECKED, prover_features("binary-jolt-prover", None, NON_TEST))
        dev_graph = prover_features("binary-jolt-prover", None, "normal,dev,build,features")
        # Positive control: the probe observes dev-enabled features on the prover.
        self.assertIn(TEST_PROGRAMS, dev_graph)
        self.assertNotIn(UNCHECKED, dev_graph)
        users = [m.relative_to(ROOT).as_posix()
                 for m in sorted(ROOT.glob("crates/*/Cargo.toml"))
                 if "unchecked-test-prover" in m.read_text()]
        self.assertEqual(users, [])


if __name__ == "__main__":
    unittest.main()
