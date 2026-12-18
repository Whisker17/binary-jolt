import fnmatch
from pathlib import Path, PurePosixPath
import re
import sys
import unittest

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts/ci"))

import skip_scope  # noqa: E402

# Readers under modular package directories that only separate test jobs build.
# Their string literals may name skippable crates or files because changes to
# those files cannot affect a modular job.
KNOWN_READERS = {
    "crates/binary-jolt-trace/tests/gf128/guest/src/main.rs": (
        "isolated guest workspace, built by test-gf128-guest rather than modular jobs"
    ),
    "crates/binary-jolt-trace/tests/gf128/host/guest.rs": (
        "isolated host test workspace, run by test-gf128-guest rather than modular jobs"
    ),
}
LITERAL = re.compile(r'"((?:[^"\\\n]|\\.)*)"')


def skippable_names(skip: set[str]) -> set[str]:
    return {PurePosixPath(directory).name for directory in skip}


class ModularScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = skip_scope.metadata()
        cls.skip, cls.keep = skip_scope.load(skip_scope.LIST.read_text(), "modular")
        cls.census_skip, cls.census_keep = skip_scope.load(skip_scope.LIST.read_text(), "census")

    def test_checked_in_list_matches_cargo_metadata(self) -> None:
        self.assertEqual(
            skip_scope.LIST.read_text(),
            skip_scope.render(self.meta),
            "run scripts/ci/skip_scope.py --write",
        )

    def test_packages_that_trigger_modular_jobs_are_not_skippable(self) -> None:
        for crate in ("binary-jolt-arith", "binary-jolt-isa", "binary-jolt-tracer", "binary-jolt-verifier", "binary-jolt-transcript"):
            directory = skip_scope.directories(self.meta)[crate]
            self.assertNotIn(directory, self.skip, crate)

    def classify(self, *paths: str) -> bool:
        return skip_scope.needs_scope(list(paths), "modular", self.skip, self.keep)

    def test_local_consumers_and_their_compile_time_inputs_run_the_modular_jobs(self) -> None:
        self.assertFalse(self.classify())
        self.assertTrue(self.classify("crates/binary-jolt-prover/src/lib.rs"))
        self.assertTrue(self.classify("crates/binary-jolt-pcs/Cargo.toml", "scripts/binary_jolt_planner_prefix.py"))
        self.assertTrue(self.classify("scripts/binary_jolt_keccak_check.py"))

    def test_other_paths_run_the_modular_jobs(self) -> None:
        for path in (
            "crates/binary-jolt-arith/src/lib.rs",
            "crates/binary-jolt-tracer/src/source_trace.rs",
            "crates/binary-jolt-isa/src/elf.rs",
            "crates/binary-jolt-verifier/src/lib.rs",
            "crates/binary-jolt-new/src/lib.rs",
            "Cargo.lock",
            "Cargo.toml",
            "scripts/ci/binary-jolt-deps.sh",
            ".github/workflows/rust.yml",
            "specs/INDEX.md",
        ):
            self.assertTrue(self.classify(path), path)
        self.assertTrue(self.classify("crates/binary-jolt-prover/src/lib.rs", "Cargo.lock"))

    # keep: (b) lane-only changes must run the FS obligations audit.
    def test_lane_source_changes_run_fs_obligations(self) -> None:
        self.assertTrue(self.classify("crates/binary-jolt-transcript/src/lane.rs"))

    def census(self, *paths: str) -> bool:
        return skip_scope.needs_scope(list(paths), "census", self.census_skip, self.census_keep)

    def test_census_test_depends_on_the_arith_closure_and_the_planner_scripts(self) -> None:
        for path in (
            "crates/binary-jolt-arith/tests/planner_policy.rs",
            "crates/binary-jolt-tracer/src/source_trace.rs",
            "crates/binary-jolt-isa/src/elf.rs",
            "scripts/binary_jolt_planner_prefix.py",
            "scripts/binary_jolt_prime_cap.py",
            "Cargo.lock",
            "crates/new-crate/src/lib.rs",
        ):
            self.assertTrue(self.census(path), path)
        for path in (
            "crates/binary-jolt-prover/src/lib.rs",
            "crates/binary-jolt-verifier/src/lib.rs",
            "scripts/binary_jolt_keccak_check.py",
            "scripts/binary_jolt_keccak_mixed_digests.json",
            "crates/binary-jolt-prover/benches/guests/continuations/src/lib.rs",
        ):
            self.assertFalse(self.census(path), path)
        self.assertFalse(self.census())

    def test_nested_packages_the_modular_jobs_build_are_not_skipped(self) -> None:
        nested = "crates/binary-jolt-prover/benches/guests/continuations/src/lib.rs"
        self.assertTrue(self.classify(nested))

    def test_modular_packages_do_not_name_skippable_files_in_string_literals(self) -> None:
        where = skip_scope.directories(self.meta)
        built = {where[package] for package in skip_scope.modular_packages(self.meta)}
        names = skippable_names(self.skip)
        offenders = []
        for source in REPOSITORY.rglob("*.rs"):
            relative = source.relative_to(REPOSITORY).as_posix()
            if relative.startswith((".git/", "target/")) or "/target/" in relative:
                continue
            package = max(
                (d for d in where.values() if relative.startswith(d + "/")),
                key=len,
                default=None,
            )
            if package not in built or relative in KNOWN_READERS:
                continue
            for line in source.read_text(errors="replace").splitlines():
                if line.lstrip().startswith("//"):
                    continue
                for literal in LITERAL.findall(line):
                    skippable_spec = any(
                        fnmatch.fnmatchcase(literal, pattern)
                        for pattern in skip_scope.SKIPPABLE_FILES["modular"]
                    )
                    if any(name in literal for name in names) or skippable_spec:
                        offenders.append(f"{relative}: {literal}")
        self.assertEqual(
            [],
            sorted(set(offenders)),
            "a package the modular jobs build reads a file under a skippable path; "
            "keep that path out of skippable-dirs.json or list the reader in KNOWN_READERS",
        )


if __name__ == "__main__":
    unittest.main()
