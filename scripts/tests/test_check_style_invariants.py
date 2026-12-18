import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


MODULE_PATH = Path(__file__).parents[1] / "check_style_invariants.py"
SPEC = importlib.util.spec_from_file_location("check_style_invariants", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"could not load {MODULE_PATH}")
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


def check(lines: list[str]) -> list[tuple[int, str]]:
    in_raw, in_macro = CHECKER.line_masks(lines)
    return CHECKER.check_nominal_paths("test.rs", lines, in_raw, in_macro)


def check_variant_imports(lines: list[str]) -> list[tuple[int, str]]:
    in_raw, in_macro = CHECKER.line_masks(lines)
    return CHECKER.check_enum_variant_imports("test.rs", lines, in_raw, in_macro)


def check_native_visit(lines: list[str]) -> list[tuple[int, str]]:
    return CHECKER.check_native_visit("test.rs", lines)


def check_added_nominal_import(name: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        tree = subprocess.check_output(["git", "write-tree"], cwd=root, text=True).strip()
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_text("let elf = object::File::parse(bytes)?;\n", encoding="utf-8")
        subprocess.run(["git", "add", name], cwd=root, check=True)
        return subprocess.run(
            [sys.executable, "-B", str(MODULE_PATH.resolve()), "--base-tree", tree],
            cwd=root, capture_output=True, text=True,
        )


class CheckStyleInvariantsTests(unittest.TestCase):
    # keep: (a) the PR lint exempts only the listed upstream path
    def test_pr_style_skips_only_the_listed_elf_decoder(self) -> None:
        listed = "crates/jolt-program/src/image/elf.rs"
        unlisted = "crates/binary-jolt-isa/src/elf.rs"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                 "commit", "--no-gpg-sign", "-qm", "base", "--allow-empty"], cwd=root, check=True,
            )
            for name in (listed, unlisted):
                path = root / name
                path.parent.mkdir(parents=True)
                path.write_text("let elf = object::File::parse(bytes)?;\n", encoding="utf-8")
            subprocess.run(["git", "add", listed, unlisted], cwd=root, check=True)
            run = subprocess.run(
                [sys.executable, "-B", str(MODULE_PATH.parent / "ci/check_pr_style.py"), "HEAD"],
                cwd=root, capture_output=True, text=True,
            )
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn(f"{unlisted}:1: [nominal-imports]", run.stdout)
        self.assertNotIn(listed, run.stdout)
        self.assertEqual(run.stderr, "")

    # keep: (b) the push lint accepts nominal imports restored verbatim from upstream
    def test_base_tree_accepts_upstream_verbatim_nominal_import(self) -> None:
        run = check_added_nominal_import("crates/jolt-program/src/image/elf.rs")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    # keep: (a) the push lint still checks nominal imports in unlisted Binary Jolt files
    def test_base_tree_reports_nominal_import_outside_upstream_verbatim(self) -> None:
        unlisted = "crates/binary-jolt-isa/src/elf.rs"
        run = check_added_nominal_import(unlisted)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn(f"{unlisted}:1: [nominal-imports]", run.stdout)

    # keep: (a) the CLI checks only lines added relative to the specified tree object
    def test_base_tree_checks_lines_added_since_a_raw_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            source = root / "source.rs"
            existing = "fn existing() -> std::sync::Arc<u8> { todo!() }\n"
            source.write_text(existing, encoding="utf-8")
            subprocess.run(["git", "add", "source.rs"], cwd=root, check=True)
            tree = subprocess.check_output(["git", "write-tree"], cwd=root, text=True).strip()
            source.write_text(
                existing + "fn added() -> std::sync::Arc<u8> { todo!() }\n",
                encoding="utf-8",
            )
            run = subprocess.run(
                [sys.executable, "-B", str(MODULE_PATH.resolve()), "--base-tree", tree],
                cwd=root, capture_output=True, text=True,
            )
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("source.rs:2: [nominal-imports]", run.stdout)
        self.assertNotIn("source.rs:1:", run.stdout)

    def test_recognizes_generated_file_header(self) -> None:
        self.assertTrue(
            CHECKER.is_generated_file(["// Generated by `cargo run --bin emitter`"])
        )
        self.assertFalse(CHECKER.is_generated_file(["//! Handwritten module."]))

    def test_requires_import_for_nominal_item(self) -> None:
        findings = check(["let value = std::sync::Arc::new(1);"])
        self.assertEqual(len(findings), 1)
        self.assertIn("import `std::sync::Arc`", findings[0][1])

    def test_requires_import_inside_inline_module(self) -> None:
        findings = check(
            [
                "mod tests {",
                "    let value = crate::support::BundleStore::Retained(rows);",
                "}",
            ]
        )
        self.assertEqual(len(findings), 1)
        self.assertIn("import `crate::support::BundleStore`", findings[0][1])

    def test_allows_module_alias_inside_inline_module(self) -> None:
        self.assertEqual(
            check(
                [
                    "mod tests {",
                    "    use crate::witness as prover_witness;",
                    "    let poly: prover_witness::VirtualPolynomial;",
                    "}",
                ]
            ),
            [],
        )

    def test_requires_enum_import_but_keeps_variant_qualified(self) -> None:
        findings = check(["let kind = crate::instruction::Kind::ADD;"])
        self.assertEqual(len(findings), 1)
        self.assertIn("use `Kind::ADD`", findings[0][1])
        self.assertEqual(check(["let kind = Kind::ADD;"]), [])

    def test_rejects_imported_enum_variant(self) -> None:
        findings = check_variant_imports(["use crate::instruction::Kind::ADD;"])
        self.assertEqual(len(findings), 1)
        self.assertIn("import enum `crate::instruction::Kind`", findings[0][1])
        self.assertEqual(
            check_variant_imports(["use crate::instruction::Kind;"]), []
        )

    def test_rejects_singleton_self_import(self) -> None:
        lines = ["use crate::instruction::Kind::{", "    self,", "};"]
        in_raw, in_macro = CHECKER.line_masks(lines)
        findings = CHECKER.check_nominal_imports(
            "test.rs", lines, in_raw, in_macro
        )
        self.assertEqual(len(findings), 1)
        self.assertIn("import `crate::instruction::Kind` directly", findings[0][1])

    def test_requires_import_for_pascal_case_macro(self) -> None:
        self.assertEqual(len(check(["let value = ark_ff::BigInt!(\"1\");"])), 1)
        self.assertEqual(check(["let value = ArkBigInt!(\"1\");"]), [])
        self.assertEqual(check(["tracing::info!(\"message\");"]), [])

    def test_allows_namespace_function_calls(self) -> None:
        self.assertEqual(
            check(
                [
                    "std::mem::take(&mut value);",
                    "std::alloc::alloc(layout);",
                    "ram::reconstruct_full_eval();",
                ]
            ),
            [],
        )
        self.assertEqual(check(["let take = std::mem::take;"]), [])

    def test_ignores_multiline_crate_attributes(self) -> None:
        self.assertEqual(
            check(
                [
                    "#![expect(",
                    "    clippy::module_name_repetitions,",
                    "    reason = \"generated names\"",
                    ")]",
                ]
            ),
            [],
        )

    def test_reports_imported_qualified_path_once(self) -> None:
        lines = ["use std::sync::Arc;", "let value = std::sync::Arc::new(1);"]
        in_raw, in_macro = CHECKER.line_masks(lines)
        findings = CHECKER.check_nominal_imports(
            "test.rs", lines, in_raw, in_macro
        )
        self.assertEqual(len(findings), 1)
        self.assertIn("already imported", findings[0][1])

    def test_allows_qualified_items_through_module_alias(self) -> None:
        self.assertEqual(
            check(
                [
                    "use crate::{field::Fr, witness as prover_witness};",
                    "let poly: prover_witness::VirtualPolynomial;",
                ]
            ),
            [],
        )

    def test_ignores_multiline_use_items(self) -> None:
        self.assertEqual(
            check(
                [
                    "use crate::{",
                    "    instruction::ADD,",
                    "    witness::VirtualPolynomial,",
                    "};",
                ]
            ),
            [],
        )

    def test_local_import_does_not_apply_to_file_scope(self) -> None:
        lines = [
            "fn local() {",
            "    use std::sync::Arc;",
            "}",
            "fn other() -> std::sync::Arc<u8> { todo!() }",
        ]
        in_raw, in_macro = CHECKER.line_masks(lines)
        findings = CHECKER.check_nominal_imports(
            "test.rs", lines, in_raw, in_macro
        )
        self.assertEqual(len(findings), 1)
        self.assertNotIn("already imported", findings[0][1])

    def test_char_literal_does_not_change_import_scope(self) -> None:
        lines = [
            "fn local() {",
            "    let brace = b'{';",
            "}",
            "use std::sync::Arc;",
            "fn other() -> std::sync::Arc<u8> { todo!() }",
        ]
        in_raw, in_macro = CHECKER.line_masks(lines)
        findings = CHECKER.check_nominal_imports(
            "test.rs", lines, in_raw, in_macro
        )
        self.assertEqual(len(findings), 1)
        self.assertIn("already imported", findings[0][1])

    def test_allows_associated_items_on_short_type_names(self) -> None:
        self.assertEqual(check(["let max = u64::MAX;", "let kind = Kind::ADD;"]), [])

    def test_allows_ufcs_for_disambiguation(self) -> None:
        self.assertEqual(
            check(["<D::Error as serde::de::Error>::custom(message);"]), []
        )

    def test_native_visit_rejects_primitive_and_field_containers(self) -> None:
        attr = '#[cfg_attr(feature = "allocative", allocative(visit = helper))]'
        for field in [
            "counts: Vec<Vec<u32>>,",
            "weights: Vec<F>,",
            "rows: Vec<Vec<F>>,",
            "p: [Vec<F>; TERMS],",
            "Vec<F>,",
        ]:
            findings = check_native_visit([attr, "/// doc", field])
            self.assertEqual(len(findings), 1, field)
            self.assertIn("[native-visit]", findings[0][1])
        self.assertEqual(len(check_native_visit([f"Dense({attr} Vec<F>),"])), 1)

    def test_native_visit_allows_heap_free_foreign_elements(self) -> None:
        attr = '#[cfg_attr(feature = "allocative", allocative(visit = helper))]'
        for field in [
            "openings: Vec<JoltOpeningId>,",
            "checkpoints: Vec<PrefixEval<F>>,",
            "Vec<InstructionInputRow>,",
            "tables: Vec<(K, Vec<Polynomial<T>>)>,",
        ]:
            self.assertEqual(check_native_visit([attr, field]), [], field)

    def test_static_residue_is_rejected_outside_the_integer_crate(self) -> None:
        for line in [
            "fn f(x: Residue<'static>) {}",
            "let one = Residue::<'static>::one();",
            "type R = Residue< 'static >;",
        ]:
            findings = CHECKER.check_static_residue("crates/binary-jolt-prover/src/a.rs", [line])
            self.assertEqual(len(findings), 1, line)
            self.assertIn("[static-residue]", findings[0][1])
        for line in [
            "fn f<'q>(x: Residue<'q>) {}",
            "// Residue<'static> in a comment",
            'let s = "Residue<\'static>";',
            "let s: &'static str = name;",
        ]:
            self.assertEqual(
                CHECKER.check_static_residue("crates/binary-jolt-prover/src/a.rs", [line]),
                [],
                line,
            )
        self.assertEqual(
            CHECKER.check_static_residue(
                "crates/binary-jolt-integer/tests/lease.rs", ["Residue::<'static>::one"]
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
