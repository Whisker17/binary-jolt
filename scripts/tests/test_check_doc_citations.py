import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import check_doc_citations as cdc


SCRIPT = Path(__file__).resolve().parents[1] / "check_doc_citations.py"
BJQ_CHECKER = Path(__file__).resolve().parents[2] / "BinaryJoltQed/scripts/citations/check_citations.py"


def load_bjq_sample():
    spec = importlib.util.spec_from_file_location("bjq_check_citations", BJQ_CHECKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ITEM_SAMPLE, module.ITEM_EXPECTED


class CheckDocCitationsTests(unittest.TestCase):
    def _make_repo(self, files: dict[str, str]) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        return root

    def _init_git_repo(self, files: dict[str, str], untracked: dict[str, str] | None = None) -> Path:
        root = self._make_repo(files)
        subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(root), "add", "--all"], check=True)
        for rel, content in (untracked or {}).items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        return root

    # keep: (c) Rust item extractor agrees with BinaryJoltQed's syn-based ITEM_EXPECTED oracle
    def test_extract_rust_items_matches_item_sample(self) -> None:
        sample, expected = load_bjq_sample()
        got = [(item.qualified_name, item.kind) for item in cdc.extract_rust_items(sample)]
        want = [(name, kind) for name, kind, _, _ in expected]
        self.assertEqual(got, want)

    # keep: (b) static mut declarations and same-file macro_rules! definitions index their declared items
    def test_extract_rust_items_handles_static_mut_and_macros(self) -> None:
        src = (
            "pub static mut COUNT: usize = 0;\n"
            "static mut INTERNAL: u8 = 1;\n"
            "macro_rules! kinds {\n"
            "    ($name:ident, $magic:literal, $($kind:ident = $id:literal),+ $(,)?) => {\n"
            "        pub enum $name { $($kind = $id),+ }\n"
            "        impl $name { pub fn inspect() {} }\n"
            "    };\n"
            "}\n"
            'kinds!(ProofKind, b"BJPF", Native = 1, Advised = 7);\n'
            "macro_rules! variants {\n"
            "    ($($variant:ident = $index:literal,)+) => {\n"
            "        pub enum Variant { $($variant = $index,)+ }\n"
            "        impl Variant { pub const fn from_index() {} }\n"
            "    };\n"
            "}\n"
            "variants! { ADD = 0, ECALL = 36, SUCCESS = 50, }\n"
        )
        got = {(item.qualified_name, item.kind) for item in cdc.extract_rust_items(src)}
        self.assertIn(("COUNT", "static"), got)
        self.assertIn(("INTERNAL", "static"), got)
        self.assertNotIn(("mut", "static"), got)
        for expected in (
            ("ProofKind", "enum"),
            ("ProofKind::Native", "variant"),
            ("ProofKind::Advised", "variant"),
            ("ProofKind::inspect", "fn"),
            ("Variant", "enum"),
            ("Variant::ECALL", "variant"),
            ("Variant::SUCCESS", "variant"),
            ("Variant::from_index", "fn"),
        ):
            self.assertIn(expected, got)

    # keep: (b) macro-generated citations follow the checked-in macro definition and reject stale renamed names
    def test_macro_generated_citations_track_renamed_macro_members(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/format.rs": (
                    "macro_rules! kinds {\n"
                    "    ($name:ident, $magic:literal, $($kind:ident = $id:literal),+ $(,)?) => {\n"
                    "        pub enum $name { $($kind = $id),+ }\n"
                    "        impl $name {\n"
                    "            pub fn write(self) {}\n"
                    "            pub fn inspect_review_probe() {}\n"
                    "            pub fn read(self) {}\n"
                    "        }\n"
                    "    };\n"
                    "}\n"
                    'kinds!(ProofKind, b"BJPF", Native = 1, Advised = 7,);\n'
                ),
                "crates/binary-jolt-arith/src/variant.rs": (
                    "macro_rules! variants {\n"
                    "    ($($variant:ident = $index:literal,)+) => {\n"
                    "        pub enum Variant { $($variant = $index,)+ }\n"
                    "        impl Variant {\n"
                    "            pub const fn from_wire_index() {}\n"
                    "        }\n"
                    "    };\n"
                    "}\n"
                    "variants! { ADD = 0, SUCCESS = 50, }\n"
                ),
                "specs/binary-jolt-macro-rename.md": (
                    "Stale: `format.rs::ProofKind::inspect` and `variant.rs::Variant::from_index`.\n"
                    "Current: `format.rs::ProofKind::inspect_review_probe` and `variant.rs::Variant::from_wire_index`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-macro-rename.md")
        self.assertEqual(len(checker.verified_symbols), 2)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(1, "symbol-citation"), (1, "symbol-citation")],
        )

    # keep: (b) child-module macro_rules! restores outer bindings on exit unless #[macro_use] extends scope
    def test_macro_textual_scope_across_child_modules(self) -> None:
        root = self._make_repo(
            {
                "crates/probe/src/probe.rs": (
                    "macro_rules! declare {\n"
                    "    () => { pub fn present() {} };\n"
                    "}\n"
                    "mod inner {\n"
                    "    macro_rules! declare {\n"
                    "        () => { pub fn absent() {} };\n"
                    "    }\n"
                    "    declare!();\n"
                    "}\n"
                    "mod later {\n"
                    "    declare!();\n"
                    "}\n"
                    "#[macro_use]\n"
                    "mod exported {\n"
                    "    macro_rules! declare {\n"
                    "        () => { pub fn after_macro_use() {} };\n"
                    "    }\n"
                    "}\n"
                    "mod after_export {\n"
                    "    declare!();\n"
                    "}\n"
                    "mod inner_attr_export {\n"
                    "    #![macro_use]\n"
                    "    macro_rules! declare {\n"
                    "        () => { pub fn after_inner_attr() {} };\n"
                    "    }\n"
                    "}\n"
                    "mod after_inner {\n"
                    "    declare!();\n"
                    "}\n"
                ),
                "specs/binary-jolt-macro-scope.md": (
                    "Valid: `probe.rs::inner::absent`, `probe.rs::later::present`, "
                    "`probe.rs::after_export::after_macro_use`, `probe.rs::after_inner::after_inner_attr`.\n"
                    "Invalid: `probe.rs::later::absent`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-macro-scope.md")
        self.assertEqual(len(checker.verified_symbols), 4)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(2, "symbol-citation")],
        )

    # keep: (b) same-file macros with ty, vis, and multi-arm recursive patterns index declared items
    def test_macro_ty_vis_and_multi_arm_declarations(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-tracer/src/transpile/base_packets/plan.rs": (
                    "pub enum NativeBasePlan<'a> { Registered(&'a [u8]) }\n"
                    "macro_rules! plan_accessors {\n"
                    "    ($($name:ident -> $ty:ty),* $(,)?) => {$(\n"
                    "        pub(in crate::transpile) fn $name(self) -> $ty { todo!() }\n"
                    "    )*};\n"
                    "}\n"
                    "impl<'a> NativeBasePlan<'a> {\n"
                    "    plan_accessors!(\n"
                    "        decoded_rows -> &'a [BytecodeRow],\n"
                    "        pc_base -> u64,\n"
                    "    );\n"
                    "}\n"
                ),
                "crates/binary-jolt-prover/src/stages/reduce/cycles/walk/device.rs": (
                    "macro_rules! register {\n"
                    "    ($vis:vis $name:ident, $kernel:ty, $relation:ident, $slot:literal) => {\n"
                    "        $vis fn $name<D: DigitWord>(_k: $kernel) {}\n"
                    "    };\n"
                    "}\n"
                    "register!(pub(crate) bytecode, BytecodeKernel, BytecodeReadCycle, 0);\n"
                    "register!(ram, RamKernel, RamRaProduct, 1);\n"
                ),
                "crates/binary-jolt-verifier/src/proof.rs": (
                    "macro_rules! values {\n"
                    "    (impl $name:ty { $($field:ident),+ $(,)? }) => {\n"
                    "        impl WireValues for $name {\n"
                    "            fn read() {}\n"
                    "        }\n"
                    "    };\n"
                    "    ($name:ident { $($field:ident),+ $(,)? }) => {\n"
                    "        pub struct $name { $(pub $field: F128),+ }\n"
                    "        values!(impl $name { $($field),+ });\n"
                    "    };\n"
                    "}\n"
                    "values!(RouterFoldValues { variant, shift });\n"
                ),
                "specs/binary-jolt-macro-frags.md": (
                    "Valid: `plan.rs::NativeBasePlan::decoded_rows`, `plan.rs::NativeBasePlan::pc_base`, "
                    "`device.rs::bytecode`, `device.rs::ram`, `proof.rs::RouterFoldValues::read`.\n"
                    "Invalid: `proof.rs::RouterFoldValues::missing`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-macro-frags.md")
        self.assertEqual(len(checker.verified_symbols), 5)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(2, "symbol-citation")],
        )

    # keep: (b) same-file macros with expr and meta fragments index declared items
    def test_macro_expr_and_meta_fragments(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/claims/router_cycle.rs": (
                    "macro_rules! configured_outputs {\n"
                    "    ($name:ident, { $($field:ident => $id:expr),+ $(,)? }, "
                    "{ $($optional:ident => $optional_id:expr),+ $(,)? }) => {\n"
                    "        impl<F: JoltField> OutputClaims<F, OpeningId> for $name<F> {\n"
                    "            fn canonical_order(&self) -> Vec<OpeningId> { vec![] }\n"
                    "        }\n"
                    "    };\n"
                    "}\n"
                    "pub struct RouterCycleVariantOutputClaims<C> { pub rs1: C }\n"
                    "configured_outputs!(RouterCycleVariantOutputClaims, {\n"
                    "    rs1 => OpeningId::virtual_polynomial(A, B)\n"
                    "}, {\n"
                    "    advice => OpeningId::virtual_polynomial(C, D),\n"
                    "});\n"
                ),
                "crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle/binary_links.rs": (
                    "macro_rules! link_member {\n"
                    "    ($(#[$doc:meta])* $name:ident, coefficients = $c:expr, "
                    "aliases = [$(($a:expr, $b:expr)),+ $(,)?], |$w:ident, $l:ident| $open:expr) => {\n"
                    "        $(#[$doc])*\n"
                    "        pub struct $name<F> { _p: F }\n"
                    "        impl<F> $name<F> {\n"
                    "            pub const COEFFICIENTS: usize = $c;\n"
                    "            pub fn draw_family(&self) {}\n"
                    "        }\n"
                    "    };\n"
                    "}\n"
                    "link_member!(\n"
                    '    #[doc = "GF link"]\n'
                    "    #[allow(dead_code)]\n"
                    "    LinkCycleGf,\n"
                    "    coefficients = 5,\n"
                    "    aliases = [(virtual_at(A, B), virtual_at(C, D)),],\n"
                    "    |word, lane| LinkCycleGfOutputClaims { a: lane.clone(), b: word.clone() }\n"
                    ");\n"
                ),
                "specs/binary-jolt-macro-expr-meta.md": (
                    "Valid: `claims/router_cycle.rs::RouterCycleVariantOutputClaims::canonical_order`, "
                    "`binary_links.rs::LinkCycleGf::draw_family`, `binary_links.rs::LinkCycleGf::COEFFICIENTS`.\n"
                    "Invalid: `binary_links.rs::LinkCycleGf::missing`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-macro-expr-meta.md")
        self.assertEqual(len(checker.verified_symbols), 3)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(2, "symbol-citation")],
        )

    # keep: (b) forwarded macro fragments stay opaque to literal arms and resolve matching fragment arms
    def test_macro_forwarded_fragments_preserve_opacity(self) -> None:
        root = self._make_repo(
            {
                "crates/probe/src/forward.rs": (
                    "macro_rules! inner {\n"
                    "    (3) => { pub fn phantom() {} };\n"
                    "    ($value:expr) => { pub fn actual() { let _ = $value; } };\n"
                    "}\n"
                    "macro_rules! outer {\n"
                    "    ($value:expr) => { inner!($value); };\n"
                    "}\n"
                    "macro_rules! only_lit {\n"
                    "    (3) => { pub fn phantom_only() {} };\n"
                    "}\n"
                    "macro_rules! forward_lit {\n"
                    "    ($value:expr) => { only_lit!($value); };\n"
                    "}\n"
                    "outer!(3);\n"
                    "forward_lit!(3);\n"
                ),
                "crates/binary-jolt-prover/src/stages/link/cycle/prepare.rs": (
                    "macro_rules! link_prepare {\n"
                    "    ($prepare:ident, $kernel:ident, $family:literal, |$r:ident| $fill:block) => {\n"
                    "        pub(crate) struct $kernel;\n"
                    "        impl ProveRounds for $kernel { fn prove_round(&mut self) {} }\n"
                    "        pub(crate) struct $prepare;\n"
                    "        impl $prepare { fn build($r: usize) $fill }\n"
                    "    };\n"
                    "}\n"
                    "macro_rules! binary_link_prepare {\n"
                    "    ($prepare:ident, $kernel:ident, $family:literal) => {\n"
                    "        link_prepare!($prepare, $kernel, $family, |r| { let _ = r; });\n"
                    "    };\n"
                    "}\n"
                    'binary_link_prepare!(LinkCycleGfPrepare, LinkGfKernel, "gf");\n'
                ),
                "specs/binary-jolt-macro-forward.md": (
                    "Valid: `forward.rs::actual`, `prepare.rs::LinkCycleGfPrepare::build`, "
                    "`prepare.rs::LinkGfKernel::prove_round`.\n"
                    "Invalid: `forward.rs::phantom`, `forward.rs::phantom_only`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-macro-forward.md")
        self.assertEqual(len(checker.verified_symbols), 3)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(2, "symbol-citation"), (2, "symbol-citation")],
        )

    # keep: (b) forwarded :expr matches :literal when literal, falls through on ranges/non-literals, and leaves uncertain earlier arms unresolved
    def test_macro_forwarded_expr_literal_and_uncertain_arms(self) -> None:
        root = self._make_repo(
            {
                "crates/probe/src/lit_forward.rs": (
                    "macro_rules! inner_lit {\n"
                    "    ($x:literal) => { pub fn actual_lit() {} };\n"
                    "    ($x:expr) => { pub fn phantom_expr() {} };\n"
                    "}\n"
                    "macro_rules! outer_lit { ($x:expr) => { inner_lit!($x); }; }\n"
                    "macro_rules! inner_nonlit {\n"
                    "    ($x:literal) => { pub fn phantom_lit() {} };\n"
                    "    ($x:expr) => { pub fn actual_expr() {} };\n"
                    "}\n"
                    "macro_rules! outer_nonlit { ($x:expr) => { inner_nonlit!($x); }; }\n"
                    "macro_rules! inner_range {\n"
                    "    ($x:literal) => { pub fn from_literal() {} };\n"
                    "    ($x:expr) => { pub fn from_expr() {} };\n"
                    "}\n"
                    "macro_rules! outer_range { ($x:expr) => { inner_range!($x); }; }\n"
                    "macro_rules! inner_attr {\n"
                    "    ($x:literal) => { pub fn attr_lit() {} };\n"
                    "    ($x:expr) => { pub fn attr_expr() {} };\n"
                    "}\n"
                    "macro_rules! outer_attr { ($x:expr) => { inner_attr!($x); }; }\n"
                    "macro_rules! inner_ty {\n"
                    "    ($x:path) => { pub fn path_arm() {} };\n"
                    "    ($x:ty) => { pub fn phantom_ty() {} };\n"
                    "}\n"
                    "macro_rules! outer_ty { ($x:ty) => { inner_ty!($x); }; }\n"
                    "outer_lit!(3);\n"
                    "outer_nonlit!(1 + 2);\n"
                    "outer_range!(1..2);\n"
                    "outer_attr!(#[allow(unused)] 3);\n"
                    "outer_ty!(u32);\n"
                ),
                "specs/binary-jolt-macro-lit.md": (
                    "Valid: `lit_forward.rs::actual_lit`, `lit_forward.rs::actual_expr`, "
                    "`lit_forward.rs::from_expr`.\n"
                    "Invalid: `lit_forward.rs::phantom_expr`, `lit_forward.rs::phantom_lit`, "
                    "`lit_forward.rs::from_literal`, `lit_forward.rs::attr_expr`, "
                    "`lit_forward.rs::phantom_ty`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-macro-lit.md")
        self.assertEqual(len(checker.verified_symbols), 3)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(2, "symbol-citation")] * 5,
        )

    # keep: (b) forwarded -$x literals, Unicode numeric suffixes, and uncertain signed captures match rustc arms
    def test_macro_signed_forwarded_args_and_unicode_numeric_suffixes(self) -> None:
        root = self._make_repo(
            {
                "crates/probe/src/signed_lit.rs": (
                    "macro_rules! pair {\n"
                    "    ($lit:ident, $expr:ident, $x:literal) => { pub fn $lit() {} };\n"
                    "    ($lit:ident, $expr:ident, $x:expr) => { pub fn $expr() {} };\n"
                    "}\n"
                    "macro_rules! fwd_neg { ($l:ident, $e:ident, $x:expr) => { pair!($l, $e, -$x); }; }\n"
                    "macro_rules! fwd_neg_add { ($l:ident, $e:ident, $x:expr) => { pair!($l, $e, -$x + 1); }; }\n"
                    "macro_rules! fwd_plain { ($l:ident, $e:ident, $x:expr) => { pair!($l, $e, $x); }; }\n"
                    "macro_rules! pick {\n"
                    "    ($x:literal) => { pub fn from_literal() {} };\n"
                    "    ($x:expr) => { pub fn from_expr() {} };\n"
                    "}\n"
                    "macro_rules! middle { ($x:expr) => { pick!($x); }; }\n"
                    "macro_rules! outer { ($x:expr) => { middle!(-$x); }; }\n"
                    "outer!(#[allow(unused)] 1);\n"
                    "fwd_neg!(neg_num_lit, neg_num_expr, 3);\n"
                    "fwd_neg!(neg_mu_lit, neg_mu_expr, 1μ);\n"
                    "fwd_neg!(neg_bool_lit, neg_bool_expr, true);\n"
                    'fwd_neg!(neg_str_lit, neg_str_expr, "hi");\n'
                    "fwd_neg_add!(neg_add_lit, neg_add_expr, 3);\n"
                    "fwd_neg!(neg_double_lit, neg_double_expr, -3);\n"
                    "fwd_neg!(neg_binop_lit, neg_binop_expr, 1 + 2);\n"
                    "fwd_neg!(neg_attr_lit, neg_attr_expr, #[allow(unused)] 3);\n"
                    "fwd_plain!(mu_dec_lit, mu_dec_expr, 1μ);\n"
                    "fwd_plain!(mu_hex_lit, mu_hex_expr, 0x1μ);\n"
                    "fwd_plain!(mu_flt_lit, mu_flt_expr, 1.5μ);\n"
                    "fwd_plain!(mu_exp_lit, mu_exp_expr, 1e2μ);\n"
                    "fwd_plain!(mu_us_lit, mu_us_expr, 1_μ);\n"
                    "fwd_plain!(mu_field_lit, mu_field_expr, 1.μ);\n"
                    "fwd_plain!(xid_dot_lit, xid_dot_expr, 1x\u00b7y);\n"
                    "fwd_plain!(xid_comb_lit, xid_comb_expr, 1x\u0301);\n"
                ),
                "specs/binary-jolt-macro-signed.md": (
                    "Valid: `signed_lit.rs::neg_num_lit`, `signed_lit.rs::neg_mu_lit`, "
                    "`signed_lit.rs::neg_bool_lit`, `signed_lit.rs::neg_str_lit`, "
                    "`signed_lit.rs::neg_add_expr`, `signed_lit.rs::mu_dec_lit`, "
                    "`signed_lit.rs::mu_hex_lit`, `signed_lit.rs::mu_flt_lit`, "
                    "`signed_lit.rs::mu_exp_lit`, `signed_lit.rs::mu_us_lit`, "
                    "`signed_lit.rs::mu_field_expr`, `signed_lit.rs::xid_dot_lit`, "
                    "`signed_lit.rs::xid_comb_lit`.\n"
                    "Invalid: `signed_lit.rs::neg_num_expr`, `signed_lit.rs::neg_mu_expr`, "
                    "`signed_lit.rs::neg_bool_expr`, `signed_lit.rs::neg_str_expr`, "
                    "`signed_lit.rs::neg_add_lit`, `signed_lit.rs::neg_double_lit`, "
                    "`signed_lit.rs::neg_double_expr`, `signed_lit.rs::neg_binop_lit`, "
                    "`signed_lit.rs::neg_binop_expr`, `signed_lit.rs::neg_attr_lit`, "
                    "`signed_lit.rs::neg_attr_expr`, `signed_lit.rs::mu_dec_expr`, "
                    "`signed_lit.rs::mu_field_lit`, `signed_lit.rs::from_expr`, "
                    "`signed_lit.rs::from_literal`, `signed_lit.rs::xid_dot_expr`, "
                    "`signed_lit.rs::xid_comb_expr`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-macro-signed.md")
        self.assertEqual(len(checker.verified_symbols), 13)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(2, "symbol-citation")] * 17,
        )

    # keep: (b) truncated raw and Unicode Rust identifiers in explicit citations are diagnosed instead of matching a prefix
    def test_truncated_rust_identifier_citations_rejected(self) -> None:
        root = self._make_repo(
            {
                "crates/probe/src/tests.rs": "pub fn r() {}\n",
                "specs/binary-jolt-ident.md": (
                    "Valid: `tests.rs::r`.\n"
                    "Bad raw: `tests.rs::r#missing`.\n"
                    "Bad unicode: `tests.rs::rμ`.\n"
                    "Bad non-ascii start: `tests.rs::μ`.\n"
                    "Bad middle dot: `tests.rs::r\u00b7missing`.\n"
                    "Bad combining mark: `tests.rs::r\u0301`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-ident.md")
        self.assertEqual(len(checker.verified_symbols), 1)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (2, "symbol-citation"),
                (3, "symbol-citation"),
                (4, "symbol-citation"),
                (5, "symbol-citation"),
                (6, "symbol-citation"),
            ],
        )

    # keep: (b) commas inside enum discriminants do not fabricate phantom variants
    def test_enum_discriminant_commas_and_generics(self) -> None:
        root = self._make_repo(
            {
                "crates/probe/src/disc.rs": (
                    "enum KindTurbo { A = tag::<u8, u16>(), B }\n"
                    "enum KindComplex { A = tag::<[u8; 2], fn(u8, u16) -> u8>(), B }\n"
                    "enum KindUfcs { A = <Foo as Bar<u8, u16>>::VAL, B }\n"
                    "enum KindArray { A = [1, 2][0], B }\n"
                    "const VALUE: usize = 1;\n"
                    "pub enum E<const N: usize = { VALUE }> { A, B }\n"
                ),
                "specs/binary-jolt-disc.md": (
                    "Valid: `disc.rs::KindTurbo::A`, `disc.rs::KindTurbo::B`, "
                    "`disc.rs::KindComplex::A`, `disc.rs::KindComplex::B`, "
                    "`disc.rs::KindUfcs::A`, `disc.rs::KindArray::A`, `disc.rs::KindArray::B`, "
                    "`disc.rs::E::A`, `disc.rs::E::B`.\n"
                    "Invalid: `disc.rs::KindTurbo::u16`, `disc.rs::KindComplex::u16`, "
                    "`disc.rs::KindUfcs::u16`, `disc.rs::KindUfcs::B`, `disc.rs::E::VALUE`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-disc.md")
        self.assertEqual(len(checker.verified_symbols), 9)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(2, "symbol-citation")] * 5,
        )

    # keep: (a) lint rejects .rs:N line citations and bare :N citations after a .rs path, respecting GFM tables
    def test_rejects_rs_line_citations_and_bare_line_refs(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "docs/design/sample.md": (
                    "See `format.rs:1` and `format.rs:1-2` and `format.rs:1–2, 3`.\n"
                    "Also `format.rs` (and `:1`) in the same block.\n\n"
                    "Unrelated ratio `:1` with no Rust file in this paragraph.\n\n"
                    "File | Note\n"
                    "--- | ---\n"
                    "`format.rs` | ok\n"
                    "ratio | `:12`\n"
                    "`format.rs` | `:99`\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/sample.md")
        rules = [(v.line, v.rule) for v in checker.violations]
        self.assertEqual(
            rules,
            [
                (1, "line-citation"),
                (1, "line-citation"),
                (1, "line-citation"),
                (2, "line-citation"),
                (10, "line-citation"),
            ],
        )

    # keep: (b) GFM tables with mixed leading pipes keep each body row independent
    def test_mixed_leading_pipe_table_rows_are_independent(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "docs/design/mixed.md": (
                    "| File | Note |\n"
                    "| --- | --- |\n"
                    "`format.rs` | ok\n"
                    "ratio | `:12`\n"
                    "`format.rs` | `:99`\n"
                    "`:7`\n"
                    "| `format.rs` | `:5` |\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/mixed.md")
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(5, "line-citation"), (7, "line-citation")],
        )

    # keep: (b) tables end before lists, prose separates from lists, and list items keep soft continuations
    def test_table_to_list_and_prose_to_list_boundaries(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "docs/design/lists.md": (
                    "| File | Note |\n"
                    "| --- | --- |\n"
                    "| none | Test |\n"
                    "- See `format.rs`\n"
                    "  and `:42`.\n\n"
                    "See `format.rs` for details:\n"
                    "- Unrelated ratio `:12`.\n"
                    "- Another item with `format.rs`.\n"
                    "- Unrelated `:99`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/lists.md")
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(5, "line-citation")],
        )

    # keep: (b) single-column GFM tables keep body rows separate and non-1 ordered lists cannot interrupt paragraphs
    def test_single_column_tables_and_ordered_list_paragraph_interruption(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/example.rs": "pub fn check() {}\n",
                "docs/design/gfm_blocks.md": (
                    "Note |\n"
                    "--- |\n"
                    "`example.rs` |\n"
                    "`:12` |\n"
                    "`example.rs` `:99` |\n\n"
                    "| Note\n"
                    "| ---\n"
                    "`example.rs`\n"
                    "`:12`\n"
                    "`example.rs` `:88`\n\n"
                    "See `example.rs`\n"
                    "2. and `:12`.\n\n"
                    "See `example.rs`\n"
                    "1. Unrelated `:12`.\n"
                    "2. Sibling `:34`.\n\n"
                    "2. Standalone `example.rs`.\n"
                    "3. Next `:56`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/gfm_blocks.md")
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (5, "line-citation"),
                (11, "line-citation"),
                (14, "line-citation"),
            ],
        )

    # keep: (b) mismatched table header/delimiter counts do not split paragraphs and indented ordered-list siblings do not join
    def test_mismatched_table_cells_and_indented_ordered_list_siblings(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/example.rs": "pub fn check() {}\n",
                "docs/design/r5_blocks.md": (
                    "Note |\n"
                    "--- |\n"
                    "`example.rs` |\n"
                    "`:12` |\n\n"
                    "See `example.rs` | note\n"
                    "--- |\n"
                    "`:12`\n\n"
                    "See `example.rs` | note\n"
                    "| --- |\n"
                    "`:34`\n\n"
                    "1. See `example.rs`\n"
                    " 2. Unrelated `:12`.\n\n"
                    "1. See `example.rs`\n"
                    "   2. Continuation `:34`.\n\n"
                    "See `example.rs`\n"
                    "2. Continuation `:56`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/r5_blocks.md")
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (8, "line-citation"),
                (12, "line-citation"),
                (18, "line-citation"),
                (21, "line-citation"),
            ],
        )

    # keep: (b) Setext underlines take precedence over GFM tables, pipe-less aligned delimiters start tables, and HTML blocks terminate tables
    def test_table_pipeless_delimiter_and_html_block_termination(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/example.rs": "pub fn check() {}\n",
                "docs/design/r6_tables.md": (
                    "| A |\n"
                    ":---\n"
                    "`example.rs`\n"
                    "`:34`\n\n"
                    "| A |\n"
                    "-\n"
                    "`example.rs`\n"
                    "`:56`\n\n"
                    "| A |\n"
                    "| - |\n"
                    "<pre>context</pre>\n"
                    "See `example.rs`\n"
                    "and `:34`.\n"
                ),
                "docs/design/01-setext-over-table.md": (
                    "| A |\n"
                    "---\n"
                    "See `example.rs`\n"
                    "and `:34`.\n"
                ),
                "docs/design/02-pipeless-aligned-table.md": (
                    "A\n"
                    ":---\n"
                    "See `example.rs`\n"
                    "and `:34`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        for doc in (
            "docs/design/r6_tables.md",
            "docs/design/01-setext-over-table.md",
            "docs/design/02-pipeless-aligned-table.md",
        ):
            checker.scan_file(doc)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/design/r6_tables.md", 9, "line-citation"),
                ("docs/design/r6_tables.md", 15, "line-citation"),
                ("docs/design/01-setext-over-table.md", 4, "line-citation"),
            ],
        )

    # keep: (b) list containers persist across internal blank lines and delimiter changes close the prior item
    def test_ordered_list_blank_line_and_delimiter_change(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/example.rs": "pub fn check() {}\n",
                "docs/design/r6_lists.md": (
                    "1. First paragraph.\n\n"
                    "   Second paragraph. See `example.rs`.\n"
                    " 2. Unrelated `:12`.\n\n"
                    "1. See `example.rs`\n"
                    "2) Unrelated `:34`.\n\n"
                    "See `example.rs`\n"
                    "2. Continuation `:56`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/r6_lists.md")
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(10, "line-citation")],
        )

    # keep: (b) home-path ignores ./home/ relative paths and allow-example-path does not suppress line-citation
    def test_home_paths_and_directive_isolation(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "docs/design/paths.md": (
                    "Bad prose: `/Users/alice/repo/crates/`.\n"
                    "Bad linux: `/home/bob/work/src/`.\n"
                    "Relative ok: `./home/example` and `../Users/demo`.\n"
                    "```bash\ncd /Users/alice/unannotated\n```\n"
                    "<!-- citation-lint: allow-example-path -->\n"
                    "```bash\ncd /home/example/repo\n```\n"
                    "Inline `/Users/example/demo` and `format.rs:12` <!-- citation-lint: allow-example-path -->\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/paths.md")
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (1, "home-path"),
                (2, "home-path"),
                (5, "home-path"),
                (11, "line-citation"),
            ],
        )

    # keep: (b) shorthand resolution uses directory hints across all crates, rejects incomplete :: and local external bypass
    def test_validates_explicit_symbol_citations_and_edge_cases(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/config.rs": (
                    "pub struct Config;\nimpl Config { pub fn mask(&self) -> u8 { 0 } }\n"
                ),
                "crates/binary-jolt-arith/src/decode.rs": "pub enum Source { Rs1Value }\n",
                "crates/binary-jolt-isa/src/decode.rs": "pub fn decode_instruction() {}\n",
                "crates/binary-jolt-verifier/src/a/cut.rs": "pub fn alpha() {}\n",
                "crates/binary-jolt-prover/src/b/cut.rs": "pub fn beta() {}\n",
                "crates/jolt-transcript/src/pow.rs": "pub fn phase_bits() {}\n",
                "specs/binary-jolt-demo.md": (
                    "Good: `arith/config.rs::Config::mask` and `../crates/binary-jolt-arith/src/config.rs::mask`.\n\n"
                    "Anchored: under `crates/binary-jolt-prover/src/b/`, `cut.rs::beta`.\n\n"
                    "Dir hint overrides default order: under `crates/binary-jolt-isa/src/`, `decode.rs::decode_instruction`.\n\n"
                    "Explicit external prefix: `spongefish/src/duplex_sponge.rs::absorb`.\n\n"
                    "Explicit external directive: `duplex_sponge.rs::squeeze`. <!-- citation-lint: allow-external -->\n\n"
                    "Prose spongefish must not exempt local path: `crates/jolt-transcript/src/missing-local.rs::phase_bits`.\n\n"
                    "Prose spongefish must not exempt unprefixed missing path: `missing-local.rs::phase_bits`.\n\n"
                    "Broken item: `arith/config.rs::missing_fn`.\n\n"
                    "Incomplete item: `arith/config.rs::`.\n\n"
                    "Ambiguous file: `cut.rs::nonexistent`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("specs/binary-jolt-demo.md")
        self.assertEqual(len(checker.verified_symbols), 4)
        self.assertEqual(len(checker.external_symbols), 2)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (11, "symbol-citation"),
                (13, "symbol-citation"),
                (15, "symbol-citation"),
                (17, "symbol-citation"),
                (19, "symbol-citation"),
            ],
        )

    # keep: (c) a commit-pinned citation needs git history: the book rejects it and specs list it as not checked
    def test_commit_pinned_citations_are_not_resolved(self) -> None:
        rust = "crates/probe/src/shard.rs"
        cited = f"`{rust}::retired` at `0123abcd`\n\n`{rust}::retired`\n"
        book, spec = "docs/book/src/probe.md", "specs/binary-jolt-probe.md"
        root = self._make_repo({rust: "fn retired() {}\n", book: cited, spec: cited})
        checker = cdc.DocCitationChecker(root)
        checker.scan_file(book)
        checker.scan_file(spec)
        self.assertEqual(len(checker.verified_symbols), 2)
        self.assertEqual([(v.file, v.line, v.rule) for v in checker.violations], [(book, 1, "symbol-citation")])
        self.assertEqual(len(checker.external_symbols), 1)

    # keep: (b) fenced blocks check explicit symbol citations unless annotated with ignore-fenced or allow-example
    def test_fenced_block_symbol_policy(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "docs/design/fenced.md": (
                    "```text\n"
                    "format.rs::read_epoch\n"
                    "format.rs::typo\n"
                    "format.rs::\n"
                    "```\n\n"
                    "<!-- citation-lint: ignore-fenced -->\n"
                    "```text\n"
                    "format.rs::typo\n"
                    "format.rs:12\n"
                    "```\n\n"
                    "<!-- citation-lint: allow-example -->\n"
                    "```text\n"
                    "format.rs::typo\n"
                    "```\n\n"
                    "<!-- citation-lint: ignore-fenced -->\n"
                    "<!-- Other note -->\n"
                    "```text\n"
                    "format.rs::typo\n"
                    "```\n\n"
                    "<!-- citation-lint: ignore-fenced -->\n\n"
                    "```text\n"
                    "format.rs::typo\n"
                    "format.rs:12\n"
                    "```\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/fenced.md")
        self.assertEqual(len(checker.verified_symbols), 1)
        self.assertEqual(
            sorted((v.line, v.rule) for v in checker.violations),
            [
                (3, "symbol-citation"),
                (4, "symbol-citation"),
                (21, "symbol-citation"),
                (27, "symbol-citation"),
                (28, "line-citation"),
            ],
        )

    # keep: (b) docs/book paired citations enforce both the named file and the exact declaration kind
    def test_book_contract_checks_paths_paired_file_and_kind(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/verifier/entry.rs": (
                    "pub struct VerifyRequest;\n"
                    "impl VerifyRequest { pub fn run_decoded() {} }\n"
                ),
                "crates/binary-jolt-verifier/src/grinding.rs": "pub fn phase_bits() {}\n",
                "docs/book/src/00-scope.md": (
                    "`verifier/entry.rs` defines `fn run_decoded`.\n\n"
                    "`fn phase_bits` (`grinding.rs`) is valid.\n\n"
                    "`verifier/entry.rs` defines `fn phase_bits`.\n\n"
                    "`verifier/entry.rs` defines `struct run_decoded`.\n\n"
                    "`missing/file.rs` defines `fn phase_bits`.\n\n"
                    "`fn phase_bits` in\n"
                    "`verifier/entry.rs`.\n\n"
                    "`fn phase_bits` is defined in `verifier/entry.rs`.\n\n"
                    "`fn phase_bits` is defined in\n"
                    "`grinding.rs`.\n\n"
                    "`fn phase_bits` is defined in\n"
                    "[`verifier/entry.rs`](../../../crates/binary-jolt-verifier/src/verifier/entry.rs).\n\n"
                    "`fn phase_bits` is defined in\n"
                    "[`grinding.rs`](../../../crates/binary-jolt-verifier/src/grinding.rs).\n\n"
                    "[`verifier/entry.rs`](../../../crates/binary-jolt-verifier/src/verifier/entry.rs) defines `fn phase_bits`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/book/src/00-scope.md")
        self.assertEqual(len(checker.verified_symbols), 4)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (5, "book-symbol"),
                (7, "book-symbol"),
                (9, "book-path"),
                (9, "book-symbol"),
                (11, "book-symbol"),
                (14, "book-symbol"),
                (19, "book-symbol"),
                (25, "book-symbol"),
            ],
        )

    # keep: (b) linked book citations resolve and check the linked destination file, never another same-basename file
    def test_book_linked_rs_citations_check_exact_link_target(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/decode.rs": "pub enum Source { Rs1Value }\n",
                "crates/binary-jolt-isa/src/decode.rs": "pub fn decode_instruction() {}\n",
                "docs/book/src/00-scope.md": (
                    "[`decode.rs`](../../../crates/binary-jolt-arith/src/decode.rs) defines `fn decode_instruction`.\n\n"
                    "`fn decode_instruction` is defined in [`decode.rs`](../../../crates/binary-jolt-arith/src/decode.rs).\n\n"
                    "[`decode.rs`](../../../crates/binary-jolt-isa/src/decode.rs) defines `fn decode_instruction`.\n\n"
                    "[`decode.rs`](../../../crates/binary-jolt-arith/src/missing.rs) defines `fn decode_instruction`.\n\n"
                    "[`decode.rs`](../../../../crates/binary-jolt-isa/src/decode.rs) defines `fn decode_instruction`.\n\n"
                    "[decode.rs](../../../crates/binary-jolt-arith/src/decode.rs) defines `fn decode_instruction`.\n\n"
                    "[`decode.rs`][arith-dec] defines `fn decode_instruction`.\n\n"
                    "[arith-dec]: ../../../crates/binary-jolt-arith/src/decode.rs\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/book/src/00-scope.md")
        self.assertEqual(len(checker.verified_symbols), 1)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (1, "book-symbol"),
                (3, "book-symbol"),
                (7, "book-path"),
                (7, "book-symbol"),
                (9, "book-path"),
                (9, "book-symbol"),
                (11, "book-symbol"),
                (13, "book-symbol"),
            ],
        )

    # keep: (b) shortcut reference links resolve wrapped definitions to exact targets and ignore non-definition decoys
    def test_book_shortcut_reference_links_check_exact_target(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/decode.rs": "pub enum Source { Rs1Value }\n",
                "crates/binary-jolt-arith/src/layout.rs": "pub struct Layout;\n",
                "crates/binary-jolt-isa/src/decode.rs": "pub fn decode_instruction() {}\n",
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n",
                "docs/book/src/00-scope.md": (
                    "[`decode.rs`] defines `fn decode_instruction`.\n\n"
                    "[`decode.rs`] defines `enum Source`.\n\n"
                    "[decode.rs] defines `fn decode_instruction`.\n\n"
                    "[`fn decode_instruction`]\n\n"
                    "[`decode.rs`]: ../../../crates/binary-jolt-arith/src/decode.rs\n"
                    "[decode.rs]: ../../../crates/binary-jolt-arith/src/decode.rs\n"
                    "[`fn decode_instruction`]: ../../../crates/binary-jolt-arith/src/decode.rs\n"
                ),
                "docs/book/src/01-missing.md": (
                    "[`decode.rs`] defines `fn decode_instruction`.\n\n"
                    "[`decode.rs`]: ../../../crates/binary-jolt-arith/src/missing.rs\n"
                ),
                "docs/book/src/02-wrapped.md": (
                    "[`fn round_pow_bits`]\n\n"
                    "<!--\n"
                    "[`fn round_pow_bits`]: ../../../crates/jolt-sumcheck/src/pow.rs\n"
                    "-->\n\n"
                    "[`fn round_pow_bits`]:\n"
                    "  ../../../crates/binary-jolt-arith/src/layout.rs\n"
                ),
                "docs/book/src/03-decoys.md": (
                    "[`fn round_pow_bits`]\n\n"
                    "<!--\n"
                    "[`fn round_pow_bits`]: ../../../crates/binary-jolt-arith/src/layout.rs\n"
                    "-->\n\n"
                    "Intro text\n"
                    "[`fn round_pow_bits`]: ../../../crates/binary-jolt-arith/src/missing.rs\n"
                ),
                "docs/book/src/04-decoy-override.md": (
                    "[`fn round_pow_bits`]\n\n"
                    "Intro text\n"
                    "[`fn round_pow_bits`]: ../../../crates/binary-jolt-arith/src/layout.rs\n\n"
                    "[`fn round_pow_bits`]: ../../../crates/jolt-sumcheck/src/pow.rs\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        for doc in (
            "docs/book/src/00-scope.md",
            "docs/book/src/01-missing.md",
            "docs/book/src/02-wrapped.md",
            "docs/book/src/03-decoys.md",
            "docs/book/src/04-decoy-override.md",
        ):
            checker.scan_file(doc)
        self.assertEqual(len(checker.verified_symbols), 5)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/book/src/00-scope.md", 1, "book-symbol"),
                ("docs/book/src/00-scope.md", 5, "book-symbol"),
                ("docs/book/src/00-scope.md", 7, "book-symbol"),
                ("docs/book/src/01-missing.md", 1, "book-path"),
                ("docs/book/src/01-missing.md", 1, "book-symbol"),
                ("docs/book/src/02-wrapped.md", 1, "book-symbol"),
            ],
        )

    # keep: (b) lazy blockquote continuations cannot define references and destinations decode character references
    def test_blockquote_lazy_continuation_and_destination_entity_decoding(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub struct Layout;\n",
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n",
                "docs/book/src/01-lazy-quote.md": (
                    "[`fn round_pow_bits`]\n\n"
                    "> Intro text\n"
                    "[`fn round_pow_bits`]: ../../../crates/jolt-sumcheck/src/pow.rs\n\n"
                    "[`fn round_pow_bits`]: ../../../crates/binary-jolt-arith/src/layout.rs\n"
                ),
                "docs/book/src/02-quote-start-def.md": (
                    "[`fn round_pow_bits`]\n\n"
                    "> [`fn round_pow_bits`]: ../../../crates/jolt-sumcheck/src/pow.rs\n"
                    ">\n"
                    "> Trailing prose.\n"
                ),
                "docs/book/src/03-entity-dest.md": (
                    "[`fn round_pow_bits`]\n\n"
                    "[`fn round_pow_bits`]: ../../../crates/binary-jolt-arith/src/layout&#46;rs\n"
                ),
                "docs/book/src/04-inline-entity-and-escape.md": (
                    "[`fn round_pow_bits`](../../../crates/binary-jolt-arith/src/layout&#x2e;rs)\n\n"
                    "[`fn round_pow_bits`](../../../crates/binary-jolt-arith/src/layout\\.rs)\n\n"
                    "[`fn round_pow_bits`](../../../crates/jolt-sumcheck/src/pow&#46;rs)\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        for doc in (
            "docs/book/src/01-lazy-quote.md",
            "docs/book/src/02-quote-start-def.md",
            "docs/book/src/03-entity-dest.md",
            "docs/book/src/04-inline-entity-and-escape.md",
        ):
            checker.scan_file(doc)
        self.assertEqual(len(checker.verified_symbols), 2)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/book/src/01-lazy-quote.md", 1, "book-symbol"),
                ("docs/book/src/01-lazy-quote.md", 4, "book-symbol"),
                ("docs/book/src/03-entity-dest.md", 1, "book-symbol"),
                ("docs/book/src/04-inline-entity-and-escape.md", 1, "book-symbol"),
                ("docs/book/src/04-inline-entity-and-escape.md", 3, "book-symbol"),
            ],
        )
        for violation in checker.violations:
            self.assertIn("crates/binary-jolt-arith/src/layout.rs", violation.message)

    # keep: (b) container-stripped paragraphs and soft breaks in inline/reference links preserve exact-file book-symbol checks
    def test_book_soft_breaks_and_blockquote_stripped_paragraphs(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub struct Layout;\n",
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n",
                "docs/book/src/probe.md": (
                    "> `fn round_pow_bits`\n"
                    "> in [layout.rs](../../../crates/binary-jolt-arith/src/layout.rs).\n\n"
                    "[`fn round_pow_bits`](\n"
                    "  ../../../crates/binary-jolt-arith/src/layout.rs\n"
                    ")\n\n"
                    "[`fn round_pow_bits`][target\n"
                    "label]\n\n"
                    "[target label]: ../../../crates/binary-jolt-arith/src/layout.rs\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/book/src/probe.md")
        self.assertEqual(len(checker.verified_symbols), 0)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/book/src/probe.md", 1, "book-symbol"),
                ("docs/book/src/probe.md", 4, "book-symbol"),
                ("docs/book/src/probe.md", 8, "book-symbol"),
            ],
        )
        for violation in checker.violations:
            self.assertIn("crates/binary-jolt-arith/src/layout.rs", violation.message)

    # keep: (b) inline links with parentheses inside quoted titles preserve exact-file book-symbol validation
    def test_book_quoted_link_titles_with_parens_keep_exact_target(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub struct Layout;\n",
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n",
                "docs/book/src/probe.md": (
                    "[`fn round_pow_bits`](\n"
                    "  ../../../crates/binary-jolt-arith/src/layout.rs\n"
                    '  "layout (legacy"\n'
                    ")\n\n"
                    '[`fn round_pow_bits`](../../../crates/binary-jolt-arith/src/layout.rs "layout (legacy")\n\n'
                    "`fn round_pow_bits` in [layout.rs](../../../crates/binary-jolt-arith/src/layout.rs 'layout ) legacy').\n\n"
                    "[`fn round_pow_bits`](\n"
                    "  ../../../crates/jolt-sumcheck/src/pow.rs\n"
                    '  "pow (active"\n'
                    ")\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/book/src/probe.md")
        self.assertEqual(len(checker.verified_symbols), 1)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/book/src/probe.md", 1, "book-symbol"),
                ("docs/book/src/probe.md", 6, "book-symbol"),
                ("docs/book/src/probe.md", 8, "book-symbol"),
            ],
        )
        for violation in checker.violations:
            self.assertIn("crates/binary-jolt-arith/src/layout.rs", violation.message)

    # keep: (b) balanced nested brackets stay paired and escaped opening brackets stay standalone code spans
    def test_book_nested_brackets_and_escaped_link_wrappers(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub fn balanced_widths() {}\n",
                "crates/binary-jolt-verifier/src/transcript/session.rs": "pub struct Session;\n",
                "docs/book/src/probe.md": (
                    "`fn balanced_widths` in [session [legacy]](../../../crates/binary-jolt-verifier/src/transcript/session.rs).\n\n"
                    "\\[`fn balanced_widths`](../../../crates/binary-jolt-verifier/src/transcript/session.rs).\n\n"
                    "\\\\[`fn balanced_widths`](../../../crates/binary-jolt-verifier/src/transcript/session.rs).\n\n"
                    "\\[`fn nonexistent`](../../../crates/binary-jolt-verifier/src/transcript/session.rs).\n\n"
                    "`fn balanced_widths` in [session [legacy]][sess].\n\n"
                    "[outer [`fn balanced_widths`](../../../crates/binary-jolt-verifier/src/transcript/session.rs)](../../../crates/binary-jolt-arith/src/layout.rs).\n\n"
                    "[sess]: ../../../crates/binary-jolt-verifier/src/transcript/session.rs\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/book/src/probe.md")
        self.assertEqual(len(checker.verified_symbols), 1)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [
                (1, "book-symbol"),
                (5, "book-symbol"),
                (7, "book-symbol"),
                (9, "book-symbol"),
                (11, "book-symbol"),
            ],
        )
        self.assertIn("session.rs", checker.violations[0].message)
        self.assertIn("session.rs", checker.violations[1].message)
        self.assertIn("in the repository", checker.violations[2].message)
        self.assertIn("session.rs", checker.violations[3].message)
        self.assertIn("session.rs", checker.violations[4].message)

    # keep: (b) formatted and non-verbatim link labels bind code citations to their containing link destination
    def test_book_formatted_link_labels_bind_containing_target(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub fn balanced_widths() {}\n",
                "crates/binary-jolt-verifier/src/transcript/session.rs": "pub struct Session;\n",
                "docs/book/src/probe.md": (
                    "[**`fn balanced_widths`**](../../../crates/binary-jolt-verifier/src/transcript/session.rs).\n\n"
                    "[see `fn balanced_widths`](../../../crates/binary-jolt-verifier/src/transcript/session.rs).\n\n"
                    "[**`fn balanced_widths`**][sess].\n\n"
                    "[**`fn balanced_widths`**](../../../crates/binary-jolt-arith/src/layout.rs).\n\n"
                    "[sess]: ../../../crates/binary-jolt-verifier/src/transcript/session.rs\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/book/src/probe.md")
        self.assertEqual(len(checker.verified_symbols), 1)
        self.assertEqual(
            [(v.line, v.rule) for v in checker.violations],
            [(1, "book-symbol"), (3, "book-symbol"), (5, "book-symbol")],
        )
        for violation in checker.violations:
            self.assertIn("crates/binary-jolt-verifier/src/transcript/session.rs", violation.message)

    # keep: (b) unmatched escaped backtick openers skip code spans in linear time without losing code-span boundaries
    def test_iter_md_links_unmatched_backtick_runs_stay_linear(self) -> None:
        self.assertEqual(cdc._iter_md_links(r"\```a`` [ok](a.rs)", {})[0].dest, "a.rs")
        self.assertEqual(cdc._iter_md_links("`[in_code](a.rs)` [ok](b.rs)", {})[0].dest, "b.rs")

        def measure_steps(n: int) -> tuple[list[cdc._MdLink], int]:
            sample = "`a` " * n + "[text] " + r"\``x" * n
            steps = 0

            def tracer(frame, event, arg):
                nonlocal steps
                if event == "line":
                    steps += 1
                return tracer

            prev = sys.gettrace()
            sys.settrace(tracer)
            try:
                res = cdc._iter_md_links(sample, {})
            finally:
                sys.settrace(prev)
            return res, steps

        res_small, steps_small = measure_steps(2000)
        res_large, steps_large = measure_steps(8000)
        self.assertEqual(res_small, [])
        self.assertEqual(res_large, [])
        self.assertLessEqual(steps_large, steps_small * 5)

    # keep: (b) 4-space indented headers and cmark-gfm escaped pipes do not start tables that hide bare line citations
    def test_table_indented_headers_and_escaped_pipes(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/example.rs": "pub fn check() {}\n",
                "docs/design/01-indented-header.md": (
                    "    Sample\n"
                    ":---\n"
                    "See `example.rs`\n"
                    "and `:34`.\n\n"
                    "   Sample\n"
                    ":---\n"
                    "See `example.rs`\n"
                    "and `:56`.\n"
                ),
                "docs/design/02-escaped-pipe-header.md": (
                    "A \\\\| B\n"
                    "|---|---|\n"
                    "See `example.rs`\n"
                    "and `:34`.\n\n"
                    "A \\| B\n"
                    "|---|---|\n"
                    "See `example.rs`\n"
                    "and `:56`.\n\n"
                    "A | B\n"
                    "|---|---|\n"
                    "See `example.rs`\n"
                    "and `:78`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        checker.scan_file("docs/design/01-indented-header.md")
        checker.scan_file("docs/design/02-escaped-pipe-header.md")
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/design/01-indented-header.md", 4, "line-citation"),
                ("docs/design/02-escaped-pipe-header.md", 4, "line-citation"),
                ("docs/design/02-escaped-pipe-header.md", 9, "line-citation"),
            ],
        )

    # keep: (b) consecutive reference definitions parse in one pass with inline, next-line, and rejected titles
    def test_consecutive_link_ref_defs_with_titles(self) -> None:
        text = (
            '[a]: foo/a.rs "inline"\n'
            "[b]:\n"
            "  foo/b.rs\n"
            "  'next-line'\n"
            "[c]: foo/c.rs\n"
            '"not a title" trailing prose\n'
        )
        parsed = cdc._parse_markdown(text)
        self.assertEqual(parsed.link_defs, {"a": "foo/a.rs", "b": "foo/b.rs", "c": "foo/c.rs"})
        self.assertEqual(len(parsed.blocks), 1)
        self.assertEqual(parsed.blocks[0].text, '"not a title" trailing prose')

    # keep: (b) pinned a16z/jolt provider links validate locked revisions offline and verify files and symbols when cached
    def test_pinned_provider_links_offline_and_cached(self) -> None:
        rev = "6be48a7191d3026bedd33f4b4bbdb87ed0da8ef6"
        other_rev = "1111111111111111111111111111111111111111"
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub struct Layout;\npub fn balanced_widths() {}\n",
                "docs/book/src/07-soundness.md": (
                    f"[`crates/jolt-sumcheck/src/pow.rs`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L1-L2) `fn round_pow_bits`\n\n"
                    f"[`crates/jolt-sumcheck/src/pow.rs`](https://github.com/a16z/jolt/blob/{other_rev}/crates/jolt-sumcheck/src/pow.rs#L1-L2) `fn round_pow_bits`\n\n"
                    f"[`crates/jolt-sumcheck/src/other.rs`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L1-L2)\n\n"
                    f"[`crates/jolt-sumcheck/src/pow.rs`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L1-L2) `fn missing_fn`\n\n"
                    "[`fn balanced_widths`](https://github.com/a16z/jolt/blob/extension-points/crates/jolt-sumcheck/src/pow.rs#L32-L38)\n\n"
                    f"[`fn balanced_widths`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#Lbad)\n"
                ),
                "specs/binary-jolt-provider.md": (
                    f"[`round_pow_bits`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L1-L2)\n"
                    f"[`bad`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L1-L99)\n"
                    f"[`bad_frag`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#Lbad)\n"
                ),
            }
        )
        offline = cdc.DocCitationChecker(root, provider_revision=rev)
        offline.scan_file("docs/book/src/07-soundness.md")
        offline.scan_file("specs/binary-jolt-provider.md")
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in offline.violations],
            [
                ("docs/book/src/07-soundness.md", 3, "book-path"),
                ("docs/book/src/07-soundness.md", 3, "book-symbol"),
                ("docs/book/src/07-soundness.md", 5, "book-path"),
                ("docs/book/src/07-soundness.md", 9, "book-path"),
                ("docs/book/src/07-soundness.md", 9, "book-symbol"),
                ("docs/book/src/07-soundness.md", 11, "book-path"),
                ("docs/book/src/07-soundness.md", 11, "book-symbol"),
                ("specs/binary-jolt-provider.md", 3, "symbol-citation"),
            ],
        )
        self.assertEqual(len(offline.verified_symbols), 0)
        self.assertEqual(len(offline.external_symbols), 2)

        provider = self._make_repo(
            {
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n// line 2\n",
            }
        )
        cached = cdc.DocCitationChecker(root, provider_revision=rev, provider_root=provider)
        cached.scan_file("docs/book/src/07-soundness.md")
        cached.scan_file("specs/binary-jolt-provider.md")
        self.assertEqual(len(cached.verified_symbols), 1)
        self.assertEqual(len(cached.external_symbols), 0)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in cached.violations],
            [
                ("docs/book/src/07-soundness.md", 3, "book-path"),
                ("docs/book/src/07-soundness.md", 3, "book-symbol"),
                ("docs/book/src/07-soundness.md", 5, "book-path"),
                ("docs/book/src/07-soundness.md", 7, "book-symbol"),
                ("docs/book/src/07-soundness.md", 9, "book-path"),
                ("docs/book/src/07-soundness.md", 9, "book-symbol"),
                ("docs/book/src/07-soundness.md", 11, "book-path"),
                ("docs/book/src/07-soundness.md", 11, "book-symbol"),
                ("specs/binary-jolt-provider.md", 2, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 3, "symbol-citation"),
            ],
        )

    # keep: (b) encoded, :443, and dot-segment provider URLs stay bound to provider validation and oversized #L anchors fail without ValueError
    def test_encoded_provider_links_and_oversized_line_anchors(self) -> None:
        rev = "6be48a7191d3026bedd33f4b4bbdb87ed0da8ef6"
        huge = "9" * 4500
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub fn balanced_widths() {}\n",
                "docs/book/src/07-soundness.md": (
                    f"[`fn balanced_widths`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow%2Ers)\n\n"
                    f"[`fn balanced_widths`](https&#58;//github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n\n"
                    f"[`fn balanced_widths`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L{huge})\n\n"
                    f"[`fn balanced_widths`](https://github.com:443/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n\n"
                    f"[`fn balanced_widths`](https://github.com/a16z/./jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n"
                ),
                "specs/binary-jolt-provider.md": (
                    f"[`bad_entity`](https&#58;//github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#Lbad)\n"
                    f"[`bad_pct`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow%2Ers#L1-L2)\n"
                    f"[`bad_huge`](https://github.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L{huge})\n"
                    f"[`bad_port`](https://github.com:443/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L1-L2)\n"
                    f"[`bad_dot`](https://github.com/a16z/./jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs#L1-L2)\n"
                ),
            }
        )
        offline = cdc.DocCitationChecker(root, provider_revision=rev)
        offline.scan_file("docs/book/src/07-soundness.md")
        offline.scan_file("specs/binary-jolt-provider.md")
        self.assertEqual(len(offline.verified_symbols), 0)
        self.assertEqual(len(offline.external_symbols), 1)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in offline.violations],
            [
                ("docs/book/src/07-soundness.md", 1, "book-path"),
                ("docs/book/src/07-soundness.md", 1, "book-symbol"),
                ("docs/book/src/07-soundness.md", 5, "book-path"),
                ("docs/book/src/07-soundness.md", 5, "book-symbol"),
                ("docs/book/src/07-soundness.md", 7, "book-path"),
                ("docs/book/src/07-soundness.md", 7, "book-symbol"),
                ("docs/book/src/07-soundness.md", 9, "book-path"),
                ("docs/book/src/07-soundness.md", 9, "book-symbol"),
                ("specs/binary-jolt-provider.md", 1, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 2, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 3, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 4, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 5, "symbol-citation"),
            ],
        )

        provider = self._make_repo(
            {
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n// line 2\n",
            }
        )
        cached = cdc.DocCitationChecker(root, provider_revision=rev, provider_root=provider)
        cached.scan_file("docs/book/src/07-soundness.md")
        cached.scan_file("specs/binary-jolt-provider.md")
        self.assertEqual(len(cached.verified_symbols), 0)
        self.assertEqual(len(cached.external_symbols), 0)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in cached.violations],
            [
                ("docs/book/src/07-soundness.md", 1, "book-path"),
                ("docs/book/src/07-soundness.md", 1, "book-symbol"),
                ("docs/book/src/07-soundness.md", 3, "book-symbol"),
                ("docs/book/src/07-soundness.md", 5, "book-path"),
                ("docs/book/src/07-soundness.md", 5, "book-symbol"),
                ("docs/book/src/07-soundness.md", 7, "book-path"),
                ("docs/book/src/07-soundness.md", 7, "book-symbol"),
                ("docs/book/src/07-soundness.md", 9, "book-path"),
                ("docs/book/src/07-soundness.md", 9, "book-symbol"),
                ("specs/binary-jolt-provider.md", 1, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 2, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 3, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 4, "symbol-citation"),
                ("specs/binary-jolt-provider.md", 5, "symbol-citation"),
            ],
        )

    # keep: (b) malformed URLs do not abort scanning; unrelated ones are ignored and provider-shaped ones report diagnostics
    def test_malformed_urls_do_not_abort_scan(self) -> None:
        rev = "6be48a7191d3026bedd33f4b4bbdb87ed0da8ef6"
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub fn balanced_widths() {}\n",
                "docs/book/src/07-soundness.md": (
                    "[guide](https://[::1/guide)\n\n"
                    "[unused]: https://[::1/guide\n\n"
                    f"[`fn balanced_widths`](https://github.com:[443/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n\n"
                    "`layout.rs::missing_fn`\n"
                ),
                "specs/binary-jolt-malformed.md": (
                    "[guide](https://[::1/guide)\n\n"
                    "[unused]: https://[::1/guide\n\n"
                    f"[`bad_ipv6`](https://github.com:[443/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n"
                    f"[`bad_port`](https://github.com:bad/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n\n"
                    "`layout.rs::missing_fn`\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root, provider_revision=rev)
        checker.scan_file("docs/book/src/07-soundness.md")
        checker.scan_file("specs/binary-jolt-malformed.md")
        self.assertEqual(len(checker.verified_symbols), 0)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/book/src/07-soundness.md", 5, "book-path"),
                ("docs/book/src/07-soundness.md", 5, "book-symbol"),
                ("docs/book/src/07-soundness.md", 7, "symbol-citation"),
                ("specs/binary-jolt-malformed.md", 5, "symbol-citation"),
                ("specs/binary-jolt-malformed.md", 6, "symbol-citation"),
                ("specs/binary-jolt-malformed.md", 8, "symbol-citation"),
            ],
        )

    # keep: (b) percent-encoded and IDNA-normalized GitHub hostnames stay classified as non-canonical provider links in cached and offline scans
    def test_percent_encoded_provider_host_stays_bound(self) -> None:
        rev = "6be48a7191d3026bedd33f4b4bbdb87ed0da8ef6"
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub fn balanced_widths() {}\n",
                "docs/book/src/07-soundness.md": (
                    f"[`fn balanced_widths`](https://%67ithub.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n\n"
                    "[`fn balanced_widths`][pct-host]\n\n"
                    f"[`fn balanced_widths`](https://github%E3%80%82com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n\n"
                    "[`fn balanced_widths`][idna-host]\n\n"
                    f"[pct-host]: https://%67ithub.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs\n"
                    f"[idna-host]: https://github%E3%80%82com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs\n"
                ),
                "specs/binary-jolt-pct-host.md": (
                    f"[`inline`](https://%67ithub.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n"
                    "[`ref`][pct-spec]\n"
                    f"[`inline-idna`](https://github%E3%80%82com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs)\n"
                    "[`ref-idna`][idna-spec]\n\n"
                    f"[pct-spec]: https://%67ithub.com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs\n"
                    f"[idna-spec]: https://github%E3%80%82com/a16z/jolt/blob/{rev}/crates/jolt-sumcheck/src/pow.rs\n"
                ),
            }
        )
        expected = [
            ("docs/book/src/07-soundness.md", 1, "book-path"),
            ("docs/book/src/07-soundness.md", 1, "book-symbol"),
            ("docs/book/src/07-soundness.md", 3, "book-path"),
            ("docs/book/src/07-soundness.md", 3, "book-symbol"),
            ("docs/book/src/07-soundness.md", 5, "book-path"),
            ("docs/book/src/07-soundness.md", 5, "book-symbol"),
            ("docs/book/src/07-soundness.md", 7, "book-path"),
            ("docs/book/src/07-soundness.md", 7, "book-symbol"),
            ("specs/binary-jolt-pct-host.md", 1, "symbol-citation"),
            ("specs/binary-jolt-pct-host.md", 2, "symbol-citation"),
            ("specs/binary-jolt-pct-host.md", 3, "symbol-citation"),
            ("specs/binary-jolt-pct-host.md", 4, "symbol-citation"),
        ]
        offline = cdc.DocCitationChecker(root, provider_revision=rev)
        offline.scan_file("docs/book/src/07-soundness.md")
        offline.scan_file("specs/binary-jolt-pct-host.md")
        self.assertEqual(len(offline.verified_symbols), 0)
        self.assertEqual(len(offline.external_symbols), 0)
        self.assertEqual([(v.file, v.line, v.rule) for v in offline.violations], expected)

        provider = self._make_repo(
            {
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n",
            }
        )
        cached = cdc.DocCitationChecker(root, provider_revision=rev, provider_root=provider)
        cached.scan_file("docs/book/src/07-soundness.md")
        cached.scan_file("specs/binary-jolt-pct-host.md")
        self.assertEqual(len(cached.verified_symbols), 0)
        self.assertEqual(len(cached.external_symbols), 0)
        self.assertEqual([(v.file, v.line, v.rule) for v in cached.violations], expected)

    # keep: (b) specs diagnose malformed provider authorities even when the revision differs from the lock, while keeping valid historical links
    def test_spec_malformed_provider_url_non_locked_revision(self) -> None:
        rev = "6be48a7191d3026bedd33f4b4bbdb87ed0da8ef6"
        other = "1111111111111111111111111111111111111111"
        root = self._make_repo(
            {
                "specs/binary-jolt-hist-malformed.md": (
                    "[`inline_bad`](https://github.com:bad/a16z/jolt/blob/main/crates/jolt-sumcheck/src/pow.rs)\n"
                    "[`ref_bad`][bad-main]\n"
                    "[`userinfo_bad`](https://user@github.com/a16z/jolt/blob/main/crates/jolt-sumcheck/src/pow.rs)\n"
                    "[`ok_main`](https://github.com/a16z/jolt/blob/main/crates/jolt-sumcheck/src/pow.rs)\n"
                    f"[`ok_hist`](https://github.com/a16z/jolt/blob/{other}/crates/jolt-sumcheck/src/pow.rs)\n\n"
                    "[bad-main]: https://github.com:bad/a16z/jolt/blob/main/crates/jolt-sumcheck/src/pow.rs\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root, provider_revision=rev)
        checker.scan_file("specs/binary-jolt-hist-malformed.md")
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("specs/binary-jolt-hist-malformed.md", 1, "symbol-citation"),
                ("specs/binary-jolt-hist-malformed.md", 2, "symbol-citation"),
                ("specs/binary-jolt-hist-malformed.md", 3, "symbol-citation"),
            ],
        )

    # keep: (b) HTML blocks take precedence over fences and list items recognize HTML comments and directives
    def test_html_blocks_override_fences_and_list_items_parse_html_and_fences(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-arith/src/layout.rs": "pub struct Layout;\n",
                "crates/jolt-sumcheck/src/pow.rs": "pub fn round_pow_bits() {}\n",
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "docs/book/src/01-html-fence.md": (
                    "<div>\n"
                    "```\n"
                    "</div>\n\n"
                    "[`fn round_pow_bits`](../../../crates/binary-jolt-arith/src/layout.rs)\n"
                ),
                "docs/book/src/02-list-comment.md": (
                    "- <!--\n"
                    "  [`fn round_pow_bits`](../../../crates/jolt-sumcheck/src/pow.rs)\n"
                    "  -->\n"
                ),
                "docs/design/03-list-directive-fence.md": (
                    "- <!-- citation-lint: ignore-fenced -->\n"
                    "  ```text\n"
                    "  format.rs::typo\n"
                    "  ```\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        for doc in (
            "docs/book/src/01-html-fence.md",
            "docs/book/src/02-list-comment.md",
            "docs/design/03-list-directive-fence.md",
        ):
            checker.scan_file(doc)
        self.assertEqual(len(checker.verified_symbols), 0)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [("docs/book/src/01-html-fence.md", 5, "book-symbol")],
        )

    # keep: (b) nested tables respect container outdents, list first lines dispatch child blocks, type 7 ends tables only, and ordered markers require ASCII digits
    def test_nested_tables_list_first_lines_type7_html_and_ascii_ordered_markers(self) -> None:
        root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/example.rs": "pub fn check() {}\n",
                "docs/design/01-outdent-table.md": (
                    "1. Item\n\n"
                    "   | A |\n"
                    "   | - |\n"
                    "See `example.rs`\n"
                    "and `:34`.\n"
                ),
                "docs/design/02-nested-list-and-table.md": (
                    "1. 1. See `example.rs`\n"
                    "   2. Unrelated `:34`.\n\n"
                    "1. | A |\n"
                    "   | - |\n"
                    "   `example.rs`\n"
                    "   `:34`\n"
                ),
                "docs/design/03-type7-table-and-paragraph.md": (
                    "| A |\n"
                    "| - |\n"
                    "<em>\n"
                    "See `example.rs` at `:34`.\n\n"
                    "See `example.rs`\n"
                    "<em>\n"
                    "and `:34`.\n"
                ),
                "docs/design/04-non-ascii-digit.md": (
                    "See `example.rs`\n"
                    "\u0661. and `:34`.\n"
                ),
                "docs/design/05-overindented-table-delim.md": (
                    "| A |\n"
                    "    | - |\n"
                    "See `example.rs`\n"
                    "and `:34`.\n\n"
                    "| A |\n"
                    "   | - |\n"
                    "See `example.rs`\n"
                    "and `:56`.\n\n"
                    "1. | A |\n"
                    "       | - |\n"
                    "   See `example.rs`\n"
                    "   and `:78`.\n"
                ),
            }
        )
        checker = cdc.DocCitationChecker(root)
        for doc in (
            "docs/design/01-outdent-table.md",
            "docs/design/02-nested-list-and-table.md",
            "docs/design/03-type7-table-and-paragraph.md",
            "docs/design/04-non-ascii-digit.md",
            "docs/design/05-overindented-table-delim.md",
        ):
            checker.scan_file(doc)
        self.assertEqual(
            [(v.file, v.line, v.rule) for v in checker.violations],
            [
                ("docs/design/01-outdent-table.md", 6, "line-citation"),
                ("docs/design/03-type7-table-and-paragraph.md", 8, "line-citation"),
                ("docs/design/04-non-ascii-digit.md", 2, "line-citation"),
                ("docs/design/05-overindented-table-delim.md", 4, "line-citation"),
                ("docs/design/05-overindented-table-delim.md", 14, "line-citation"),
            ],
        )

    # keep: (a) git ls-files discovery tracks only tracked .rs files and skips normalized specs/archive/ paths
    def test_git_discovery_and_normalized_archive_skip(self) -> None:
        root = self._init_git_repo(
            files={
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "docs/book/src/00-scope.md": "Clean book doc.\n",
                "docs/design/note.md": "Clean design doc.\n",
                "specs/binary-jolt-active.md": "Clean active spec.\n",
                "specs/INDEX.md": "Clean index.\n",
                "specs/archive/legacy.md": "Old `foo.rs:12` and `/Users/dev/x`.\n",
                "specs/archive/superseded/old.md": "Superseded `bar.rs:99`.\n",
                "specs/upstream-note.md": "Upstream `baz.rs:42` and `/home/dev/y`.\n",
            },
            untracked={
                "crates/binary-jolt-verifier/src/untracked.rs": "pub fn hidden() {}\n",
                "docs/book/src/new_draft.md": "Untracked active doc.\n",
            },
        )
        self.assertEqual(
            cdc.list_rust_files(root),
            ["crates/binary-jolt-verifier/src/format.rs"],
        )
        self.assertEqual(
            cdc.list_active_docs(root),
            [
                "docs/book/src/00-scope.md",
                "docs/book/src/new_draft.md",
                "specs/INDEX.md",
                "specs/binary-jolt-active.md",
            ],
        )
        explicit = cdc.list_active_docs(
            root,
            [
                "specs/archive/legacy.md",
                "specs/../specs/archive/superseded/old.md",
                "./specs/binary-jolt-active.md",
            ],
        )
        self.assertEqual(explicit, ["specs/binary-jolt-active.md"])

    # keep: (a) CLI exit codes distinguish clean runs, lint failures, and bad usage
    def test_cli_exit_codes(self) -> None:
        clean_root = self._make_repo(
            {
                "crates/binary-jolt-verifier/src/format.rs": "pub fn read_epoch() {}\n",
                "specs/binary-jolt-ok.md": "Uses `format.rs::read_epoch`.\n",
            }
        )
        ok = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--root", str(clean_root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

        dirty_root = self._make_repo(
            {
                "specs/binary-jolt-bad.md": "Uses `format.rs:12`.\n",
            }
        )
        bad = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--root", str(dirty_root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
        self.assertIn("[line-citation]", bad.stdout)

        usage = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--root", str(clean_root / "missing")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(usage.returncode, 2, usage.stdout + usage.stderr)


if __name__ == "__main__":
    unittest.main()
