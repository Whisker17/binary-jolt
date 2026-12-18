use std::path::Path;

use super::*;
use num_bigint::BigInt;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

mod bounds;
mod exhaustive;
mod isa;
#[cfg(feature = "test-utils")]
mod trace;

/// Small-width residuals stay far below `2^127`.
impl Ring for i128 {
    fn from_u64(value: u64) -> Self {
        Self::from(value)
    }
}

/// A class's full relation on Boolean records: every equation over `R`
/// (the integers), its sparse comparison and its sign-extension check.
struct Relation<'a, R> {
    class: &'a IntegerClass,
    equations: Vec<CompiledEquation<R>>,
}

impl<'a, R: Ring + PartialEq> Relation<'a, R> {
    fn new(class: &'a IntegerClass) -> Self {
        Self {
            class,
            equations: class.equations().iter().map(Equation::compile).collect(),
        }
    }

    fn residuals(&self, record: &Record) -> Vec<R> {
        let values = self.class.view_values(record);
        self.equations
            .iter()
            .map(|equation| equation.residual(&values).unwrap())
            .collect()
    }

    fn rows_hold(&self, record: &Record) -> bool {
        let values = self.class.view_values(record);
        self.equations
            .iter()
            .all(|equation| equation.residual(&values).unwrap() == R::from_u64(0))
    }

    fn checks_hold(&self, record: &Record) -> bool {
        let width = self.class.width();
        self.class
            .comparison()
            .is_none_or(|comparison| comparison.holds(width, record))
            && self
                .class
                .sign_extension()
                .is_none_or(|extension| extension.holds(record.rd))
    }

    fn accepts(&self, record: &Record) -> bool {
        self.rows_hold(record) && self.checks_hold(record)
    }
}

fn width(bits: u32) -> Width {
    Width::new(bits).unwrap()
}

/// A random Boolean record: every field arbitrary, positions in the native
/// range `[0, 64)`.
fn random_record(rng: &mut ChaCha8Rng) -> Record {
    Record {
        rs1: rng.gen(),
        rs2: rng.gen(),
        rd: rng.gen(),
        advice: rng.gen(),
        position: rng.gen_range(0..64),
        zero_divisor: rng.gen(),
        overflow: rng.gen(),
        keys_differ: rng.gen(),
    }
}

/// One row of `tests/m_catalog.json`, in the planner's `M_CATALOG` tuple
/// order: name, width, logical bits, committed advice bits, residual bound D,
/// comparison class, packed-REM decoder and Fq rows.
type CatalogRow = (String, u32, u32, u32, u64, bool, bool, usize);

/// The catalog's derived quantities equal the exported `tests/m_catalog.json`.
/// The Python BitZ checker (its `check_m_catalog` function)
/// compares the planner's `M_CATALOG` with the same file, so a change on
/// either side fails one of the two checks. The file carries the tight bound
/// D = 2w - 1 for signed DIV, and the checker accepts the planner's
/// conservative 2w there. The DIV main row's residual lies in
/// `[-(h^2 + 3h - 2), h^2 + 2h - 1]`, and `h^2 + 3h - 2 < 2h^2 = 2^(2w-1)`
/// for `w >= 3`; `corner_assignments_attain_the_bound` shows every D is
/// attained.
// keep: (d) Rust M catalog matches the exported BitZ fixture
#[test]
fn derived_quantities_match_the_exported_catalog() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/integer/tests/m_catalog.json");
    let exported: Vec<CatalogRow> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut names: Vec<&str> = exported.iter().map(|row| row.0.as_str()).collect();
    names.sort_unstable();
    let mut opcodes: Vec<String> = MOpcode::ALL.iter().map(|op| format!("{op:?}")).collect();
    opcodes.sort_unstable();
    assert_eq!(names, opcodes);
    for row in &exported {
        let op = MOpcode::ALL
            .into_iter()
            .find(|op| format!("{op:?}") == row.0);
        let class = op.unwrap().class();
        let decodes = class
            .views()
            .iter()
            .any(|view| view.kind == ViewKind::Quotient);
        let derived: CatalogRow = (
            row.0.clone(),
            op.unwrap().width().bits(),
            class.logical_bits(),
            class.hint_bits(),
            class.residual_bits(),
            class.comparison().is_some(),
            decodes,
            class.equations().len(),
        );
        assert_eq!(derived, *row);
    }
    for op in MOpcode::ALL {
        let name = format!("{op:?}");
        let class = op.class();
        // Acceptance criterion 3: at most 64 hint bits, or 32 for word forms.
        assert!(class.hint_bits() <= op.width().bits(), "{name} hint budget");
        assert_eq!(class.row_degree(), 2, "{name} rank-one rows");
        assert_eq!(
            class.sign_extension().is_some(),
            op.width() == Width::WORD,
            "{name} word output check"
        );
    }
    // One core row plus at most three guard slots, so the blended
    // record sumcheck `eq * (Delta_0 + sum_j eta_j Delta_j)` has degree three.
    let guards = MOpcode::ALL.map(|op| op.class().guard_rows());
    assert_eq!(guards.into_iter().max(), Some(3));
}

/// The full-width record pointer rows: `(log T, d, P, w + P, d + 2)` under
/// `M_RECORD_BITS = 128`.
// keep: (d) integer record pointer geometry from the protocol table
#[test]
fn record_layout_matches_the_pointer_table() {
    let table = [
        (25, 8, 64, 128, 10),
        (26, 9, 59, 123, 11),
        (27, 9, 63, 127, 11),
        (28, 10, 62, 126, 12),
        (29, 11, 61, 125, 13),
        (30, 12, 60, 124, 14),
        (31, 12, 64, 128, 14),
    ];
    for (log_t, chunks, pointer, committed, degree) in table {
        let layout =
            RecordLayout::new(MOpcode::MUL.class().hint_bits(), log_t, M_RECORD_BITS).unwrap();
        let d = layout.pointer().widths().len();
        assert_eq!(
            (
                d,
                layout.pointer().committed_bits(),
                layout.committed_bits(),
                d + 2
            ),
            (chunks, pointer, committed, degree),
            "log T = {log_t}"
        );
    }
    // Word classes commit 32 advice bits under the same rule.
    let word = RecordLayout::new(MOpcode::REMW.class().hint_bits(), 31, M_RECORD_BITS).unwrap();
    assert_eq!(word.advice_bits(), 32);
    assert!(word.committed_bits() <= 128);
}

/// Each opcode's padding record (`MOpcode::dummy`), and every check holding on it.
// keep: (d) integer padding records from the protocol
#[test]
fn dummies_are_the_spec_padding_records() {
    let ones = u64::MAX;
    for op in MOpcode::ALL {
        let m_minus_one = op.width().mask();
        let (rd, advice, zero_divisor) = match op.shape() {
            Shape::Mul | Shape::Mulhu | Shape::Mulh | Shape::Mulhsu => (0, 0, false),
            // Divu: A = B = 0, Q = m-1, R = 0, z = 1; Div: A = B = W = 0, O = m-1, z = 1, o = 0; word outputs sign-extend.
            Shape::Divu | Shape::Div => (ones, 0, true),
            Shape::Remu => (0, m_minus_one, true),
            // A = B = O = W = 0, k = 0, z = 1.
            Shape::Rem => (0, 0, true),
        };
        let expected = Record {
            rd,
            advice,
            zero_divisor,
            ..Record::default()
        };
        assert_eq!(op.dummy(), expected, "{op:?}");
        assert!(
            Relation::<BigInt>::new(op.class()).accepts(&op.dummy()),
            "{op:?}"
        );
    }
}

/// The value of one source bit on a record.
fn source_bit(record: &Record, bit: SourceBit) -> bool {
    match bit {
        SourceBit::Word { word, bit } => {
            let value = match word {
                RecordWord::Rs1 => record.rs1,
                RecordWord::Rs2 => record.rs2,
                RecordWord::Rd => record.rd,
                RecordWord::Advice => record.advice,
            };
            value >> bit & 1 == 1
        }
        SourceBit::Flag(RecordFlag::ZeroDivisor) => record.zero_divisor,
        SourceBit::Flag(RecordFlag::Overflow) => record.overflow,
        SourceBit::Flag(RecordFlag::KeysDiffer) => record.keys_differ,
    }
}

/// Every logical bit equals its declared H read: a source bit, the H sum of
/// two, or the packed signed-REM decoder sums `Q[b] = sum_(k<w) E_k W[b+k]` and
/// `G[b] = W[b] sum_(b<k<w) E_k` with `E_k = [k = position]`.
// keep: (c) integer source-bit reads agree with packed views
#[test]
fn endpoint_reads_reproduce_every_view_bit() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x6d63_6174);
    for _ in 0..256 {
        let record = random_record(&mut rng);
        for op in MOpcode::ALL {
            let class = op.class();
            let w = class.width();
            let advice = |bit: u32| bit < w.bits() && record.advice >> bit & 1 == 1;
            for view in class.views() {
                let value = view.kind.value(w, &record);
                for bit in 0..view.kind.width(w) {
                    let read = match view.kind.read(w, bit).unwrap() {
                        BitRead::Source(source) => source_bit(&record, source),
                        BitRead::Sum(left, right) => {
                            source_bit(&record, left) ^ source_bit(&record, right)
                        }
                        BitRead::Quotient { bit } => (0..w.bits())
                            .any(|k| u32::from(record.position) == k && advice(bit + k)),
                        BitRead::Gap { bit } => {
                            advice(bit)
                                && (bit + 1..w.bits()).any(|k| u32::from(record.position) == k)
                        }
                    };
                    assert_eq!(read, value >> bit & 1 == 1, "{op:?} {view:?} bit {bit}");
                }
                assert_eq!(view.kind.read(w, view.kind.width(w)), None);
            }
        }
    }
}

/// The per-bit coefficient table and the compiled packed evaluation are the
/// same linear form: `sum_j c_j x_j + c_0` equals the compiled value.
// keep: (c) per-bit expansion preserves the compiled linear form
#[test]
fn bit_coefficients_agree_with_compiled_forms() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x636f_6566);
    for _ in 0..64 {
        let record = random_record(&mut rng);
        for op in MOpcode::ALL {
            let class = op.class();
            let offsets: Vec<u32> = class.views().iter().map(|view| view.offset).collect();
            let values = class.view_values(&record);
            let logical = |index: u32| {
                let view = class
                    .views()
                    .iter()
                    .rposition(|view| view.offset <= index)
                    .unwrap();
                values[view] >> (index - offsets[view]) & 1
            };
            for equation in class.equations() {
                for form in equation
                    .products
                    .iter()
                    .flat_map(|product| [&product.left, &product.right])
                    .chain([&equation.rhs])
                {
                    let table = form.bit_coefficients::<BigInt>(&offsets).unwrap();
                    assert!(table
                        .coefficients
                        .windows(2)
                        .all(|pair| pair[0].0 < pair[1].0));
                    let expanded = table.coefficients.iter().fold(
                        table.constant.clone(),
                        |sum, (index, coefficient)| {
                            sum + coefficient * BigInt::from(logical(*index))
                        },
                    );
                    assert_eq!(
                        Some(expanded),
                        form.compile::<BigInt>().eval(&values),
                        "{op:?}"
                    );
                }
            }
        }
    }
}

/// The catalog's lowering against direct big-integer arithmetic: every
/// term's coefficient is `scale * 2^shift`, every slice reads
/// `U(view[lo..lo+len])`, and the constant sums the constant terms.
// keep: (c) integer lowering against direct BigInt arithmetic
#[test]
fn lowering_matches_big_integer_terms() {
    let ring = InRing::<BigInt>::default();
    for op in MOpcode::ALL {
        for equation in op.class().equations() {
            for form in equation.forms() {
                let lowered = form.lower(&ring);
                let mut slices = lowered.slices.iter();
                let mut constant = BigInt::from(0);
                for term in form.terms() {
                    let coefficient = BigInt::from(term.scale) << term.shift;
                    assert_eq!(term.coefficient(&ring), coefficient, "{op:?}");
                    match term.operand {
                        Operand::One => constant += coefficient,
                        Operand::Slice { view, lo, len } => {
                            let (lowered, read) = slices.next().unwrap();
                            assert_eq!(*lowered, coefficient, "{op:?}");
                            assert_eq!((read.view, read.lo), (view, lo), "{op:?}");
                            assert_eq!(u128::from(read.mask) + 1, 1 << len, "{op:?}");
                        }
                    }
                }
                assert!(slices.next().is_none());
                assert_eq!(lowered.constant, constant, "{op:?}");
            }
        }
    }
}
