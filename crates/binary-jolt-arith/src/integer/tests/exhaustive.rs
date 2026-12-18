//! Every assignment of every reduced-width class (`docs/book/src/protocol/bitz.md`;
//! the same enumerations as the Python BitZ checker).
//!
//! Positions run over `0..=w`: the comparison keys and the packed decoder
//! read the position only through `k < w`, so `k = w` stands for every
//! native position `w <= k < 64`.

use std::ops::RangeInclusive;

use super::*;

const WIDTHS: RangeInclusive<u32> = 1..=4;

/// The RISC-V M-extension results at width `w`, including the unprivileged
/// spec's division-by-zero and overflow table, generalized to the widths the
/// tracer cannot run.
fn isa(shape: Shape, w: Width, a: u64, b: u64) -> u64 {
    let wrap = |x: i128| x as u64 & w.mask();
    let high = |x: i128| wrap(x >> w.bits());
    let (ua, ub) = (i128::from(w.truncate(a)), i128::from(w.truncate(b)));
    let (sa, sb) = (i128::from(w.signed(a)), i128::from(w.signed(b)));
    match shape {
        Shape::Mul => wrap(ua * ub),
        Shape::Mulhu => high(ua * ub),
        Shape::Mulh => high(sa * sb),
        Shape::Mulhsu => high(sa * ub),
        Shape::Divu if ub == 0 => w.mask(),
        Shape::Divu => wrap(ua / ub),
        Shape::Remu if ub == 0 => wrap(ua),
        Shape::Remu => wrap(ua % ub),
        Shape::Div if sb == 0 => w.mask(),
        Shape::Div => wrap(sa / sb),
        Shape::Rem if sb == 0 => wrap(sa),
        Shape::Rem => wrap(sa % sb),
    }
}

fn record(w: Width, a: u64, b: u64, output: u64, advice: u64) -> Record {
    Record {
        rs1: a,
        rs2: b,
        rd: w.signed(output) as u64,
        advice,
        ..Record::default()
    }
}

// keep: (c) reduced-width record encoding against the ISA
#[test]
fn honest_encoding_matches_the_isa_at_reduced_widths() {
    for shape in [
        Shape::Mul,
        Shape::Mulhu,
        Shape::Mulh,
        Shape::Mulhsu,
        Shape::Divu,
        Shape::Remu,
        Shape::Div,
        Shape::Rem,
    ] {
        for w in WIDTHS.map(width) {
            let class = shape.class(w).unwrap();
            let relation = Relation::<i128>::new(&class);
            for (a, b) in (0..=w.mask()).flat_map(|a| (0..=w.mask()).map(move |b| (a, b))) {
                let honest = shape.encode(w, a, b);
                assert_eq!(
                    honest.rd,
                    w.signed(isa(shape, w, a, b)) as u64,
                    "{shape:?} w={w:?}"
                );
                assert_eq!(w.truncate(honest.advice), honest.advice);
                assert!(relation.accepts(&honest), "{shape:?} w={w:?} {a} {b}");
            }
        }
    }
}

/// The main row alone pins both product halves.
// keep: (e) multiplication rows reject incorrect product halves
#[test]
fn multiplications_admit_only_the_isa_halves() {
    for shape in [Shape::Mul, Shape::Mulhu, Shape::Mulh, Shape::Mulhsu] {
        for w in WIDTHS.map(width) {
            let class = shape.class(w).unwrap();
            let relation = Relation::<i128>::new(&class);
            let m = w.mask();
            for (a, b) in (0..=m).flat_map(|a| (0..=m).map(move |b| (a, b))) {
                // The low half of every product is MUL's output.
                let other = if shape == Shape::Mul {
                    Shape::Mulhu
                } else {
                    Shape::Mul
                };
                let (output, advice) = (isa(shape, w, a, b), isa(other, w, a, b));
                for (o, x) in (0..=m).flat_map(|o| (0..=m).map(move |x| (o, x))) {
                    assert_eq!(
                        relation.accepts(&record(w, a, b, o, x)),
                        (o, x) == (output, advice),
                        "{shape:?} w={w:?} {a} {b} {o} {x}"
                    );
                }
            }
        }
    }
}

/// DIVU/REMU (whose comparison, not a `z*B = 0` row, forces `z = [B = 0]`)
/// and signed DIV with its three guards:
/// every accepted `(O, W, z, o, K, k)` is the ISA output with the canonical
/// hidden word and flags, and some assignment is accepted.
// keep: (e) division rows reject incorrect quotient and remainder outputs
#[test]
fn divisions_admit_only_the_isa_output() {
    for shape in [Shape::Divu, Shape::Remu, Shape::Div] {
        for w in WIDTHS.map(width) {
            let class = shape.class(w).unwrap();
            let relation = Relation::<i128>::new(&class);
            let m = w.mask();
            let overflows = if shape == Shape::Div {
                [false, true].as_slice()
            } else {
                &[false]
            };
            for (a, b) in (0..=m).flat_map(|a| (0..=m).map(move |b| (a, b))) {
                let output = isa(shape, w, a, b);
                let hidden = match shape {
                    Shape::Divu => isa(Shape::Remu, w, a, b),
                    Shape::Remu => isa(Shape::Divu, w, a, b),
                    Shape::Div => w.signed(isa(Shape::Rem, w, a, b)).unsigned_abs(),
                    Shape::Mul | Shape::Mulhu | Shape::Mulh | Shape::Mulhsu | Shape::Rem => 0,
                };
                let overflow = shape == Shape::Div && a == 1 << w.sign_bit() && b == m;
                let mut accepted = 0;
                for (o, x) in (0..=m).flat_map(|o| (0..=m).map(move |x| (o, x))) {
                    for (zero_divisor, &overflow_flag) in [false, true]
                        .into_iter()
                        .flat_map(|z| overflows.iter().map(move |o| (z, o)))
                    {
                        let base = Record {
                            zero_divisor,
                            overflow: overflow_flag,
                            ..record(w, a, b, o, x)
                        };
                        if !relation.rows_hold(&base) {
                            continue;
                        }
                        for (keys_differ, position) in [false, true]
                            .into_iter()
                            .flat_map(|k| (0..=w.bits() as u8).map(move |p| (k, p)))
                        {
                            let candidate = Record {
                                position,
                                keys_differ,
                                ..base
                            };
                            if relation.checks_hold(&candidate) {
                                assert_eq!(
                                    (o, x, zero_divisor, overflow_flag),
                                    (output, hidden, b == 0, overflow),
                                    "{shape:?} w={w:?} {a} {b}"
                                );
                                accepted += 1;
                            }
                        }
                    }
                }
                assert!(
                    accepted > 0,
                    "{shape:?} w={w:?} {a} {b}: honest record rejected"
                );
            }
        }
    }
}

/// With every advice word, zero flag and native position (those
/// at or above `w` decode to `Q = G = 0`), signed REM accepts only the ISA
/// remainder.
// keep: (e) signed remainder rows admit only the ISA result
#[test]
fn signed_remainder_admits_only_the_isa_remainder() {
    for w in WIDTHS.map(width) {
        let class = Shape::Rem.class(w).unwrap();
        let relation = Relation::<i128>::new(&class);
        let m = w.mask();
        for (a, b) in (0..=m).flat_map(|a| (0..=m).map(move |b| (a, b))) {
            let remainder = isa(Shape::Rem, w, a, b);
            for (o, x) in (0..=m).flat_map(|o| (0..=m).map(move |x| (o, x))) {
                for zero_divisor in [false, true] {
                    for position in 0..=w.bits() as u8 {
                        let candidate = Record {
                            position,
                            zero_divisor,
                            ..record(w, a, b, o, x)
                        };
                        if relation.accepts(&candidate) {
                            assert_eq!(
                                o, remainder,
                                "w={w:?} {a} {b} {x} {zero_divisor} {position}"
                            );
                        }
                    }
                }
            }
        }
    }
}
