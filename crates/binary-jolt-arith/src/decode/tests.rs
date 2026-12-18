use super::*;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn sources(words: &[(Source, u64)]) -> Sources {
    let mut sources = Sources([0; 20]);
    for &(source, word) in words {
        *sources.0.get_mut(source as usize).unwrap() = word;
    }
    sources
}

fn assert_term(term: Term, rng: &mut ChaCha8Rng) {
    assert_eq!(
        Term::new(
            term.source(),
            term.from(),
            term.to(),
            term.length(),
            term.fill()
        ),
        Ok(term)
    );
    for _ in 0..32 {
        let mut values = [0; 20];
        for value in &mut values {
            *value = rng.next_u64();
        }
        let sources = Sources(values);
        let mut expected = 0;
        for wire in term.wires() {
            expected ^= ((sources.get(wire.source) >> wire.bit) & 1) << wire.out;
        }
        assert_eq!(term.eval(&sources), expected);
    }
}

// keep: (d) valid decode terms evaluate according to their wire components
#[test]
fn every_table_term_matches_its_wire_definition_and_checked_domain() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x00de_c0de);
    for variant in Variant::ALL {
        let line = variant.line();
        let forms: &[Form] = match &line.rails {
            Rails::None => &[],
            Rails::Adder { left, right, sum } => &[*left, *right, *sum],
            Rails::And { left, right, out } => &[*left, *right, *out],
            Rails::Compare { less_than, .. } => &[*less_than],
        };
        for form in
            forms
                .iter()
                .copied()
                .chain([line.rd_expected, line.next_pc_expected, line.control])
        {
            for term in form {
                assert_term(*term, &mut rng);
            }
        }
    }
    for kind in KeyKind::ALL {
        let (left, right) = kind.keys();
        for term in left.iter().chain(right) {
            assert_term(*term, &mut rng);
        }
    }
    for term in BRANCH_FORM {
        assert_term(*term, &mut rng);
    }
    for kind in ShiftKind::ALL {
        for pos in 0..64 {
            for term in shift_form(kind, pos).unwrap().terms() {
                assert_term(*term, &mut rng);
            }
        }
    }
    for kind in AccessKind::ALL {
        for offset in 0..8 {
            for short in [
                load_form(kind, offset).unwrap(),
                store_form(kind, offset).unwrap(),
            ] {
                for term in short.terms() {
                    assert_term(*term, &mut rng);
                }
            }
        }
    }
}

// keep: (e) descriptor decoder rejects invalid domains
#[test]
fn descriptor_errors_and_positional_domains() {
    let source_range = |from, len, fill| TermError::SourceRangeOutOfRange { from, len, fill };
    for ((from, to, len, fill), error) in [
        ((0, 0, 0, false), TermError::LengthOutOfRange { len: 0 }),
        ((0, 0, 65, false), TermError::LengthOutOfRange { len: 65 }),
        ((64, 0, 1, true), source_range(64, 1, true)),
        ((63, 0, 2, false), source_range(63, 2, false)),
        (
            (0, 63, 2, false),
            TermError::OutputRangeOutOfRange { to: 63, len: 2 },
        ),
    ] {
        assert_eq!(Term::new(Source::One, from, to, len, fill), Err(error));
    }
    assert!(Term::new(Source::One, 63, 0, 64, true).is_ok());
    assert!(Term::new(Source::One, 0, 0, 64, false).is_ok());
    for pos in 64..=u8::MAX {
        for kind in ShiftKind::ALL {
            assert!(
                matches!(shift_form(kind, pos), Err(FormError::ShiftPositionOutOfRange { pos: found }) if found == pos)
            );
        }
    }
    for offset in 8..=u8::MAX {
        for kind in AccessKind::ALL {
            assert!(
                matches!(load_form(kind, offset), Err(FormError::AccessOffsetOutOfRange { offset: found }) if found == offset)
            );
            assert!(
                matches!(store_form(kind, offset), Err(FormError::AccessOffsetOutOfRange { offset: found }) if found == offset)
            );
        }
    }
}

// keep: (c) misaligned decode forms select the correct byte offsets
#[test]
fn misaligned_forms_hold_loads_and_select_exact_straddle_offsets() {
    use crate::Addon;

    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let sources = sources(&[
        (Source::RdPreValue, 0x0123_4567_89ab_cdef),
        (Source::Inc, 0xff00_ff00_ff00_ff00),
        (Source::RamReadValue, u64::MAX),
        (Source::FallThroughPC, 0x104),
        (Source::PCPlusImm, 0x2001),
    ]);
    for kind in configuration.access_kinds() {
        for offset in 0..8 {
            let straddles = offset + kind.width() > 8;
            let correction = eval(straddle_form(kind, offset).unwrap().terms(), &sources);
            assert_eq!(correction, if straddles { 0x2105 } else { 0 });
            let form = load_form_for(kind, offset, configuration).unwrap();
            if straddles
                && !kind.is_store()
                && !matches!(
                    kind,
                    AccessKind::LOAD2_X0 | AccessKind::LOAD4_X0 | AccessKind::LOAD8_X0
                )
            {
                assert_eq!(
                    eval(form.terms(), &sources),
                    0x0123_4567_89ab_cdef ^ 0xff00_ff00_ff00_ff00
                );
            } else if straddles {
                assert_eq!(form.terms(), []);
            }
            let store = store_form_for(kind, offset, configuration).unwrap();
            if straddles {
                assert_eq!(store.terms(), []);
            } else {
                assert_eq!(store.terms(), store_form(kind, offset).unwrap().terms());
                assert_eq!(form.terms(), load_form(kind, offset).unwrap().terms());
            }
        }
    }
}

// keep: (c) positional decode at register and sign boundaries
#[test]
fn positional_outputs_pin_sign_extension_and_word_boundaries() {
    let sources = sources(&[
        (Source::Rs2Value, 0x8000_0001),
        (Source::RamReadValue, 0x80fe_3412_7856_ffff),
        (Source::RdPreValue, 0xab),
    ]);
    for (kind, pos, expected) in [
        (ShiftKind::SLLW, 0, 0xffff_ffff_8000_0001),
        (ShiftKind::SRLW, 1, 0x4000_0000),
        (ShiftKind::SRAW, 1, 0xffff_ffff_c000_0000),
        (ShiftKind::SRAW, 32, u64::MAX),
    ] {
        let form = shift_form(kind, pos).unwrap();
        assert_eq!(eval(form.terms(), &sources), expected, "{kind:?} {pos}");
    }
    for (form, expected) in [
        (load_form(AccessKind::LB, 6), 0xffff_ffff_ffff_fffe),
        (load_form(AccessKind::LH, 7), 0x80),
        (store_form(AccessKind::SB, 6), 0x0055_0000_0000_0000),
    ] {
        assert_eq!(eval(form.unwrap().terms(), &sources), expected);
    }
}
