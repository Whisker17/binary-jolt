#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "acceptance tests index fixed operand tables and unwrap honest records"
)]

use binary_jolt_arith::family::pointer::{Pointer, PointerError};
use binary_jolt_arith::family::{calls, pad, Call, FamilyError};
use binary_jolt_arith::{BytecodeRow, CycleFacts, Mode, Variant};
use jolt_riscv::SourceInstructionKind as Kind;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn call(kind: Kind, a: u64, b: u64, cycle: u64) -> Call {
    Call {
        cycle,
        mode: Mode::for_source(kind).unwrap(),
        rs1_value: a,
        rs2_value: b,
    }
}

fn seeded_pairs(count: usize) -> Vec<(u64, u64)> {
    let mut rng = ChaCha20Rng::seed_from_u64(7);
    (0..count)
        .map(|_| (rng.next_u64(), rng.next_u64()))
        .collect()
}

// keep: (e) record padding rejects payload above capacity
#[test]
fn padding_enforces_the_record_capacity() {
    let padded = pad(vec![7_u64; 3], &0, 3).unwrap();
    assert_eq!(padded, [7, 7, 7, 0, 0, 0, 0, 0]);
    assert_eq!(
        pad(vec![0_u64; 9], &0, 3),
        Err(FamilyError::Capacity {
            records: 9,
            log_capacity: 3
        })
    );
}

// keep: (d) cycle pointers encode balanced one-hot digits
#[test]
fn pointers_split_cycles_into_balanced_one_hot_chunks() {
    let small = Pointer::balanced(22, 7).unwrap();
    assert_eq!(small.widths(), [4, 3, 3, 3, 3, 3, 3]);
    assert_eq!(small.committed_bits(), 57);
    let large = Pointer::balanced(31, 5).unwrap();
    assert_eq!(large.widths(), [7, 6, 6, 6, 6]);
    assert_eq!(large.committed_bits(), 379);
    assert_eq!(
        Pointer::balanced(32, 5),
        Err(PointerError::TraceExponentTooLarge { log_t: 32 })
    );
    for pointer in [&small, &large] {
        let mask = (1u64 << pointer.log_t()) - 1;
        let mut cycles = vec![0, 1, mask];
        cycles.extend(seeded_pairs(64).into_iter().map(|(c, _)| c & mask));
        for cycle in cycles {
            let digits = pointer.digits(cycle).unwrap();
            assert_eq!(digits[0] as u64, cycle & ((1 << pointer.widths()[0]) - 1));
            assert_eq!(pointer.cycle(&digits), Some(cycle));
            let indicators = pointer.indicators(cycle).unwrap();
            assert_eq!(indicators.len(), pointer.committed_bits());
            let mut rest = indicators.as_slice();
            for (&width, &digit) in pointer.widths().iter().zip(&digits) {
                let (chunk, tail) = rest.split_at((1 << width) - 1);
                let set: Vec<usize> = (1..)
                    .zip(chunk)
                    .filter(|&(_, &e)| e)
                    .map(|(v, _)| v)
                    .collect();
                let want = if digit == 0 {
                    vec![]
                } else {
                    vec![digit as usize]
                };
                assert_eq!(set, want);
                rest = tail;
            }
        }
        let beyond = mask + 1;
        assert_eq!(
            pointer.digits(beyond),
            Err(PointerError::Cycle {
                cycle: beyond,
                log_t: pointer.log_t()
            })
        );
    }
    assert_eq!(small.cycle(&[16, 0, 0, 0, 0, 0, 0]), None);
    assert_eq!(small.cycle(&[0; 6]), None);
    for (log_t, chunks) in [(22, 1), (22, 0), (3, 4)] {
        assert_eq!(
            Pointer::balanced(log_t, chunks),
            Err(PointerError::Chunks { log_t, chunks })
        );
    }
}

// keep: (c) family call records against the tracer's advice rows
#[test]
fn calls_are_the_rv64m_advice_rows_of_a_trace() {
    let advice = |mode| BytecodeRow {
        variant: Some(Variant::ADVICE),
        mode: Some(mode),
        rd: 5,
        ..BytecodeRow::default()
    };
    let rows = [
        BytecodeRow {
            variant: Some(Variant::NOOP),
            ..BytecodeRow::default()
        },
        advice(Mode::for_source(Kind::MULW).unwrap()),
        advice(Mode::for_source(Kind::REMU).unwrap()),
        advice(Mode::Gf(0)),
    ];
    let fact = |bytecode_index, rs1_value, rs2_value| CycleFacts {
        bytecode_index,
        rs1_value,
        rs2_value,
        ..CycleFacts::default()
    };
    let facts = [fact(0, 9, 9), fact(2, 7, 3), fact(3, 1, 1), fact(1, 6, 4)];
    let found = calls(&rows, &facts).unwrap();
    assert_eq!(
        found,
        vec![call(Kind::REMU, 7, 3, 1), call(Kind::MULW, 6, 4, 3)]
    );
    assert_eq!(
        calls(&rows, &[fact(4, 0, 0)]),
        Err(FamilyError::BytecodeIndex {
            cycle: 0,
            bytecode_index: 4
        })
    );
}
