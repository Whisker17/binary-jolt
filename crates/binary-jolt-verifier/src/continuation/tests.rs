#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests mutate fixed fixture vectors and assert exact rejection classes"
)]

use binary_jolt_arith::{Addon, Configuration, Grid, Stride, TraceExponent, TraceExponentError};

use super::Continuation;
use crate::{
    error::BinaryJoltVerifierError,
    snapshot::{SnapshotError, SnapshotIdentity},
};

fn snapshot(root: u8) -> SnapshotIdentity {
    SnapshotIdentity::new(5, [root; 32], None).unwrap()
}

fn first() -> Continuation {
    Continuation::First {
        pc_in: 0x100,
        t_c: 32,
        pc_out: 0x104,
        r_out: vec![0; 32],
        snapshot_out: snapshot(1),
    }
}

fn middle() -> Continuation {
    let mut registers = vec![0; 32];
    registers[1] = 9;
    Continuation::Middle {
        pc_in: 0x100,
        c: 1,
        t_c: 32,
        pc_out: 0x104,
        r_in: registers.clone(),
        r_out: registers,
        snapshot_in: snapshot(1),
        snapshot_out: snapshot(2),
    }
}

fn last() -> Continuation {
    Continuation::Last {
        pc_in: 0x100,
        c: 2,
        r_in: vec![0; 32],
        snapshot_in: snapshot(2),
    }
}

// keep: (e) chunk roles reject bad indices and register widths
#[test]
fn shape_rejects_genesis_successor_indices_and_wrong_register_widths() {
    for block in [first(), middle(), last()] {
        block.check_shape(32).unwrap();
    }
    let mut bad_middle = middle();
    let mut bad_last = last();
    if let Continuation::Middle { c, .. } = &mut bad_middle {
        *c = 0;
    }
    if let Continuation::Last { c, .. } = &mut bad_last {
        *c = 0;
    }
    for block in [bad_middle, bad_last] {
        assert!(matches!(
            block.check_shape(32),
            Err(BinaryJoltVerifierError::ContinuationShape)
        ));
    }
    for width in [0, 31, 33, 64] {
        let mut block = middle();
        if let Continuation::Middle { r_in, .. } = &mut block {
            r_in.resize(width, 0);
        }
        assert!(matches!(
            block.check_shape(32),
            Err(BinaryJoltVerifierError::ContinuationShape)
        ));
        let mut block = first();
        if let Continuation::First { r_out, .. } = &mut block {
            r_out.resize(width, 0);
        }
        assert!(matches!(
            block.check_shape(32),
            Err(BinaryJoltVerifierError::ContinuationShape)
        ));
    }
}

// keep: (e) native and M continuation profiles reject unsupported dimensions
#[test]
fn admission_pins_native_and_m_feature_masks_and_dimension_bounds() {
    let rv64im = Configuration::RV64I.with(Addon::M);
    let admitted = [
        (Configuration::RV64I, false),
        (Configuration::RV64I, true),
        (rv64im, false),
        (rv64im, true),
        (Configuration::RV64I.with(Addon::Zicclsm), false),
        (Configuration::RV64I.with(Addon::Zicclsm), true),
        (rv64im.with(Addon::Zicclsm), false),
        (rv64im.with(Addon::Zicclsm), true),
        (Configuration::RV64I.with(Addon::Xgf128), true),
        (rv64im.with(Addon::Xgf128), true),
        (
            Configuration::RV64I
                .with(Addon::Xgf128)
                .with(Addon::Zicclsm),
            true,
        ),
        (rv64im.with(Addon::Xgf128).with(Addon::Zicclsm), true),
        (rv64im.with(Addon::Zbc), false),
        (rv64im.with(Addon::Zbc), true),
        (rv64im.with(Addon::Zbc).with(Addon::Zicclsm), false),
        (rv64im.with(Addon::Zbc).with(Addon::Zicclsm), true),
        (rv64im.with(Addon::Zbc).with(Addon::Xgf128), true),
        (
            rv64im
                .with(Addon::Zbc)
                .with(Addon::Xgf128)
                .with(Addon::Zicclsm),
            true,
        ),
    ];
    for configuration in Configuration::ALL.into_iter().filter(|c| !c.xkeccak()) {
        for has_pad in [false, true] {
            let result = Continuation::check_admission(configuration, has_pad, 5, 6);
            if admitted.contains(&(configuration, has_pad)) {
                result.unwrap();
            } else {
                assert!(matches!(
                    result,
                    Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
                ));
            }
        }
    }
    for (configuration, has_pad, minimum) in [
        (Configuration::RV64I, false, 1),
        (rv64im, false, 1),
        (Configuration::RV64I.with(Addon::Xgf128), true, 1),
        (rv64im.with(Addon::Xgf128), true, 1),
        (
            Configuration::RV64I
                .with(Addon::Xgf128)
                .with(Addon::Zicclsm),
            true,
            1,
        ),
        (rv64im.with(Addon::Xgf128).with(Addon::Zicclsm), true, 1),
        (Configuration::RV64I.with(Addon::Zicclsm), false, 1),
        (rv64im.with(Addon::Zicclsm), false, 1),
        (rv64im.with(Addon::Zbc), false, 1),
        (rv64im.with(Addon::Zbc).with(Addon::Xgf128), true, 1),
        (rv64im.with(Addon::Zbc).with(Addon::Zicclsm), false, 1),
        (
            rv64im
                .with(Addon::Zbc)
                .with(Addon::Xgf128)
                .with(Addon::Zicclsm),
            true,
            1,
        ),
    ] {
        Continuation::check_admission(configuration, has_pad, minimum, 31).unwrap();
        assert!(matches!(
            Continuation::check_admission(configuration, has_pad, 32, 6),
            Err(BinaryJoltVerifierError::TraceExponentTooLarge(
                TraceExponentError { log_t: 32 }
            ))
        ));
        for (log_t, log_ram) in [(minimum - 1, 6), (minimum, 32)] {
            assert!(matches!(
                Continuation::check_admission(configuration, has_pad, log_t, log_ram),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
        }
    }
}

// keep: (e) Keccak port chunks require a pad option; a call takes one cycle
#[test]
fn xkeccak_port_chunks_require_a_pad_option() {
    for configuration in Configuration::ALL.into_iter().filter(|c| c.xkeccak()) {
        let minimum = 1;
        if configuration.zbc() && !configuration.m() {
            assert!(matches!(
                Continuation::check_admission(configuration, true, minimum, 6),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
            continue;
        }
        Continuation::check_admission(configuration, true, minimum, 6).unwrap();
        for (has_pad, log_t) in [(false, minimum), (true, minimum - 1)] {
            assert!(matches!(
                Continuation::check_admission(configuration, has_pad, log_t, 6),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
        }
    }
}

// keep: (e) port-key boundaries reject x33 and every lane above x31
#[test]
fn port_key_boundaries_carry_no_x33_nonce() {
    for input in [true, false] {
        for lane in 32..64 {
            let mut block = middle();
            if let Continuation::Middle { r_in, r_out, .. } = &mut block {
                r_in.resize(64, 0);
                r_out.resize(64, 0);
                if input {
                    r_in[lane] = 7;
                } else {
                    r_out[lane] = 7;
                }
            }
            assert!(matches!(
                block.check_final_state(0x104, 5, None),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 5 })
            ));
        }
    }
}

// keep: (e) a Zicclsm key's boundary has 32 words even when every word, and every straddle family, is empty
#[test]
fn zicclsm_key_refuses_a_64_word_boundary_at_zero_occupancy() {
    let mixed = (Configuration::RV64I.with(Addon::M))
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let zicclsm = Configuration::ALL.into_iter().filter(|c| c.zicclsm());
    for configuration in zicclsm.chain([mixed]) {
        let registers = configuration.register_count();
        assert_eq!(registers, 32, "{configuration}");
        for words in [32, 64] {
            let mut block = middle();
            if let Continuation::Middle { r_in, r_out, .. } = &mut block {
                *r_in = vec![0; words];
                *r_out = vec![0; words];
            }
            let shape = block.check_shape(registers);
            if words == 32 {
                shape.unwrap();
            } else {
                assert!(matches!(
                    shape,
                    Err(BinaryJoltVerifierError::ContinuationShape)
                ));
            }
        }
    }
}

// keep: (e) Xbigint port chunks need only the configuration's own minimum
#[test]
fn xbigint_port_chunks_admit_one_cycle_calls() {
    let bigint = Configuration::RV64I.with(Addon::Xbigint);
    for (configuration, minimum) in [
        (bigint, 1),
        (bigint.with(Addon::M), 1),
        (bigint.with(Addon::Zicclsm), 1),
        (bigint.with(Addon::Xkeccak), 1),
        (
            bigint
                .with(Addon::M)
                .with(Addon::Zicclsm)
                .with(Addon::Xkeccak),
            1,
        ),
    ] {
        Continuation::check_admission(configuration, true, minimum, 31).unwrap();
        for (has_pad, log_t, log_ram) in [
            (false, minimum, 6),
            (true, minimum - 1, 6),
            (true, minimum, 32),
        ] {
            assert!(matches!(
                Continuation::check_admission(configuration, has_pad, log_t, log_ram),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
        }
    }
}

/// A stride-four grid from PC 0 with a `PAD` row when `has_pad`.
fn grid(has_pad: bool) -> Grid {
    Grid::new(0, Stride::FULL, 1, true).with_pad_index(has_pad.then_some(1))
}

// keep: (e) chunk boundaries reject bad registers and snapshot dimensions
#[test]
fn exact_cuts_check_register_zero_and_both_snapshot_exponents() {
    for block in [first(), middle(), last()] {
        block
            .check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(false))
            .unwrap();
        block.check_final_state(0x104, 5, None).unwrap();
    }
    for length in [0, 1, 31, 33] {
        let mut block = first();
        if let Continuation::First { t_c, .. } = &mut block {
            *t_c = length;
        }
        assert!(matches!(
            block.check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(false)),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 })
        ));
    }
    assert!(matches!(
        SnapshotIdentity::new(4, [1; 32], None),
        Err(SnapshotError::Exponent(4))
    ));
    for n in [7, 8] {
        for input in [true, false] {
            let mut block = middle();
            if let Continuation::Middle {
                snapshot_in,
                snapshot_out,
                ..
            } = &mut block
            {
                let resized = SnapshotIdentity::new(n, [1; 32], None).unwrap();
                if input {
                    *snapshot_in = resized;
                } else {
                    *snapshot_out = resized;
                }
            }
            assert!(matches!(
                block.check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(false)),
                Err(BinaryJoltVerifierError::ContinuationSnapshotSize)
            ));
        }
    }
    for input in [true, false] {
        let mut block = middle();
        if let Continuation::Middle { r_in, r_out, .. } = &mut block {
            if input {
                r_in[0] = 1;
            } else {
                r_out[0] = 1;
            }
        }
        assert!(matches!(
            block.check_final_state(0x104, 5, None),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 5 })
        ));
    }
    assert!(matches!(
        first().check_boundaries(TraceExponent::literal::<5>(), 6, 0x102, &grid(false)),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
    ));
    assert!(matches!(
        first().check_final_state(0x108, 5, None),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
    ));
    let mut block = first();
    if let Continuation::First { pc_out, .. } = &mut block {
        *pc_out = 0x105;
    }
    assert!(matches!(
        block.check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(false)),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
    ));
}

// keep: (e) partial cuts with expansion rows require padding
#[test]
fn partial_cuts_with_expansion_rows_require_the_pad_option() {
    for mut block in [first(), middle()] {
        match &mut block {
            Continuation::First { t_c, .. } | Continuation::Middle { t_c, .. } => *t_c = 31,
            Continuation::Last { .. } => continue,
        }
        assert!(matches!(
            block.check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(false)),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 })
        ));
    }
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    assert!(configuration.ap());
    assert!(matches!(
        Continuation::check_admission(configuration, false, 5, 6),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
    ));
}

// keep: (e) committed cuts at the trace floor bind whole pair and fused access rows
#[test]
fn committed_cuts_require_a_text_successor_and_exact_padding() {
    use crate::error::{KeyError, ProgramError};
    use crate::program::{describe, encode_bytecode};
    use binary_jolt_arith::{BitsRow, Bytecode, CycleFacts, Layout};
    use binary_jolt_isa::decode_instruction;

    let t = TraceExponent::literal::<1>();
    for config in (0..=u16::MAX)
        .map_while(Configuration::from_mask)
        .filter(|&c| Continuation::supports_configuration(c))
    {
        let layout = Layout::new_with_configuration(2, 8, 0, config).unwrap();
        // FMUL128 and an SD crossing a word boundary each fall through in one cycle.
        let words = [
            if config.xgf128() { 0xc041_030b } else { 0x13 },
            if config.zicclsm() { 0x0011_31a3 } else { 0x13 },
            0x73,
        ];
        let decoded = words
            .into_iter()
            .enumerate()
            .map(|(i, word)| {
                decode_instruction(word, 0x100 + 4 * i as u64, false, &config.source_profile())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let code = Bytecode::preprocess(&decoded, &layout).unwrap();
        assert_eq!(code.rows()[0].pair, config.xgf128());
        assert_eq!(
            code.straddles(&CycleFacts {
                bytecode_index: 1,
                ..CycleFacts::default()
            }),
            config.zicclsm()
        );
        assert_eq!(
            Continuation::check_admission(config, false, 1, 8).is_ok(),
            !config.ap()
        );
        let unpadded = *code.grid();
        let mut code = if config.ap() {
            code.with_continuations().unwrap()
        } else {
            code
        };
        let grid = describe(&code, &[], code.pc_base())
            .unwrap()
            .metadata
            .grid();
        encode_bytecode(&code, &mut [BitsRow::default(); 4]).unwrap();
        Continuation::check_admission(config, grid.pad_pc().is_some(), 1, 8).unwrap();
        for (log_t, ram) in [(0, 8), (1, 32)] {
            assert!(matches!(
                Continuation::check_admission(config, config.ap(), log_t, ram),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
        }
        for row in &code.rows()[..2] {
            let next = row.pc + 4;
            assert_eq!(row.fall_through_pc, next);
            assert!(!row.exit);
            for mut block in [first(), middle()] {
                let set_cut = |block: &mut Continuation, n, pc| match block {
                    Continuation::First {
                        pc_in, t_c, pc_out, ..
                    }
                    | Continuation::Middle {
                        pc_in, t_c, pc_out, ..
                    } => (*pc_in, *t_c, *pc_out) = (row.pc, n, pc),
                    Continuation::Last { .. } => unreachable!(),
                };
                set_cut(&mut block, 2, next);
                block.check_boundaries(t, 8, row.pc, &grid).unwrap();
                block.check_final_state(next, 1, grid.pad_pc()).unwrap();
                set_cut(&mut block, 1, next);
                assert!(matches!(
                    block.check_boundaries(t, 8, row.pc, &unpadded),
                    Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 })
                ));
                let Some(pad) = grid.pad_pc() else { continue };
                block.check_boundaries(t, 8, row.pc, &grid).unwrap();
                block.check_final_state(pad, 1, Some(pad)).unwrap();
                assert!(matches!(
                    block.check_final_state(next, 1, Some(pad)),
                    Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
                ));
                for bad in [row.pc + 1, row.pc + 2, row.pc + 3, pad] {
                    set_cut(&mut block, 1, bad);
                    assert!(matches!(
                        block.check_boundaries(t, 8, row.pc, &grid),
                        Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
                    ));
                }
            }
        }
        if let Some(pad) = grid.pad_pc() {
            let mut row = code.rows()[0];
            row.fall_through_pc = pad;
            code.replace_row_for_test(0, row);
            assert!(matches!(
                describe(&code, &[], code.pc_base()),
                Err(ProgramError::Key(KeyError::PadPredecessor))
            ));
        }
    }
}

// keep: (e) padded cuts reject bad geometry and endpoints
#[test]
fn padded_cuts_admit_only_supported_geometry_and_exact_endpoints() {
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    Continuation::check_admission(configuration, true, 5, 6).unwrap();
    for (option, t, m) in [(false, 5, 6), (true, 5, 32)] {
        assert!(matches!(
            Continuation::check_admission(configuration, option, t, m),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
        ));
    }
    Continuation::check_admission(Configuration::RV64I.with(Addon::Xkeccak), true, 1, 5).unwrap();
    let pad_pc = 0x109;
    let mut block = middle();
    if let Continuation::Middle {
        pc_in: 0x100,
        t_c,
        r_in,
        r_out,
        ..
    } = &mut block
    {
        *t_c = 31;
        r_in.resize(64, 0);
        r_out.resize(64, 0);
    }
    block.check_shape(64).unwrap();
    block
        .check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(true))
        .unwrap();
    block.check_final_state(pad_pc, 5, Some(pad_pc)).unwrap();
    assert!(matches!(
        block.check_final_state(0x104, 5, Some(pad_pc)),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
    ));
    for lane in [33, 35, 37, 63] {
        let mut bad = block.clone();
        if let Continuation::Middle { r_in, .. } = &mut bad {
            r_in[lane] = 1;
        }
        assert!(matches!(
            bad.check_final_state(pad_pc, 5, Some(pad_pc)),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 5 })
        ));
    }
    for length in [0, 33] {
        let mut bad = block.clone();
        if let Continuation::Middle { t_c, .. } = &mut bad {
            *t_c = length;
        }
        assert!(matches!(
            bad.check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(true)),
            Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 })
        ));
    }
    if let Continuation::Middle { pc_out, .. } = &mut block {
        *pc_out = pad_pc;
    }
    assert!(matches!(
        block.check_boundaries(TraceExponent::literal::<5>(), 6, 0x100, &grid(true)),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
    ));
}

// keep: (e) caller bytes reach the boundary register decode with a typed error, never a panic
#[test]
fn boundary_vector_decode_never_panics() {
    use crate::join::{group::InteriorPort, JoinError};
    let frames = [0, 8, 256, 264, 512, 520, u32::MAX - 7, u32::MAX];
    for frame in frames {
        for cut in [0, 1, u32::MAX] {
            let mut bytes = 0x1000_u64.to_le_bytes().to_vec();
            bytes.extend(frame.to_le_bytes());
            bytes.resize(bytes.len() + frame.min(520) as usize + 64, 0);
            let decoded =
                std::panic::catch_unwind(|| InteriorPort::from_bytes(&bytes, cut)).unwrap();
            assert!(decoded.is_err(), "frame {frame} at cut {cut}");
            // An x33 entry on a 32-register boundary is not a register vector.
            if frame == 264 {
                assert!(matches!(decoded, Err(JoinError::Shape)));
            }
        }
    }
}

// keep: (c) a fused straddle is one cycle, so Zicclsm adds nothing to a chunk's trace floor
#[test]
fn min_log_trace_counts_a_straddle_as_one_cycle() {
    for without in Configuration::ALL.into_iter().filter(|c| !c.zicclsm()) {
        let configuration = without.with(Addon::Zicclsm);
        assert_eq!(
            Continuation::min_log_trace(configuration),
            Continuation::min_log_trace(without),
            "{configuration}"
        );
        if Continuation::supports_configuration(configuration) {
            Continuation::check_admission(configuration, configuration.ap(), 1, 5).unwrap();
        }
    }
}

// keep: (e) an aligned alternate PC cannot start the first chunk
#[test]
fn first_chunk_must_start_at_the_key_entry() {
    assert!(matches!(
        first().check_boundaries(TraceExponent::literal::<5>(), 6, 0x104, &grid(false)),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
    ));
}
