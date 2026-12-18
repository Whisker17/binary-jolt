#![expect(
    clippy::unwrap_used,
    reason = "deterministic I2 parity and rejection fixtures"
)]

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::HashSuite;
use common::jolt_device::{MemoryConfig, MemoryLayout};

use crate::device::budget::{
    advice_identity_bytes, role_external_ingress_bound, scheduled_identity_bytes,
    snapshot_identity_bytes, snapshot_slot_bytes, Refusal, RAM25_SNAPSHOT_SLOT_BYTES,
};

fn advice_region(bytes: u64) -> AdviceRegion {
    let layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 0,
        max_output_size: 80,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32 << 20,
        stack_size: 1 << 20,
        heap_size: 1 << 20,
        program_size: Some(1 << 20),
    })
    .unwrap();
    AdviceRegion::new(&layout, bytes).unwrap()
}

// keep: (c) continuation slot/identity vectors via verifier owners and mixed block release admission
#[test]
fn c3_continuation_and_mixed_block_release_admission() {
    assert_eq!(snapshot_slot_bytes(25).unwrap(), RAM25_SNAPSHOT_SLOT_BYTES);
    assert_eq!(3 * snapshot_slot_bytes(20).unwrap(), 145_847_808);
    assert_eq!(3 * snapshot_slot_bytes(26).unwrap(), 8_521_348_608);
    assert_eq!(
        snapshot_slot_bytes(4),
        Err(Refusal::ContinuationSnapshotShape)
    );

    for bytes in [1, 7, 8, 9, 4_096] {
        assert_eq!(advice_identity_bytes(advice_region(bytes)).unwrap(), 32);
    }
    assert_eq!(advice_identity_bytes(advice_region(4_097)).unwrap(), 64);
    assert_eq!(snapshot_identity_bytes(13).unwrap(), 32);
    assert_eq!(snapshot_identity_bytes(14).unwrap(), 64);

    assert_eq!(
        scheduled_identity_bytes(Role::Single, Some(advice_region(4_096)), None).unwrap(),
        32
    );
    assert_eq!(
        scheduled_identity_bytes(Role::First, Some(advice_region(4_096)), Some(13)).unwrap(),
        64
    );
    assert_eq!(
        scheduled_identity_bytes(Role::First, Some(advice_region(4_096)), Some(14)).unwrap(),
        96
    );
    assert_eq!(
        scheduled_identity_bytes(Role::First, Some(advice_region(4_097)), Some(14)).unwrap(),
        128
    );
    assert_eq!(
        scheduled_identity_bytes(Role::Middle, None, Some(14)).unwrap(),
        64
    );
    assert_eq!(scheduled_identity_bytes(Role::Last, None, None).unwrap(), 0);
    assert!(scheduled_identity_bytes(Role::Middle, Some(advice_region(8)), Some(14)).is_err());
    assert!(scheduled_identity_bytes(Role::Last, None, Some(13)).is_err());

    assert_eq!(role_external_ingress_bound(Role::First), 695_103_792);
    assert_eq!(role_external_ingress_bound(Role::Middle), 688_818_032);
    assert_eq!(role_external_ingress_bound(Role::Last), 481_014_360);

    // Release policy admits both pinned mask-63 mixed block descriptors.
    let full = Configuration::ALL_ON.with(Addon::Xbigint);
    for suite in HashSuite::ALL {
        let row = rows::scoped_eth_block_for(full, suite).unwrap();
        let _ = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    }
}

// keep: (c) compact M scatter uses verifier catalog order, Raw M ABI in separate alias, failure propagation, and empty-M mode
#[cfg(feature = "test-utils")]
#[test]
fn m_histogram_scatter_raw_abi_and_empty_m() {
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::{Bytecode, Layout, LoweringInstruction, Mode};

    use super::m_records::{
        MClassTable, MScatterPlan, RawReaderMask, EMPTY_M_REPLAY_MODE, M_CLASSES, M_FAILURE_BIT,
        RAW_M_BYTES,
    };
    use super::ReplayError;

    let config = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(8, 8, 0, config).unwrap();
    let program = [
        LoweringInstruction::Family {
            pc: 0x1000,
            mode: Mode::Mul(MOpcode::MUL),
            rd: 3,
            rs1: 1,
            rs2: 2,
        },
        LoweringInstruction::Family {
            pc: 0x1004,
            mode: Mode::Mul(MOpcode::DIV),
            rd: 4,
            rs1: 1,
            rs2: 2,
        },
        LoweringInstruction::Family {
            pc: 0x1008,
            mode: Mode::Mul(MOpcode::REMW),
            rd: 5,
            rs1: 1,
            rs2: 2,
        },
        LoweringInstruction::Family {
            pc: 0x100c,
            mode: Mode::Mul(MOpcode::MUL),
            rd: 0,
            rs1: 1,
            rs2: 2,
        },
    ];
    let bytecode = Bytecode::preprocess_descriptors(&program, &layout).unwrap();
    let table = MClassTable::from_bytecode(&bytecode).unwrap();
    let mul_idx = bytecode.index_of_pc(0x1000).unwrap() as u32;
    let div_idx = bytecode.index_of_pc(0x1004).unwrap() as u32;
    let remw_idx = bytecode.index_of_pc(0x1008).unwrap() as u32;
    let mul_x0_idx = bytecode.index_of_pc(0x100c).unwrap() as u32;
    assert_eq!(table.as_slice()[mul_x0_idx as usize], 0);

    let trace_rows = 8usize;
    let indices = [
        mul_x0_idx, div_idx, mul_idx, div_idx, div_idx, remw_idx, mul_x0_idx, mul_x0_idx,
    ];
    let rs1 = [1, 99, 0x1234_5678, 120, 77, 0x8000_0000, 0, 0];
    let rs2 = [2, 0, 0x9abc_def0, 7, 9, u64::MAX, 0, 0];
    let rd_pre = [0, 22, 11, 33, 44, 55, 0, 0];
    let expected_ops = [
        (1usize, MOpcode::DIV),
        (2, MOpcode::MUL),
        (3, MOpcode::DIV),
        (4, MOpcode::DIV),
        (5, MOpcode::REMW),
    ];
    let mut inc = [0u64; 8];
    for (row, op) in expected_ops {
        inc[row] = rd_pre[row] ^ op.encode(rs1[row], rs2[row]).rd;
    }

    let mut counts = [0u64; M_CLASSES];
    counts[MOpcode::MUL as usize] = 1;
    counts[MOpcode::DIV as usize] = 3;
    counts[MOpcode::REMW as usize] = 1;

    let base_slab_bytes =
        MScatterPlan::new(trace_rows, trace_rows, counts, RawReaderMask::default())
            .unwrap()
            .slab_bytes();
    for (split, sparse) in [(false, false), (true, false), (false, true), (true, true)] {
        let mask = RawReaderMask { split, sparse };
        let plan = MScatterPlan::new(trace_rows, trace_rows, counts, mask).unwrap();
        // MUL precedes DIV in the catalog even when DIV has more records.
        assert_eq!(plan.first_ordinals()[MOpcode::MUL as usize], 0);
        assert_eq!(plan.first_ordinals()[MOpcode::DIV as usize], 1);
        assert_eq!(plan.first_ordinals()[MOpcode::REMW as usize], 4);
        assert_eq!(plan.slab_bytes(), base_slab_bytes);
        assert_eq!(plan.tile_words(), M_CLASSES);
        assert_eq!(plan.grid_count(), 3);
        assert_eq!(
            plan.raw_bytes(),
            if split || sparse {
                5 * RAW_M_BYTES as u64
            } else {
                0
            }
        );
        // Undersized tile scratch (< 13 words/tile per records.cuh) is rejected before launch.
        assert!(plan
            .build_launch(
                0,
                1,
                4,
                1,
                1,
                1,
                1,
                1,
                1,
                u64::from(split || sparse),
                1,
                plan.tile_words() - 1,
                1,
                1,
            )
            .is_err());
        let out = plan
            .run_host(&table, &indices, &rs1, &rs2, &rd_pre, &inc)
            .unwrap();
        assert_eq!(out.counts, counts);

        let refs_off = plan.refs_offset() as usize;
        let adv_off = plan.advice_offset() as usize;
        let read_u32 = |off: usize| u32::from_le_bytes(out.slab[off..off + 4].try_into().unwrap());
        let read_u64 = |off: usize| u64::from_le_bytes(out.slab[off..off + 8].try_into().unwrap());
        assert_eq!(read_u32(refs_off), 0);
        let ordered_rows = [
            (0usize, (2usize, MOpcode::MUL)),
            (1, (1, MOpcode::DIV)),
            (2, (3, MOpcode::DIV)),
            (3, (4, MOpcode::DIV)),
            (4, (5, MOpcode::REMW)),
        ];
        for (ord, (row, op)) in ordered_rows {
            assert_eq!(read_u32(refs_off + row * 4), (ord + 1) as u32);
            assert_eq!(
                read_u64(adv_off + ord * 8),
                op.encode(rs1[row], rs2[row]).advice
            );
        }

        if split || sparse {
            let raw = out.raw_words().unwrap();
            assert_eq!(raw.len(), 5);
            for (ord, (row, op)) in ordered_rows {
                let enc = op.encode(rs1[row], rs2[row]);
                let flags = u64::from(enc.position)
                    | (u64::from(enc.zero_divisor) << 8)
                    | (u64::from(enc.overflow) << 9)
                    | (u64::from(enc.keys_differ) << 10)
                    | ((row as u64) << 32);
                assert_eq!(raw[ord], [rs1[row], rs2[row], enc.rd, enc.advice, flags]);
            }
        } else {
            assert!(out.raw_words().is_none());
        }
    }

    // Prebound count mismatch latches both status bit 32 and shared M_FAILURE_BIT.
    let mut bad_counts = counts;
    bad_counts[MOpcode::DIV as usize] = 2;
    let bad_plan =
        MScatterPlan::new(trace_rows, trace_rows, bad_counts, RawReaderMask::default()).unwrap();
    assert!(matches!(
        bad_plan.run_host(&table, &indices, &rs1, &rs2, &rd_pre, &inc),
        Err(ReplayError::KernelFlags { flags }) if (flags & 32) != 0 && (flags & M_FAILURE_BIT) != 0
    ));

    // Empty-M cuts launch zero M grids and arm EMPTY_M_REPLAY_MODE for common replay.
    let empty_plan = MScatterPlan::new(
        trace_rows,
        trace_rows,
        [0; M_CLASSES],
        RawReaderMask::default(),
    )
    .unwrap();
    assert_eq!(empty_plan.grid_count(), 0);
    assert_eq!(empty_plan.replay_mode_bits(), EMPTY_M_REPLAY_MODE);
    assert!(empty_plan
        .build_launch(0, 1, 4, 1, 1, 1, 1, 1, 1, 0, 1, M_CLASSES, 1, 1)
        .is_err());
}

// keep: (c) 21-word replay-format X ingress derives Slack/Quotient, enforces pointer==cycle, and aligns scratch/event bounds
#[cfg(feature = "test-utils")]
#[test]
fn x_ingress_21_word_parity_and_actual_count_validation() {
    use binary_jolt_arith::integer::bigint::{BigintInput, BigintOutputs};
    use binary_jolt_isa::BigintFlavour;
    use binary_jolt_verifier::bitz::piop::BigintCounts;

    use super::x_ingress::{
        XEventRecord, XIngressPlan, X_EVENT_WORDS, X_FAILURE_BIT, X_PORT_SIDE_WORDS,
    };
    use super::ReplayError;
    use crate::bitz::compact::BigintPayloadLayout;
    use crate::device::budget::{WARM_CONTROL_CAP_BYTES, X_WARM_CONTROL_SHARE_BYTES};

    let mut counts: BigintCounts = [0; 10];
    counts[0] = 1;
    counts[1] = 1;
    counts[8] = 1;
    let plan = XIngressPlan::new(64, counts).unwrap();
    assert_eq!(XIngressPlan::STATUS_RETURN_BYTES, 0);
    assert!(plan.warm_control_bytes() <= X_WARM_CONTROL_SHARE_BYTES);
    const { assert!(X_WARM_CONTROL_SHARE_BYTES <= WARM_CONTROL_CAP_BYTES) };
    // Scratch requirement aligns with CUDA's ceil(actual_live / 256) * 10 writes (257 -> 20 words).
    assert_eq!(XIngressPlan::required_tile_words(256).unwrap(), 10);
    assert_eq!(XIngressPlan::required_tile_words(257).unwrap(), 20);
    // Reject undersized event-buffer length or tile_counts scratch before launch.
    assert!(plan
        .build_launch(257, 1, 257 * X_EVENT_WORDS as u64, 2, 3, 4, 10, 5)
        .is_err());
    assert!(plan
        .build_launch(3, 1, 2 * X_EVENT_WORDS as u64, 2, 3, 4, 10, 5)
        .is_err());
    assert_eq!(
        plan.build_launch(2, 1, 2 * X_EVENT_WORDS as u64, 2, 3, 4, 10, 5)
            .unwrap()
            .live,
        2
    );

    let layout = BigintPayloadLayout::new(&counts).unwrap();

    let f0 = BigintFlavour::from_index(0).unwrap();
    let a0 = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 9, 10];
    let b0 = [0x9999_aaaa_bbbb_cccc, 0xdddd_eeee_ffff_0001, 11, 12];
    let out0 = BigintOutputs::from_words(f0, BigintInput::MulMod { a: &a0, b: &b0 }).unwrap();
    let c0_old = [0x1234, 0x5678, 0x9abc, 0xdef0];
    let d0 = std::array::from_fn(|k| c0_old[k] ^ out0.result()[k]);
    let old0: Vec<u64> = a0.into_iter().chain(b0).chain(c0_old).collect();
    let ev0 = XEventRecord::encode(3, 0, [10, 20, 30], d0, &old0).unwrap();

    let f1 = BigintFlavour::from_index(1).unwrap();
    let b1 = [7, 0, 0, 0];
    let out1 = BigintOutputs::from_words(f1, BigintInput::InvMod { b: &b1 }).unwrap();
    let c1_old = [0xaaaa, 0xbbbb, 0xcccc, 0xdddd];
    let d1 = std::array::from_fn(|k| c1_old[k] ^ out1.result()[k]);
    let old1: Vec<u64> = b1.into_iter().chain(c1_old).collect();
    let ev1 = XEventRecord::encode(9, 1, [40, 50, 0], d1, &old1).unwrap();

    let f8 = BigintFlavour::from_index(8).unwrap();
    let a8 = [u64::MAX, u64::MAX, u64::MAX, 0x2000_0000_0000_0000];
    let b8 = [
        0xfedc_ba98_7654_3210,
        0x0123_4567_89ab_cdef,
        3,
        0x2000_0000_0000_0000,
    ];
    let out8 = BigintOutputs::from_words(f8, BigintInput::MulMod { a: &a8, b: &b8 }).unwrap();
    let c8_old = [1, 2, 3, 4];
    let d8 = std::array::from_fn(|k| c8_old[k] ^ out8.result()[k]);
    let old8: Vec<u64> = a8.into_iter().chain(b8).chain(c8_old).collect();
    let ev8 = XEventRecord::encode(15, 8, [70, 80, 90], d8, &old8).unwrap();

    let events = [ev0, ev1, ev8];
    let out = plan.run_host(&events).unwrap();
    assert_eq!(out.wide_slab.len(), layout.bytes());
    assert_eq!(out.port_side.len(), events.len() * X_PORT_SIDE_WORDS);
    for (idx, ev) in events.iter().enumerate() {
        assert_eq!(
            &out.port_side[idx * X_PORT_SIDE_WORDS..(idx + 1) * X_PORT_SIDE_WORDS],
            &ev.port_side()
        );
    }

    let read_u64 = |off: usize| u64::from_le_bytes(out.wide_slab[off..off + 8].try_into().unwrap());
    let read_u32 = |off: usize| u32::from_le_bytes(out.wide_slab[off..off + 4].try_into().unwrap());

    let (off0, ptr0, _, _) = layout.span_info(0).unwrap();
    for k in 0..4 {
        assert_eq!(read_u64(off0 + k * 8), a0[k]);
        assert_eq!(read_u64(off0 + (4 + k) * 8), b0[k]);
        assert_eq!(read_u64(off0 + (8 + k) * 8), out0.result()[k]);
        assert_eq!(read_u64(off0 + (12 + k) * 8), out0.slack()[k]);
    }
    for k in 0..5 {
        assert_eq!(read_u64(off0 + (16 + k) * 8), out0.quotient()[k]);
    }
    assert_eq!(read_u32(ptr0), 3);

    let (off1, ptr1, _, _) = layout.span_info(1).unwrap();
    for (k, &word) in b1.iter().enumerate() {
        assert_eq!(read_u64(off1 + k * 8), word);
        assert_eq!(read_u64(off1 + (4 + k) * 8), out1.result()[k]);
        assert_eq!(read_u64(off1 + (8 + k) * 8), out1.slack()[k]);
        assert_eq!(read_u64(off1 + (12 + k) * 8), out1.quotient()[k]);
    }
    assert_eq!(read_u32(ptr1), 9);

    let (off8, ptr8, _, _) = layout.span_info(8).unwrap();
    let q8 = out8.quotient();
    let s8 = out8.slack();
    assert_eq!(read_u64(off8 + 15 * 8), s8[3] | (q8[0] << 62));
    assert_eq!(read_u64(off8 + 16 * 8), (q8[0] >> 2) | (q8[1] << 62));
    assert_eq!(read_u64(off8 + 20 * 8), q8[4] >> 2);
    assert_eq!(read_u32(ptr8), 15);

    // Count mismatch, out-of-bounds cycle, forged pointer != cycle, and forged result all latch X_FAILURE_BIT.
    assert_eq!(
        plan.run_host(&events[..2]),
        Err(ReplayError::KernelFlags {
            flags: X_FAILURE_BIT
        })
    );
    let mut bad_cycle = events;
    bad_cycle[0] = XEventRecord::encode(64, 0, [10, 20, 30], d0, &old0).unwrap();
    assert_eq!(
        plan.run_host(&bad_cycle),
        Err(ReplayError::KernelFlags {
            flags: X_FAILURE_BIT
        })
    );
    let mut bad_ptr = events;
    bad_ptr[0].words[2] = 7; // pointer 7 != call cycle 3
    assert_eq!(
        plan.run_host(&bad_ptr),
        Err(ReplayError::KernelFlags {
            flags: X_FAILURE_BIT
        })
    );
    let mut bad_result = events;
    let mut forged_d0 = d0;
    forged_d0[0] ^= 1;
    bad_result[0] = XEventRecord::encode(3, 0, [10, 20, 30], forged_d0, &old0).unwrap();
    assert_eq!(
        plan.run_host(&bad_result),
        Err(ReplayError::KernelFlags {
            flags: X_FAILURE_BIT
        })
    );

    // Packing directly from Replayed FamilyHistory::Bigint streams enforces `cycle < active_rows`
    // and validates borrowed slice extents before crossing FFI.
    use super::x_ingress::HostReplayBigintStream;
    let cut_plan = XIngressPlan::for_cut(64, 16, counts).unwrap();
    let hdr_ok: [u32; 4] = [3, 10, 20, 30];
    let hdr_pad: [u32; 4] = [20, 10, 20, 30];
    let stream_ok = HostReplayBigintStream {
        cls: 0,
        old_stride: 12,
        headers: &hdr_ok,
        old_words: &old0,
        deltas: &d0,
    };
    let packed = cut_plan.pack_replay_host(&[stream_ok]).unwrap();
    assert_eq!(packed, [events[0]]);
    let stream_short = HostReplayBigintStream {
        old_words: &old0[..11],
        ..stream_ok
    };
    assert_eq!(
        cut_plan.pack_replay_host(&[stream_short]),
        Err(ReplayError::LaunchGeometry)
    );
    let stream_pad = HostReplayBigintStream {
        headers: &hdr_pad,
        ..stream_ok
    };
    assert_eq!(
        cut_plan.pack_replay_host(&[stream_pad]),
        Err(ReplayError::KernelFlags {
            flags: X_FAILURE_BIT
        })
    );
}

// keep: (c) single-store placement merge clears reused stale storage and validates native/family bounds
#[cfg(feature = "test-utils")]
#[test]
fn placement_merge_full_coverage_and_native_bounds() {
    use binary_jolt_arith::family::segments::Rect;

    use super::merge::{MergePlanError, PlacementMergePlan, PlacementSegment, SegmentSource};

    let log_t = 3;
    let sheets = 2;
    let native: Vec<[u64; 4]> = (0..8)
        .map(|r| [0x1111_0000 + r, 0x2222_0000 + r, 0x3333_0000 + r, 0])
        .collect();
    let family: Vec<u64> = (0..32).map(|i| 0xA5A5_0000_0000_0000 + i).collect();
    let contributions = [
        PlacementSegment {
            owner: "native_lo",
            rect: Rect {
                column: 0,
                row: 0,
                log_columns: 7,
                log_rows: 3,
            },
            source: SegmentSource::NativeWord,
        },
        PlacementSegment {
            owner: "family_split_sheet_and_word",
            rect: Rect {
                column: 128,
                row: 4,
                log_columns: 7,
                log_rows: 3,
            },
            source: SegmentSource::FamilyWords {
                word_offset: 0,
                bit_offset: 0,
                stride_words: 2,
            },
        },
        PlacementSegment {
            owner: "dummy_low_half",
            rect: Rect {
                column: 128,
                row: 0,
                log_columns: 5,
                log_rows: 2,
            },
            source: SegmentSource::DummyConstant {
                word: 0x0000_0000_DEAD_BEEF,
                bit_offset: 0,
            },
        },
        PlacementSegment {
            owner: "dummy_high_half",
            rect: Rect {
                column: 160,
                row: 0,
                log_columns: 5,
                log_rows: 2,
            },
            source: SegmentSource::DummyConstant {
                word: 0x0000_0000_CAFE_BABE,
                bit_offset: 0,
            },
        },
    ];
    let plan = PlacementMergePlan::compile(
        log_t,
        sheets,
        native.len() as u64,
        family.len() as u64,
        &contributions,
        true,
    )
    .unwrap();
    let mut merged = vec![[0xDEAD_BEEF_DEAD_BEEFu64; 4]; 16];
    plan.run_host_into(&mut merged, &native, &family).unwrap();

    for r in 0..8usize {
        assert_eq!(merged[r][0], native[r][0]);
        assert_eq!(merged[r][1], native[r][1]);
    }
    for row in &merged[..4] {
        assert_eq!(row[2], 0xCAFE_BABE_DEAD_BEEF);
        assert_eq!(row[3], 0);
    }
    for (local, row) in merged[4..12].iter().enumerate() {
        assert_eq!(row[2], family[local * 2]);
        assert_eq!(row[3], family[local * 2 + 1]);
    }
    for row in &merged[12..16] {
        assert_eq!(*row, [0; 4]);
    }

    assert!(matches!(
        PlacementMergePlan::compile(log_t, sheets, 4, family.len() as u64, &contributions, true),
        Err(MergePlanError::Truncation { owner: "native_lo" })
    ));
    assert!(matches!(
        plan.run_host_into(&mut merged, &native[..4], &family),
        Err(MergePlanError::Truncation { owner: "native" })
    ));
    assert!(matches!(
        plan.build_launch(1, 2, 3, plan.total_rows() + 1, 4, 8, 5, 32, 6),
        Err(MergePlanError::OutOfBounds { owner: "dest" })
    ));
    assert!(matches!(
        PlacementMergePlan::compile(log_t, sheets, 0, 0, &[], true),
        Err(MergePlanError::Gap {
            row_start: 0,
            word: 0,
            covered: 0,
            ..
        })
    ));
    let dup = [contributions[2], contributions[2]];
    assert!(matches!(
        PlacementMergePlan::compile(log_t, sheets, 8, 32, &dup, false),
        Err(MergePlanError::Overlap { word: 2, .. })
    ));
    assert!(matches!(
        PlacementMergePlan::compile(log_t, sheets, 8, 32, &contributions[2..3], true),
        Err(MergePlanError::Gap { word: 2, .. })
    ));
    assert!(matches!(
        PlacementMergePlan::compile(log_t, sheets, 8, 10, &contributions[1..2], false),
        Err(MergePlanError::Truncation { .. })
    ));

    // Short nonterminal cut emits canonical PAD bytecode indicators on [active_rows, sheet_rows)
    // and rejects a zero-filled suffix.
    use super::merge::{canonical_pad_words, NativeSuffix};
    use binary_jolt_arith::family::segments::Placement;
    use binary_jolt_arith::Layout;
    let pad_layout = Layout::new(8, 8, 0).unwrap();
    let pad_placement = Placement::new(&pad_layout, 3, &[]).unwrap();
    let pad_index = 19u64;
    let pad_words = canonical_pad_words(&pad_layout, 0, pad_index).unwrap();
    assert_ne!(pad_words, [0; 4]);
    let pad_plan = PlacementMergePlan::compile_admitted_placement(
        &pad_layout,
        &pad_placement,
        4,
        NativeSuffix::CanonicalPad { pad_index },
        4,
        0,
        &[],
    )
    .unwrap();
    let mut padded = vec![[0xDEAD_BEEF_DEAD_BEEFu64; 4]; 8];
    pad_plan
        .run_host_into(&mut padded, &native[..4], &[])
        .unwrap();
    for row in &padded[4..8] {
        assert_eq!(*row, pad_words);
    }
    let zero_suffix = PlacementMergePlan::compile(
        3,
        1,
        4,
        0,
        &[PlacementSegment {
            owner: "native_only_active",
            rect: Rect {
                column: 0,
                row: 0,
                log_columns: 8,
                log_rows: 2,
            },
            source: SegmentSource::NativeWord,
        }],
        true,
    )
    .unwrap();
    assert!(matches!(
        zero_suffix.validate_admitted_placement(
            &pad_layout,
            &pad_placement,
            4,
            NativeSuffix::CanonicalPad { pad_index },
        ),
        Err(MergePlanError::Gap { row_start: 4, .. })
    ));
    // Unchecked `NativeWord` suffix must NOT be accepted as canonical PAD on short cuts.
    let full_native_unchecked = PlacementMergePlan::compile(
        3,
        1,
        8,
        0,
        &[PlacementSegment {
            owner: "native_whole_sheet",
            rect: Rect {
                column: 0,
                row: 0,
                log_columns: 8,
                log_rows: 3,
            },
            source: SegmentSource::NativeWord,
        }],
        true,
    )
    .unwrap();
    assert!(matches!(
        full_native_unchecked.validate_admitted_placement(
            &pad_layout,
            &pad_placement,
            4,
            NativeSuffix::CanonicalPad { pad_index },
        ),
        Err(MergePlanError::Gap { row_start: 4, .. })
    ));
}

// keep: (a) Stage A runs production T26 resident replay with consistent cut/populations/merge/latch/empty-M and validates expected vs actual Manifest
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn stage_a_resident_preparation_and_manifest_capture() {
    use std::sync::Arc;

    use binary_jolt_arith::family::segments::Rect;
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_arith::{FamilyKind, TraceExponent};
    use binary_jolt_isa::{BigintFlavour, PortCall};
    use binary_jolt_kernels::source::layout::TraceLayout;
    use binary_jolt_prover::prover::{CpuBackend, ProvingBackend, SourceTicketBinding};
    use binary_jolt_prover::state::ProofScope;
    use binary_jolt_transcript::schedule::{Op, Schedule};
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::continuation::Continuation;
    use binary_jolt_verifier::key::{FamilyEntry, ProgramKey};
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
    use binary_jolt_verifier::snapshot::SnapshotIdentity;
    use binary_jolt_verifier::stages::memory::read::RamPortPlan;
    use binary_jolt_verifier::statement::{CheckedInputs, Statement};
    use binary_jolt_verifier::whir::WhirBits;
    use common::jolt_device::JoltDevice;
    use jolt_transcript::MAX_POW_BITS;

    use super::m_records::{
        MScatterPlan, RawReaderMask, EMPTY_M_REPLAY_MODE, M_CLASSES, M_STATUS_WORDS,
    };
    use super::merge::{
        MergePlanError, NativeSuffix, PlacementMergePlan, PlacementSegment, SegmentSource,
        WordSegment,
    };
    use super::x_ingress::{XIngressPlan, X_EVENT_WORDS, X_PORT_SIDE_WORDS};
    use super::{
        JointAbiError, MixedCut, MixedStreamAdmission, PlanBinding, PreparationError,
        ProofGeneration, ResidentAdapterSpec, ResidentContinuationSpec, ResidentMSpec,
        ResidentMergeSpec, ResidentReplaySpec, ResidentRowLease, ResidentSourceSpec,
        ResidentSourceTicket, ResidentXSpec, FRAGMENT_BOUNDARY_WORDS,
    };
    use crate::device::budget::{
        advice_slot_bytes, snapshot_slot_bytes, ContinuationPlanError, GraphId, GraphKeccak,
        GraphKind, GraphLaunch, GraphNode, Joint, MixedPlan, Rule49Bounds, Submission,
        DEVICE_BYTES, MAX_SOURCE_COPY_NODES, MEMORY_VALUE,
    };
    use crate::device::ffi::emulation;
    use crate::device::schedule::joint_abi::{CaptureTopology, JointInputAbi, ResidentWriter};
    use crate::device::schedule::ram::ports::indexed::replay::{Population, ReplayPlan};
    use crate::device::schedule::ram::ports::indexed::source::{Fragments, SourceRanges};
    use crate::device::schedule::{SchedulePlan, ScheduleStorage};
    use crate::device::whir::{rows_offset, ClaimedRows, FoldedWhirError};
    use crate::device::{GpuError, OpError, Shape};
    use crate::CudaBackend;

    // Pinned T26 mask-63 block VerifierPreprocessing + matching 2-cut [First, Last] stream.
    let full = Configuration::ALL_ON.with(Addon::Xbigint);
    let block_row = rows::scoped_eth_block_for(full, HashSuite::Sha3_256).unwrap();
    let block_adm = Admission::admit(DescriptorPolicy::release(), &block_row.encode()).unwrap();
    let block_key_bytes: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
    ));
    let block_key = ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        block_row.digest(),
        block_key_bytes,
        &block_adm,
    )
    .unwrap();
    let block_pp = Arc::new(VerifierPreprocessing::committed(block_key, (), &block_adm));
    let metadata = block_pp.program().metadata();

    let log_t = 26u32;
    let cycles = 1usize << log_t;
    let active_rows = 1024usize;
    let bits = 25usize;
    let mut m_counts = [0u64; M_CLASSES];
    m_counts[0] = 1;
    let mut x_counts = [0u64; 10];
    x_counts[0] = 1;
    let block_first = MixedCut {
        role: Role::First,
        interval: 0..(active_rows as u64),
        records: BigintHeader {
            counts: x_counts,
            integer_counts: m_counts,
        },
        loads: 0,
        stores: 0,
        short: 0,
        carryless: 0,
        gf: 0,
        sponge: 1,
        xor: 0,
    };
    let block_last = MixedCut {
        role: Role::Last,
        interval: (active_rows as u64)..(2 * active_rows as u64),
        ..block_first.clone()
    };
    let cut_plan = MixedPlan::declare(&block_pp, &block_first).unwrap();
    let block_stream = vec![block_first.clone(), block_last];

    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32 << 20,
        max_output_size: 80,
        stack_size: 32 << 20,
        heap_size: 1536 << 20,
        program_size: Some(8_u64 << metadata.geometry.log_image_words()),
    })
    .unwrap();
    let registers = vec![0; metadata.profile.configuration().register_count()];
    let snapshot = SnapshotIdentity::new(5, [0; 32], None).unwrap();
    let pad_pc = metadata.pad_pc().unwrap();
    let statement = Statement {
        device: JoltDevice {
            memory_layout,
            ..JoltDevice::default()
        },
        continuation: Some(Continuation::First {
            pc_in: metadata.entry_pc,
            t_c: active_rows as u64,
            pc_out: metadata.entry_pc,
            r_out: registers,
            snapshot_out: snapshot,
        }),
    };
    let exponents: Vec<u8> = FamilyEntry::exponent_slots(&metadata.families)
        .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
            Some(FamilyKind::Keccak) if slot == 1 => cut_plan.wire[2],
            _ => 0,
        })
        .collect();
    let checked = CheckedInputs::of_untrusted_advice_header(
        &block_pp,
        &statement,
        TraceExponent::literal::<26>(),
        bits as u8,
        &exponents,
        pad_pc,
    )
    .unwrap()
    .with_key_bigint_counts(block_first.records)
    .unwrap();
    let port_plan = checked.port_plan();
    let port_families = checked.port_families();
    // Exact ReplayPlan populations matching block_first: 1 non-XOR Sponge + 1 Xbigint class-0 MulMod.
    let sponge_id = RamPortPlan::keccak_family(KeccakPartition::Sponge);
    let bigint0_id = RamPortPlan::family(PortCall::Bigint(BigintFlavour::from_index(0).unwrap()));
    let populations: Vec<_> = port_plan
        .families()
        .iter()
        .enumerate()
        .flat_map(|(family, f)| {
            let first = f.lowering.active_flavours().next();
            let wants_one = f.id == sponge_id || f.id == bigint0_id;
            f.lowering.active_flavours().map(move |flag| Population {
                family,
                flag,
                live: usize::from(wants_one && Some(flag) == first),
            })
        })
        .collect();
    let replay_plan = ReplayPlan::new(log_t, bits, port_plan, port_families, &populations).unwrap();
    assert_eq!(replay_plan.counts().groups as u64, cut_plan.ports.groups);
    assert_eq!(
        replay_plan.counts().occurrences as u64,
        cut_plan.ports.occurrences
    );
    assert_eq!(replay_plan.counts().writers as u64, cut_plan.ports.writes);
    let mut bad_records = block_first.records;
    bad_records.counts[0] = 2;
    let bad_checked = CheckedInputs::of_untrusted_advice_header(
        &block_pp,
        &statement,
        TraceExponent::literal::<26>(),
        bits as u8,
        &exponents,
        pad_pc,
    )
    .unwrap()
    .with_key_bigint_counts(bad_records)
    .unwrap();
    let bad_populations: Vec<_> = bad_checked
        .port_plan()
        .families()
        .iter()
        .enumerate()
        .flat_map(|(family, f)| {
            let first = f.lowering.active_flavours().next();
            let live_for_first = if f.id == sponge_id {
                1
            } else if f.id == bigint0_id {
                2
            } else {
                0
            };
            f.lowering.active_flavours().map(move |flag| Population {
                family,
                flag,
                live: if Some(flag) == first {
                    live_for_first
                } else {
                    0
                },
            })
        })
        .collect();
    let bad_replay_plan = ReplayPlan::new(
        log_t,
        bits,
        bad_checked.port_plan(),
        bad_checked.port_families(),
        &bad_populations,
    )
    .unwrap();

    let (port_calls, post_words) = replay_plan.call_extents();
    let tape_words = replay_plan.counts().occurrences as u64;
    let prefix_entries = Fragments::new(block_first.interval.clone(), log_t)
        .unwrap()
        .prefix_entries(&replay_plan);
    assert_eq!(port_calls, 2);

    let m_plan =
        MScatterPlan::new(cycles, active_rows, m_counts, RawReaderMask::default()).unwrap();
    let bad_m_rows_plan =
        MScatterPlan::new(cycles, active_rows - 1, m_counts, RawReaderMask::default()).unwrap();
    let x_plan = XIngressPlan::for_cut(cycles as u64, active_rows as u64, x_counts).unwrap();
    let bad_x_rows_plan = XIngressPlan::new(cycles as u64, x_counts).unwrap();
    let fam_layout = cut_plan.joint.families.layout();
    let fam_placement = cut_plan.joint.families.placement();
    // Bit-pack admitted family rects by height so every admitted rect is backed by live family words.
    let pack_family_sources = |rects: &[Rect]| -> (u64, Vec<SegmentSource>) {
        let mut open_buckets: [(u64, u32); 28] = [(0, 64); 28];
        let mut word_len = 0u64;
        let sources = rects
            .iter()
            .map(|rect| {
                let width = 1usize << rect.log_columns;
                let height = 1u64 << rect.log_rows;
                if width < 64 {
                    let bucket = &mut open_buckets[rect.log_rows as usize];
                    if bucket.1 + (width as u32) > 64 {
                        bucket.0 = word_len;
                        bucket.1 = 0;
                        word_len += height;
                    }
                    let src = SegmentSource::FamilyWords {
                        word_offset: bucket.0,
                        bit_offset: bucket.1,
                        stride_words: 1,
                    };
                    bucket.1 += width as u32;
                    src
                } else {
                    let stride = (width / 64) as u32;
                    let off = word_len;
                    word_len += height * u64::from(stride);
                    SegmentSource::FamilyWords {
                        word_offset: off,
                        bit_offset: 0,
                        stride_words: stride,
                    }
                }
            })
            .collect();
        (word_len, sources)
    };
    let (family_word_len, family_sources) = pack_family_sources(fam_placement.rects());
    let pad_index = metadata.pad_index.unwrap();
    let merge_plan = PlacementMergePlan::compile_admitted_placement(
        fam_layout,
        fam_placement,
        active_rows as u64,
        NativeSuffix::CanonicalPad { pad_index },
        active_rows as u64,
        family_word_len,
        &family_sources,
    )
    .unwrap();
    // Zero-filled suffix merge (wrong pad_index = 0 instead of metadata.pad_index) must be rejected.
    let zero_pad_merge = PlacementMergePlan::compile_admitted_placement(
        fam_layout,
        fam_placement,
        active_rows as u64,
        NativeSuffix::CanonicalPad { pad_index: 0 },
        active_rows as u64,
        family_word_len,
        &family_sources,
    )
    .unwrap();
    // Sparse native merge (single native row at 1023, rows 0..1023 zero-filled) must be rejected.
    let sparse_native_merge = PlacementMergePlan::compile(
        log_t,
        1,
        active_rows as u64,
        family_word_len.max(2),
        &[
            PlacementSegment {
                owner: "native_last_row_only",
                rect: Rect {
                    column: 0,
                    row: (active_rows - 1) as u64,
                    log_columns: 8,
                    log_rows: 0,
                },
                source: SegmentSource::NativeWord,
            },
            PlacementSegment {
                owner: "family_one_row",
                rect: Rect {
                    column: 0,
                    row: active_rows as u64,
                    log_columns: 8,
                    log_rows: 0,
                },
                source: SegmentSource::FamilyWords {
                    word_offset: 0,
                    bit_offset: 0,
                    stride_words: 4,
                },
            },
        ],
        true,
    )
    .unwrap();
    let small_merge_plan = PlacementMergePlan::compile(
        10,
        1,
        active_rows as u64,
        1,
        &[PlacementSegment {
            owner: "native_small",
            rect: Rect {
                column: 0,
                row: 0,
                log_columns: 8,
                log_rows: 10,
            },
            source: SegmentSource::NativeWord,
        }],
        true,
    )
    .unwrap();

    let mut shape = Shape::new(log_t, 1, Vec::new());
    let _nonzero_pad = shape.table::<u64>(32, 0..=8).unwrap();
    let replay_layout = Arc::new(replay_plan.declare(&mut shape, MEMORY_VALUE + 1).unwrap());
    let bad_replay_layout = Arc::new(
        bad_replay_plan
            .declare(&mut shape, MEMORY_VALUE + 1)
            .unwrap(),
    );
    let fault_id = replay_layout.fault_table();
    let storage = ScheduleStorage::declare(&mut shape, 8, 64).unwrap();
    let boundaries_id = shape
        .table::<u64>(2 * FRAGMENT_BOUNDARY_WORDS, 0..=8)
        .unwrap();
    let prefixes_id = shape.table::<u32>(prefix_entries, 0..=8).unwrap();
    let tape_id = shape.table::<u64>(tape_words as usize, 0..=8).unwrap();
    let ports_id = shape.table::<u64>(3 * port_calls as usize, 0..=8).unwrap();
    let posts_id = shape.table::<u64>(post_words as usize, 0..=8).unwrap();
    let incoming_id = shape.table(1, 0..=8).unwrap();
    let index_id = shape.table::<u32>(cycles, 0..=8).unwrap();
    let ram_id = shape.table(cycles / 2, 0..=8).unwrap();
    let word_ids: Vec<_> = (0..TraceLayout::TRACE_WORDS + TraceLayout::DELAYED_WORDS)
        .map(|_| shape.table::<u64>(cycles, 0..=8).unwrap())
        .collect();
    let original_id = shape.table::<u64>(4 * cycles, 0..=8).unwrap();
    let text_id = shape.table::<u64>(8, 0..=8).unwrap();
    let m_class_id = shape.table::<u8>(8, 0..=8).unwrap();
    let m_slab_id = shape.table::<u8>(m_plan.slab_bytes(), 0..=8).unwrap();
    let m_tiles_id = shape.table::<u64>(m_plan.tile_words(), 0..=8).unwrap();
    let m_status_id = shape.table::<u64>(M_STATUS_WORDS, 0..=8).unwrap();
    let x_events_id = shape.table::<u64>(X_EVENT_WORDS, 0..=8).unwrap();
    let x_wide_id = shape.table::<u8>(x_plan.wide_bytes(), 0..=8).unwrap();
    let x_ports_id = shape.table::<u64>(X_PORT_SIDE_WORDS, 0..=8).unwrap();
    let x_tiles_id = shape
        .table::<u32>(x_plan.tile_count_words(), 0..=8)
        .unwrap();
    let segs_id = shape
        .table::<WordSegment>(merge_plan.segments().len(), 0..=8)
        .unwrap();
    let offs_id = shape
        .table::<u32>(merge_plan.group_offsets().len(), 0..=8)
        .unwrap();
    let native_rows_id = shape.table::<[u64; 4]>(active_rows, 0..=8).unwrap();
    let family_words_id = shape.table::<u64>(family_word_len as usize, 0..=8).unwrap();
    let nonce_id = shape.table::<u64>(2, 0..=8).unwrap();
    let other_latch_id = shape.table::<u32>(1, 0..=8).unwrap();
    let writer_id = shape.table::<u64>(32, 0..=8).unwrap();
    let adv_region = advice_region(4_096);
    let adv_slot = advice_slot_bytes(adv_region).unwrap();
    let advice_id = shape.table::<u8>(adv_slot as usize, 0..=8).unwrap();
    let snap_slot = snapshot_slot_bytes(5).unwrap();
    let snap_out_id = shape.table::<u8>(snap_slot as usize, 0..=8).unwrap();

    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let ctx = session.context();
    let whir_rows_off = rows_offset(&ctx.device().plan, cycles).unwrap();
    let proof = ProofScope::issue().unwrap();

    let expected_binding = SourceTicketBinding::from_checked(&checked).unwrap();
    let bad_x_binding = SourceTicketBinding::from_checked(&bad_checked).unwrap();
    assert_ne!(expected_binding, bad_x_binding);
    // Production resident ticket specification using ONLY public TableIds and public APIs.
    let make_spec = |layout_generation: u64,
                     bounds: Rule49Bounds,
                     with_m: bool,
                     with_x: bool,
                     with_merge: bool| ResidentSourceSpec {
        plan: PlanBinding {
            layout_generation,
            suite: HashSuite::Sha3_256,
            program_digest: cut_plan.program,
            key_digest: cut_plan.key,
            role: Role::First,
            log_t,
            committed_sheets: 1,
            final_pc: pad_pc,
            snapshot_in_log_words: None,
            snapshot_out_log_words: Some(5),
        },
        bounds,
        mixed_stream: MixedStreamAdmission {
            preprocessing: Arc::clone(&block_pp),
            cuts: block_stream.clone(),
            cut_index: 0,
        },
        adapter: ResidentAdapterSpec {
            source_copy_nodes: 2,
            warm_control_bytes: 1_024,
            x_control_bytes: 664,
            ranges: SourceRanges {
                rows: block_first.interval.clone(),
                tape: 0..tape_words,
                ports: 0..port_calls,
                posts: 0..post_words,
                x32: 0,
            },
            boundaries: boundaries_id,
            boundary_words: 2 * FRAGMENT_BOUNDARY_WORDS,
            producer_events: vec![0x1000],
            tape: (0, Some((tape_id, tape_words as usize))),
            overflow: (tape_words, None),
            ports: (0, Some((ports_id, 3 * port_calls as usize))),
            posts: (0, Some((posts_id, post_words as usize))),
            prefixes: prefixes_id,
            prefix_entries,
            incoming_table: incoming_id,
            incoming_len: 1,
            incoming_words: 2,
            common_replay_mode: 0,
            m_plan: Some(m_plan.clone()),
            x_plan: Some(x_plan.clone()),
            merge_plan: Some(merge_plan.clone()),
        },
        writer_output: writer_id,
        writer_output_bytes: 256,
        continuation: Some(ResidentContinuationSpec {
            role: Role::First,
            advice: Some((adv_region, advice_id)),
            snapshot_in: None,
            snapshot_out: Some((5, snap_out_id)),
            worker_auth_bytes: 0,
        }),
        raw_readers: RawReaderMask::default(),
        replay: ResidentReplaySpec {
            layout: Arc::clone(&replay_layout),
            proof,
            cut: 1,
            statement_digest: expected_binding.statement_digest,
            descriptor_digest: expected_binding.descriptor_digest,
            incoming_digest: [4; 32],
            lowest_address: metadata.lowest_address,
            address_bits: bits as u32,
            ram: ram_id,
            index: index_id,
            words: word_ids.clone(),
            original: original_id,
            text: text_id,
            text_words: 8,
            pad_index,
            pad_fall: pad_pc,
            pos_start: 0,
            patches: None,
        },
        m: with_m.then_some(ResidentMSpec {
            class_table: m_class_id,
            class_table_len: 8,
            slab: m_slab_id,
            raw_alias: None,
            tiles: m_tiles_id,
            status: m_status_id,
        }),
        x: with_x.then_some(ResidentXSpec {
            events_scratch: x_events_id,
            wide_slab: x_wide_id,
            port_side: x_ports_id,
            tile_counts: x_tiles_id,
        }),
        merge: with_merge.then_some(ResidentMergeSpec {
            segments: segs_id,
            group_offsets: offs_id,
            native_rows: Some((native_rows_id, active_rows)),
            family_words: Some((family_words_id, family_word_len as usize)),
        }),
    };
    let make_ticket = |layout_generation: u64,
                       bounds: Rule49Bounds,
                       with_m: bool,
                       with_x: bool,
                       with_merge: bool| {
        ResidentSourceTicket::from_resident(
            ctx,
            make_spec(layout_generation, bounds, with_m, with_x, with_merge),
        )
        .unwrap()
    };

    let ok_bounds = Rule49Bounds {
        overhead: 768 << 20,
        free: DEVICE_BYTES,
        measured: DEVICE_BYTES - 1,
    };

    // CpuBackend refuses production tickets issued via `session.issue_resident_ticket`.
    let cpu_ticket = session
        .issue_resident_ticket(make_spec(1, ok_bounds, true, true, true))
        .unwrap();
    assert!(CpuBackend.prepare_resident_source(cpu_ticket).is_err());

    // Refuses RAM base mismatch (0 vs pinned metadata.lowest_address), M/X binding mismatch,
    // snapshot geometry mismatch (exponent 8 vs checked 5), and replay/pad/stage mismatches.
    let mut bad_base = make_ticket(1, ok_bounds, true, true, true);
    bad_base.replay.lowest_address = 0;
    assert!(matches!(
        bad_base.verify_binding(expected_binding),
        Err(PreparationError::ForeignTicket)
    ));
    assert!(matches!(
        session.prepare_resident_cut(bad_base),
        Err(PreparationError::Envelope { .. })
    ));
    assert!(matches!(
        make_ticket(1, ok_bounds, true, true, true).verify_binding(bad_x_binding),
        Err(PreparationError::ForeignTicket)
    ));
    let mut bad_snap_spec = make_spec(1, ok_bounds, true, true, true);
    bad_snap_spec.continuation.as_mut().unwrap().snapshot_out = Some((8, snap_out_id));
    assert!(matches!(
        ResidentSourceTicket::from_resident(ctx, bad_snap_spec),
        Err(PreparationError::Abi(JointAbiError::ContinuationMismatch))
    ));
    let mut bad_snap_plan = make_ticket(1, ok_bounds, true, true, true);
    bad_snap_plan.plan.snapshot_out_log_words = Some(8);
    assert!(matches!(
        session.prepare_resident_cut(bad_snap_plan),
        Err(PreparationError::Abi(JointAbiError::ContinuationMismatch))
    ));
    let mut bad_pop = make_ticket(1, ok_bounds, true, true, true);
    bad_pop.replay.layout = Arc::clone(&bad_replay_layout);
    assert!(matches!(
        session.prepare_resident_cut(bad_pop),
        Err(PreparationError::Envelope { .. })
    ));
    let mut bad_pad = make_ticket(1, ok_bounds, true, true, true);
    bad_pad.replay.pad_index = pad_index ^ 1;
    assert!(matches!(
        session.prepare_resident_cut(bad_pad),
        Err(PreparationError::Envelope { .. })
    ));
    let mut bad_pad_fall = make_ticket(1, ok_bounds, true, true, true);
    bad_pad_fall.replay.pad_fall = pad_pc ^ 4;
    assert!(matches!(
        session.prepare_resident_cut(bad_pad_fall),
        Err(PreparationError::Envelope { .. })
    ));
    // Terminal short cut derives expected pad_index from checked final_pc (never trusting caller pad_index).
    let mut bad_term_pc = make_ticket(1, ok_bounds, true, true, true);
    bad_term_pc.plan.role = Role::Last;
    bad_term_pc.plan.final_pc = metadata.entry_pc + 1;
    bad_term_pc.mixed_stream.cut_index = 1;
    bad_term_pc.adapter.ranges.rows = block_stream[1].interval.clone();
    assert!(matches!(
        session.prepare_resident_cut(bad_term_pc),
        Err(PreparationError::Envelope { .. })
    ));
    let mut bad_term_pad = make_ticket(1, ok_bounds, true, true, true);
    bad_term_pad.plan.role = Role::Last;
    bad_term_pad.plan.final_pc = metadata.entry_pc;
    bad_term_pad.mixed_stream.cut_index = 1;
    bad_term_pad.adapter.ranges.rows = block_stream[1].interval.clone();
    bad_term_pad.adapter.merge_plan = Some(
        PlacementMergePlan::compile_admitted_placement(
            fam_layout,
            fam_placement,
            active_rows as u64,
            NativeSuffix::CanonicalPad {
                pad_index: metadata.grid().index_of(metadata.entry_pc).unwrap(),
            },
            active_rows as u64,
            family_word_len,
            &family_sources,
        )
        .unwrap(),
    );
    bad_term_pad.replay.pad_index = metadata.grid().index_of(metadata.entry_pc).unwrap() ^ 1;
    bad_term_pad.replay.pad_fall = metadata.entry_pc;
    assert!(matches!(
        session.prepare_resident_cut(bad_term_pad),
        Err(PreparationError::Envelope { .. })
    ));
    // Zero-X admission (x_plan: None) still validates replay Bigint class counts against [0; 10].
    let mut zero_x_live_replay = make_ticket(1, ok_bounds, true, false, true);
    zero_x_live_replay.mixed_stream.cuts[0].records.counts = [0; 10];
    zero_x_live_replay.adapter.x_plan = None;
    let zero_x_cut_plan =
        MixedPlan::declare(&block_pp, &zero_x_live_replay.mixed_stream.cuts[0]).unwrap();
    let (zero_x_fam_len, zero_x_fam_sources) =
        pack_family_sources(zero_x_cut_plan.joint.families.placement().rects());
    zero_x_live_replay.adapter.merge_plan = Some(
        PlacementMergePlan::compile_admitted_placement(
            zero_x_cut_plan.joint.families.layout(),
            zero_x_cut_plan.joint.families.placement(),
            active_rows as u64,
            NativeSuffix::CanonicalPad { pad_index },
            active_rows as u64,
            zero_x_fam_len,
            &zero_x_fam_sources,
        )
        .unwrap(),
    );
    assert!(matches!(
        session.prepare_resident_cut(zero_x_live_replay),
        Err(PreparationError::Envelope {
            reason: "ReplayPlan Bigint class counts disagree with admitted cut"
        })
    ));
    let mut bad_m_rows = make_ticket(1, ok_bounds, true, true, true);
    bad_m_rows.adapter.m_plan = Some(bad_m_rows_plan);
    assert!(matches!(
        session.prepare_resident_cut(bad_m_rows),
        Err(PreparationError::Envelope { .. })
    ));
    let mut bad_x_rows = make_ticket(1, ok_bounds, true, true, true);
    bad_x_rows.adapter.x_plan = Some(bad_x_rows_plan);
    assert!(matches!(
        session.prepare_resident_cut(bad_x_rows),
        Err(PreparationError::Envelope { .. })
    ));
    let mut empty_m_unarmed = make_ticket(1, ok_bounds, false, true, true);
    empty_m_unarmed.mixed_stream.cuts[0].records.integer_counts = [0; M_CLASSES];
    empty_m_unarmed.adapter.m_plan = None;
    assert!(matches!(
        session.prepare_resident_cut(empty_m_unarmed),
        Err(PreparationError::Envelope { .. })
    ));
    let mut live_m_armed = make_ticket(1, ok_bounds, true, true, true);
    live_m_armed.adapter.common_replay_mode = EMPTY_M_REPLAY_MODE;
    assert!(matches!(
        session.prepare_resident_cut(live_m_armed),
        Err(PreparationError::Envelope { .. })
    ));
    for (with_m, with_x, with_merge) in [
        (false, true, true),
        (true, false, true),
        (true, true, false),
    ] {
        assert!(matches!(
            session.prepare_resident_cut(make_ticket(1, ok_bounds, with_m, with_x, with_merge)),
            Err(PreparationError::Envelope { .. })
        ));
    }
    // Rejects wrong-PAD / zero-filled suffix, sparse native merge, omitted family rects, and undersized destination.
    let mut bad_pad_merge = make_ticket(1, ok_bounds, true, true, true);
    bad_pad_merge.adapter.merge_plan = Some(zero_pad_merge);
    assert!(matches!(
        session.prepare_resident_cut(bad_pad_merge),
        Err(PreparationError::Merge(MergePlanError::Gap { .. }))
    ));
    let mut sparse_merge = make_ticket(1, ok_bounds, true, true, true);
    sparse_merge.adapter.merge_plan = Some(sparse_native_merge);
    assert!(matches!(
        session.prepare_resident_cut(sparse_merge),
        Err(PreparationError::Merge(MergePlanError::Gap {
            row_start: 0,
            ..
        }))
    ));
    let mut missing_family = make_ticket(1, ok_bounds, true, true, true);
    missing_family.adapter.merge_plan = Some(
        PlacementMergePlan::compile(
            log_t,
            1,
            active_rows as u64,
            1,
            &[PlacementSegment {
                owner: "native_all_cols",
                rect: Rect {
                    column: 0,
                    row: 0,
                    log_columns: 8,
                    log_rows: 10,
                },
                source: SegmentSource::NativeWord,
            }],
            true,
        )
        .unwrap(),
    );
    assert!(matches!(
        session.prepare_resident_cut(missing_family),
        Err(PreparationError::Merge(MergePlanError::Gap { .. }))
    ));
    let mut small_merge = make_ticket(1, ok_bounds, true, true, true);
    small_merge.adapter.merge_plan = Some(small_merge_plan);
    assert!(matches!(
        session.prepare_resident_cut(small_merge),
        Err(PreparationError::Merge(MergePlanError::OutOfBounds {
            owner: "dest"
        }))
    ));

    // Refuses mixed-stream cut mismatch, tight device fit bounds, and copy-node overflow.
    let mut wrong_cut = make_ticket(1, ok_bounds, true, true, true);
    wrong_cut.mixed_stream.cut_index = 1;
    assert!(matches!(
        session.prepare_resident_cut(wrong_cut),
        Err(PreparationError::Envelope { .. })
    ));
    let tight_bounds = Rule49Bounds {
        overhead: 768 << 20,
        free: 20 << 30,
        measured: 19 << 30,
    };
    assert!(matches!(
        session.prepare_resident_cut(make_ticket(1, tight_bounds, true, true, true)),
        Err(PreparationError::Continuation(
            ContinuationPlanError::Capacity(Refusal::Exceeds { .. })
        ))
    ));
    let mut bad_nodes = make_ticket(1, ok_bounds, true, true, true);
    bad_nodes.adapter.source_copy_nodes = MAX_SOURCE_COPY_NODES + 1;
    assert!(matches!(
        session.prepare_resident_cut(bad_nodes),
        Err(PreparationError::Envelope { .. })
    ));

    // Real full T26 Stage A preparation via production `session.issue_resident_ticket` + `prepare_resident_source`.
    let replay_calls_before = emulation::calls();
    let ticket = session
        .issue_resident_ticket(make_spec(7, ok_bounds, true, true, true))
        .unwrap();
    assert_eq!(ticket.binding(), expected_binding);
    assert_ne!(ticket.binding(), bad_x_binding);
    let mut wrong_tc_binding = expected_binding;
    wrong_tc_binding.continuation_t_c = Some(cycles as u64);
    assert_ne!(ticket.binding(), wrong_tc_binding);
    let handle = session.prepare_resident_source(ticket).unwrap();
    assert!(emulation::calls() > replay_calls_before);
    let lease1 = handle.downcast::<ResidentRowLease>().unwrap();
    assert_eq!(lease1.raw_m_bytes(), 0);
    assert!(lease1.retained_count() >= 14);
    assert!(lease1.replayed().family(0).is_ok());
    assert!(lease1.verify_context(ctx).is_ok());
    // Manifest views and failure latch are derived directly from the retained WHIR, replay, M, and X claims.
    let derived_views = lease1.abi().views();
    assert_eq!(derived_views.committed_rows.offset, whir_rows_off);
    assert_eq!(
        derived_views.bytecode_indices.offset,
        ctx.device().plan.tables[index_id.index].offset
    );
    for (view, id) in derived_views.expanded_words.iter().zip(&word_ids) {
        assert_eq!(view.offset, ctx.device().plan.tables[id.index].offset);
    }
    assert_eq!(
        lease1.abi().writer().failure_latch.offset,
        ctx.device().plan.tables[fault_id.index].offset
    );
    // Failure latch, replay tables, writer output, and continuation slots stay exclusively retained while lease1 is live.
    assert!(matches!(
        ctx.reserve(fault_id, 1 + 128),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        ctx.reserve(index_id, cycles),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        ctx.reserve(word_ids[TraceLayout::inc_word()], cycles),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        ctx.reserve(writer_id, 32),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        ctx.reserve(advice_id, adv_slot as usize),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        ctx.reserve(snap_out_id, snap_slot as usize),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));

    // Zero-difficulty grind is pruned with ZERO FFI calls; nonzero requires the lease's retained latch.
    let mut builder = Schedule::builder(1, 0, 1);
    builder.push(Op::Grind { bits: 0, nonce: 0 }).unwrap();
    let sched_zero = SchedulePlan::with_storage(storage, builder.build(None).unwrap()).unwrap();
    assert_eq!(sched_zero.grind_bits(), [0u32; 0]);
    let prepared = sched_zero.prepare(ctx).unwrap();
    let nonce_tbl = ctx.reserve(nonce_id, 2).unwrap();
    let other_latch = ctx.reserve(other_latch_id, 1).unwrap();
    let before = emulation::calls();
    assert_eq!(
        lease1
            .submit_joint_grind(
                &prepared,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
            .unwrap(),
        0
    );
    assert_eq!(emulation::calls(), before);
    for (bits_arg, nonce_ptr, latch_ptr, bit_arg) in [
        (
            4,
            std::ptr::null_mut(),
            lease1.failure_latch().device_mut(),
            1,
        ),
        (4, nonce_tbl.device_mut(), std::ptr::null_mut(), 1),
        (4, nonce_tbl.device_mut(), other_latch.device_mut(), 1),
        (
            4,
            nonce_tbl.device_mut(),
            lease1.failure_latch().device_mut(),
            0,
        ),
        (
            MAX_POW_BITS + 1,
            nonce_tbl.device_mut(),
            lease1.failure_latch().device_mut(),
            1,
        ),
    ] {
        assert!(lease1
            .submit_joint_grind(
                &prepared,
                bits_arg,
                nonce_ptr,
                latch_ptr,
                bit_arg,
                std::ptr::null_mut(),
            )
            .is_err());
    }
    assert!(lease1
        .submit_joint_grind(
            &prepared,
            4,
            nonce_tbl.device_mut(),
            lease1.failure_latch().device_mut(),
            1,
            std::ptr::null_mut(),
        )
        .is_ok());
    assert!(emulation::calls() > before);
    drop((nonce_tbl, other_latch));

    // Canonical Joint::windows + expected-vs-actual Manifest::verify in submit_joint_graph.
    let joint = cut_plan.joint_jobs(4, 4, 2);
    assert_eq!(joint.k, Some(GraphKeccak::Shared));
    let budget = joint.fused_budget(6).unwrap();
    let build_joint_submissions = |j: Joint| {
        let mut nodes = Vec::new();
        let mut prev = None;
        for id in j.jobs().unwrap() {
            let mut after: Vec<_> = prev.into_iter().collect();
            if id.op == "bytecode.equality" {
                nodes.push(GraphNode {
                    id: GraphId::WEIGHTS_CLEAR,
                    owner: "joint",
                    kind: GraphKind::Memset,
                    after: after.clone(),
                });
            } else if id.op == "bytecode.scatter" {
                after.push(GraphId::WEIGHTS_CLEAR);
            }
            nodes.push(GraphNode {
                id,
                owner: "joint",
                kind: GraphKind::JointKernel,
                after,
            });
            prev = Some(id);
        }
        vec![Submission {
            stream: 1,
            kind: GraphLaunch::Captured,
            nodes: vec![
                GraphNode {
                    id: GraphId::new("outer.row", 0),
                    owner: "outer",
                    kind: GraphKind::Kernel,
                    after: Vec::new(),
                },
                GraphNode {
                    id: GraphId::new("joint.child", 0),
                    owner: "joint",
                    kind: GraphKind::Child(nodes),
                    after: vec![GraphId::new("outer.row", 0)],
                },
            ],
        }]
    };
    let make_topology =
        |ticks: Vec<u64>, hosted: Vec<u16>, submissions: Vec<Submission>| CaptureTopology {
            route: 1,
            parameters: [3; 32],
            version: 4,
            launch_abi: 1,
            schedule_digest: [9; 32],
            slots: vec![0, 1],
            levels: vec![(10, 4)],
            presence: 0b11,
            slices: vec![1],
            ticks,
            degrees: vec![3, 2],
            joint: Some((joint, hosted)),
            budget,
            api_calls: 4,
            submissions,
        };
    let hosted_a = vec![19, 20, 23];
    let hosted_b = vec![19, 20, 24];
    let subs = build_joint_submissions(joint);
    let topo_a = make_topology(vec![0b101], hosted_a.clone(), subs.clone());
    let actual_a = lease1.abi().expected_manifest(&topo_a).unwrap();
    let m1 = lease1.abi().verify_manifest(&topo_a, &actual_a).unwrap();
    assert_eq!(m1.key.windows, Some(joint.windows(&hosted_a).unwrap()));
    let key1 = prepared.manifest_graph_key(&m1, &[8]);
    assert_eq!(
        lease1
            .submit_joint_graph(
                &prepared,
                &topo_a,
                &actual_a,
                &[8],
                std::ptr::null_mut(),
                || { Ok(0) }
            )
            .unwrap(),
        0
    );
    // Divergent actual manifest (tampered windows or dropped node), invalid Joint, or role mismatch rejected.
    let mut tampered = actual_a.clone();
    tampered.key.windows = None;
    assert!(matches!(
        lease1.submit_joint_graph(
            &prepared,
            &topo_a,
            &tampered,
            &[8],
            std::ptr::null_mut(),
            || Ok(0),
        ),
        Err(PreparationError::Abi(JointAbiError::InvalidManifest))
    ));
    let mut bad_joint_topo = topo_a.clone();
    bad_joint_topo.joint = Some((
        Joint {
            ports: false,
            ..joint
        },
        hosted_a.clone(),
    ));
    assert!(matches!(
        lease1.submit_joint_graph(
            &prepared,
            &bad_joint_topo,
            &actual_a,
            &[8],
            std::ptr::null_mut(),
            || Ok(0),
        ),
        Err(PreparationError::Abi(JointAbiError::InvalidManifest))
    ));
    let mut bad_role_topo = topo_a.clone();
    bad_role_topo.joint = Some((
        Joint {
            role: Role::Last,
            ..joint
        },
        hosted_a.clone(),
    ));
    assert!(matches!(
        lease1.submit_joint_graph(
            &prepared,
            &bad_role_topo,
            &actual_a,
            &[8],
            std::ptr::null_mut(),
            || Ok(0),
        ),
        Err(PreparationError::Abi(JointAbiError::InvalidManifest))
    ));

    // Double-claim while lease1 is live fails on both retained replay tables and WHIR workspace.
    assert!(matches!(
        session.issue_resident_ticket(make_spec(7, ok_bounds, true, true, true)),
        Err(PreparationError::Gpu(GpuError::Op(OpError::Taken { .. })))
    ));
    assert!(matches!(
        ClaimedRows::claim(ctx.whir_workspace(), cycles),
        Err(FoldedWhirError::Claimed)
    ));

    // Next generation reuses key1; changes to hosted/difficulty/ticks invalidate key1.
    let gen1 = lease1.generation();
    drop(lease1);
    let lease2 = session
        .prepare_resident_cut(make_ticket(7, ok_bounds, true, true, true))
        .unwrap();
    assert_eq!(lease2.generation(), ProofGeneration(gen1.0 + 1));
    let actual_a2 = lease2.abi().expected_manifest(&topo_a).unwrap();
    assert_eq!(
        prepared.manifest_graph_key(
            &lease2.abi().verify_manifest(&topo_a, &actual_a2).unwrap(),
            &[0, 8],
        ),
        key1
    );
    let topo_b = make_topology(vec![0b101], hosted_b, subs.clone());
    let actual_b = lease2.abi().expected_manifest(&topo_b).unwrap();
    assert_ne!(
        prepared.manifest_graph_key(
            &lease2.abi().verify_manifest(&topo_b, &actual_b).unwrap(),
            &[8],
        ),
        key1
    );
    assert_ne!(
        prepared.manifest_graph_key(
            &lease2.abi().verify_manifest(&topo_a, &actual_a2).unwrap(),
            &[12],
        ),
        key1
    );
    let topo_ticks = make_topology(vec![0b111], hosted_a, subs);
    let actual_ticks = lease2.abi().expected_manifest(&topo_ticks).unwrap();
    assert_ne!(
        prepared.manifest_graph_key(
            &lease2
                .abi()
                .verify_manifest(&topo_ticks, &actual_ticks)
                .unwrap(),
            &[8],
        ),
        key1
    );

    // JointInputAbi rejects missing Middle continuation handles and undersized committed_rows.
    let mut mid_plan = lease2.abi().plan();
    mid_plan.role = Role::Middle;
    assert_eq!(
        JointInputAbi::bind(
            ctx.clone(),
            mid_plan,
            ProofGeneration(gen1.0 + 2),
            &lease2.abi().views(),
            ResidentWriter {
                generation: ProofGeneration(gen1.0 + 2),
                ..lease2.abi().writer()
            },
            None,
        )
        .unwrap_err(),
        JointAbiError::ContinuationMismatch
    );
    let mut small_views = lease2.abi().views();
    small_views.committed_rows.bytes = 256;
    assert!(matches!(
        JointInputAbi::bind(
            ctx.clone(),
            lease2.abi().plan(),
            ProofGeneration(gen1.0 + 2),
            &small_views,
            ResidentWriter {
                generation: ProofGeneration(gen1.0 + 2),
                ..lease2.abi().writer()
            },
            lease2.abi().continuation(),
        ),
        Err(JointAbiError::LeaseOutOfBounds { owner: "rows", .. })
    ));
}

// keep: (e) Device M/X scatter rejects aliased buffers and propagates kernel failure flags.
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn device_scatter_rejects_aliasing_and_propagates_kernel_flags() {
    use super::m_records::{MClassTable, MScatterPlan, RawReaderMask, M_CLASSES, M_STATUS_WORDS};
    use super::x_ingress::{
        DeviceBigintStream, XIngressPlan, X_EVENT_WORDS, X_FAILURE_BIT, X_PORT_SIDE_WORDS,
    };
    use super::ReplayError;
    use crate::device::{DeviceTable, ProofContext, Shape};
    use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
    use jolt_field::F128;

    let mut m_counts = [0u64; M_CLASSES];
    m_counts[0] = 1;
    let m_plan = MScatterPlan::new(64, 64, m_counts, RawReaderMask::default()).unwrap();
    let mut x_counts = [0u64; BIGINT_CLASSES];
    x_counts[0] = 1;
    let x_plan = XIngressPlan::for_cut(64, 4, x_counts).unwrap();

    let mut shape = Shape::new(6, 1, Vec::new());
    let cls_id = shape.table::<u8>(2, 0..=0).unwrap();
    let idx_id = shape.table::<u32>(64, 0..=0).unwrap();
    let w_ids = [0; 4].map(|_| shape.table::<u64>(64, 0..=0).unwrap());
    let slab_id = shape
        .table::<F128>(
            m_plan
                .slab_bytes()
                .div_ceil(16)
                .max(x_plan.wide_bytes().div_ceil(16)),
            0..=0,
        )
        .unwrap();
    let mtiles_id = shape
        .table::<u64>(m_plan.tile_words().max(1), 0..=0)
        .unwrap();
    let status_id = shape.table::<u64>(M_STATUS_WORDS, 0..=0).unwrap();
    let fault_id = shape.table::<F128>(1, 0..=0).unwrap();
    let hdr_id = shape.table::<u32>(4, 0..=0).unwrap();
    let old_id = shape.table::<u64>(12, 0..=0).unwrap();
    let del_id = shape.table::<u64>(4, 0..=0).unwrap();
    let ev_id = shape.table::<u64>(X_EVENT_WORDS, 0..=0).unwrap();
    let ps_id = shape.table::<u64>(X_PORT_SIDE_WORDS, 0..=0).unwrap();
    let xtiles_id = shape
        .table::<u32>(XIngressPlan::required_tile_words(1).unwrap().max(1), 0..=0)
        .unwrap();

    let ctx = ProofContext::backed(&shape).unwrap();
    let cls_tbl = MClassTable::from_raw(vec![0, 1]).unwrap();
    let cls_dev = DeviceTable::from_host(&ctx, cls_id, cls_tbl.as_slice()).unwrap();
    let idx_dev = DeviceTable::from_host(&ctx, idx_id, &[0u32; 64]).unwrap();
    let w_devs = w_ids.map(|id| DeviceTable::from_host(&ctx, id, &[0u64; 64]).unwrap());
    let slab_dev = ctx
        .reserve(
            slab_id,
            m_plan
                .slab_bytes()
                .div_ceil(16)
                .max(x_plan.wide_bytes().div_ceil(16)),
        )
        .unwrap();
    let mtiles_dev = ctx.reserve(mtiles_id, m_plan.tile_words().max(1)).unwrap();
    let status_dev = ctx.reserve(status_id, M_STATUS_WORDS).unwrap();
    let fault_dev = ctx.reserve(fault_id, 1).unwrap();
    ctx.zero_table(&fault_dev).unwrap();

    // Aliased writable buffers (`slab_dev` passed as both `slab` and `fault`) must be rejected.
    assert_eq!(
        m_plan.launch_on_device(
            &ctx,
            &cls_dev,
            &idx_dev,
            &w_devs[0],
            &w_devs[1],
            &w_devs[2],
            &w_devs[3],
            &slab_dev,
            &mtiles_dev,
            &status_dev,
            &slab_dev,
        ),
        Err(ReplayError::LaunchGeometry)
    );
    // Disjoint launch with 0 actual M rows vs prebound count 1 must propagate KernelFlags.
    assert!(matches!(
        m_plan.launch_on_device(
            &ctx,
            &cls_dev,
            &idx_dev,
            &w_devs[0],
            &w_devs[1],
            &w_devs[2],
            &w_devs[3],
            &slab_dev,
            &mtiles_dev,
            &status_dev,
            &fault_dev,
        ),
        Err(ReplayError::KernelFlags { flags }) if flags != 0
    ));

    // X ingress: reject aliased `events` == `port_side` and propagate out-of-range cycle fault.
    let hdr_dev = DeviceTable::from_host(&ctx, hdr_id, &[9u32, 0, 4, 8]).unwrap();
    let old_dev = DeviceTable::from_host(&ctx, old_id, &[0u64; 12]).unwrap();
    let del_dev = DeviceTable::from_host(&ctx, del_id, &[0u64; 4]).unwrap();
    let ev_dev = ctx.reserve(ev_id, X_EVENT_WORDS).unwrap();
    let ps_dev = ctx.reserve(ps_id, X_PORT_SIDE_WORDS).unwrap();
    let xtiles_dev = ctx
        .reserve(
            xtiles_id,
            XIngressPlan::required_tile_words(1).unwrap().max(1),
        )
        .unwrap();
    let stream = [DeviceBigintStream {
        cls: 0,
        old_stride: 12,
        headers: &hdr_dev,
        old_words: &old_dev,
        deltas: &del_dev,
    }];
    ctx.zero_table(&fault_dev).unwrap();
    assert_eq!(
        x_plan.launch_on_device(
            &ctx,
            &stream,
            &ev_dev,
            &slab_dev,
            &ev_dev,
            &xtiles_dev,
            &fault_dev
        ),
        Err(ReplayError::LaunchGeometry)
    );
    assert!(matches!(
        x_plan.launch_on_device(
            &ctx, &stream, &ev_dev, &slab_dev, &ps_dev, &xtiles_dev, &fault_dev
        ),
        Err(ReplayError::KernelFlags { flags }) if (flags & X_FAILURE_BIT) != 0
    ));
}
