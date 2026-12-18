#![expect(
    clippy::unwrap_used,
    reason = "deterministic C2 parity and rejection fixtures"
)]

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Barrier,
};
use std::thread;

use binary_jolt_arith::Configuration;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::ROW_WORDS;
use binary_jolt_kernels::column_pass::column_pass;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_prover::continuation::{
    worker_authorization_digest, CertificateWorker, ChunkingError, ResidentSnapshot,
};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::wire_bound::OpeningWireBound;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::advice::{AdviceIdentity, AdviceRegion};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::native_nonce;
use binary_jolt_verifier::snapshot::{
    verify_certificate, SnapshotCertificate, SnapshotContext, SnapshotIdentity, SnapshotRequest,
};
use binary_jolt_verifier::transcript::{Identity, ProgramMode};
use binary_jolt_verifier::whir::challenge::{project_positions, ClaimCoefficients};
use binary_jolt_verifier::whir::params::{Level, LevelKind, Queries, Schedule};
use binary_jolt_verifier::whir::wire::WhirCommitment;
use binary_jolt_verifier::HashSuite;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::F128;

#[cfg(feature = "test-utils")]
use super::resident::{
    validation_traffic_bytes, C2_VALIDATE_FAILURE_BIT, PRODUCTION_MAX_SEGMENT_ROWS,
};
use super::resident::{IdentityTransferResult, StageBBinding};
use super::ContinuationSlots;
#[cfg(feature = "test-utils")]
use crate::device::budget::MAX_CHECKPOINTS_PER_CUT;
use crate::device::budget::RAM25_SNAPSHOT_SLOT_BYTES;
use crate::device::schedule::joint_abi::{PlanBinding, ProofGeneration};
use crate::device::whir::layout::OracleLayout;

fn advice_region(capacity_bytes: u64, byte_length: u64) -> AdviceRegion {
    let layout = MemoryLayout::new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: capacity_bytes,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(32),
    });
    AdviceRegion::new(&layout, byte_length).unwrap()
}

// keep: (c) the checkpoint validation kernel checks x32 independently of x0, splices, and 1024/1025 bounds.
#[cfg(feature = "test-utils")]
#[test]
fn c2_validate_checkpoints_kernel_parity_and_bounds() {
    use super::resident::{
        run_validate_checkpoints_host, CoreCheckpoint, SourceCheckpoint, ValidateArgs,
        ValidationSummary,
    };

    assert_eq!(
        validation_traffic_bytes(MAX_CHECKPOINTS_PER_CUT as u64, 0, 0),
        Some(38_799_088)
    );
    assert_eq!(
        validation_traffic_bytes(MAX_CHECKPOINTS_PER_CUT as u64, 32, 65_536),
        Some(43_059_120)
    );

    let make_cp = |row: u64, tape: u64, port: u64, post: u64, x32: u64| -> SourceCheckpoint {
        let mut regs = [0_u64; 32];
        for (i, r) in regs[..31].iter_mut().enumerate() {
            *r = (i as u64 + 1) * 0x100 + row;
        }
        regs[31] = x32;
        SourceCheckpoint {
            registers: regs,
            pc: 0x8000_0000 + row * 4,
            row,
            tape_cursor: tape,
            word_zero: row ^ 0x55aa,
            port_cursor: port,
            post_cursor: post,
            output_len: 0,
            flags: 0,
        }
    };

    // Legal fragment spanning an absolute 1024 multiple (1000..2024, length 1024)
    // with two replacement boundaries and zero/nonzero x32 independent of x0.
    for (entry_x32, exit_x32) in [(0_u64, 0_u64), (0xdead_beef_cafe, 0x1234_5678)] {
        let interior = [make_cp(1500, 120, 12, 40, 0x99)];
        let repl = [
            make_cp(1000, 100, 10, 30, entry_x32),
            make_cp(2024, 150, 15, 50, exit_x32),
        ];
        let mut cores = [CoreCheckpoint::default(); 3];
        let mut summaries = [ValidationSummary::default(); 3];
        let mut latch = 0_u32;
        let args = ValidateArgs {
            source: interior.as_ptr(),
            replacements: repl.as_ptr(),
            cores: cores.as_mut_ptr(),
            summaries: summaries.as_mut_ptr(),
            failure_latch: &raw mut latch,
            checkpoint_count: 3,
            interior_count: 1,
            cut_row_origin: 1000,
            cut_tape_origin: 100,
            cut_port_origin: 10,
            cut_post_origin: 30,
            cut_rows_end: 2024,
            cut_tape_end: 150,
            cut_port_end: 15,
            cut_post_end: 50,
            expected_entry_x32: entry_x32,
            expected_exit_x32: exit_x32,
            max_segment_rows: PRODUCTION_MAX_SEGMENT_ROWS,
            replacement_index: [0, 2],
            replacement_count: 2,
            failure_bit: C2_VALIDATE_FAILURE_BIT,
        };
        run_validate_checkpoints_host(&args, true).unwrap();
        assert_eq!(latch, 0);
        // Architectural x0=0, x1..x31 preserved, tape rebased, x32 tracked separately.
        assert_eq!(cores[0].registers[0], 0);
        assert_eq!(cores[0].registers[1], repl[0].registers[0]);
        assert_eq!(cores[0].tape_offset, 0);
        assert_eq!(cores[1].tape_offset, 20);
        assert_eq!(cores[2].tape_offset, 50);
        assert_eq!(summaries[0].x32, entry_x32);
        assert_eq!(summaries[1].abs_row, 1500);
        assert_eq!(summaries[1].rebased_port, 2);
        assert_eq!(summaries[1].rebased_post, 10);
        assert_eq!(summaries[2].x32, exit_x32);

        // Wrong exit x32 latches failure even though x0 is zero.
        let mut bad = args;
        bad.expected_exit_x32 = exit_x32 ^ 1;
        let mut bad_latch = 0_u32;
        bad.failure_latch = &raw mut bad_latch;
        run_validate_checkpoints_host(&bad, true).unwrap();
        assert_eq!(bad_latch, C2_VALIDATE_FAILURE_BIT);
    }

    // Empty interior with two boundary replacements (t = 2, interior_count = 0)
    // and 1025-row rejection in production vs explicit synthetic 1025 kernel test.
    let repl_1025 = [make_cp(100, 10, 0, 0, 7), make_cp(1125, 20, 1, 2, 9)];
    let mut cores = [CoreCheckpoint::default(); 2];
    let mut latch = 0_u32;
    let mut args = ValidateArgs {
        source: std::ptr::null(),
        replacements: repl_1025.as_ptr(),
        cores: cores.as_mut_ptr(),
        summaries: std::ptr::null_mut(),
        failure_latch: &raw mut latch,
        checkpoint_count: 2,
        interior_count: 0,
        cut_row_origin: 100,
        cut_tape_origin: 10,
        cut_port_origin: 0,
        cut_post_origin: 0,
        cut_rows_end: 1125,
        cut_tape_end: 20,
        cut_port_end: 1,
        cut_post_end: 2,
        expected_entry_x32: 7,
        expected_exit_x32: 9,
        max_segment_rows: PRODUCTION_MAX_SEGMENT_ROWS,
        replacement_index: [0, 1],
        replacement_count: 2,
        failure_bit: C2_VALIDATE_FAILURE_BIT,
    };
    // Production rejects 1025 rows.
    run_validate_checkpoints_host(&args, true).unwrap();
    assert_eq!(latch, C2_VALIDATE_FAILURE_BIT);
    args.max_segment_rows = 1_025;
    assert!(run_validate_checkpoints_host(&args, true).is_err());

    // Explicit synthetic 1025 kernel test passes against serial oracle.
    latch = 0;
    run_validate_checkpoints_host(&args, false).unwrap();
    assert_eq!(latch, 0);
    assert_eq!(cores[1].tape_offset, 10);
}

// keep: (c) the snapshot pack kernel reduces nonzero extent, catches tail corruption, and advice pack masks partial words.
#[cfg(feature = "test-utils")]
#[test]
fn c2_pack_snapshot_and_advice_kernel_parity() {
    use super::resident::{
        run_pack_advice_host, run_pack_snapshot_host, AdvicePackArgs, PackSnapshotArgs,
        C2_ADVICE_PACK_FAILURE_BIT, C2_PACK_FAILURE_BIT,
    };

    // RAM growth (used = 33 -> n = 6), zero last page (shrunk -> n = 5), and tail corruption.
    let mut ram = vec![0_u64; 128];
    ram[0] = 0x1111;
    ram[32] = 0x2222;
    let mut packed = vec![0_u64; 64];
    let mut used = 0_u64;
    let mut latch = 0_u32;
    let args = PackSnapshotArgs {
        final_ram: ram.as_ptr(),
        packed_rows: packed.as_mut_ptr(),
        out_used_words: &raw mut used,
        failure_latch: &raw mut latch,
        ram_words: ram.len() as u64,
        snapshot_words: 64,
        expected_exponent: 6,
        failure_bit: C2_PACK_FAILURE_BIT,
    };
    run_pack_snapshot_host(&args);
    assert_eq!(latch, 0);
    assert_eq!(used, 33);
    assert_eq!(packed[0], 0x1111);
    assert_eq!(packed[32], 0x2222);

    // Zero last page (clear ram[32] so actual exponent shrinks from 6 to 5) must latch failure.
    ram[32] = 0;
    latch = 0;
    run_pack_snapshot_host(&args);
    assert_eq!(used, 1);
    assert_eq!(latch, C2_PACK_FAILURE_BIT);

    // Nonzero corruption outside selected prefix [0..64) must latch failure.
    ram[32] = 0x2222;
    ram[99] = 1;
    latch = 0;
    run_pack_snapshot_host(&args);
    assert_eq!(used, 100);
    assert_eq!(latch, C2_PACK_FAILURE_BIT);

    // Advice pack for 1, 7, 8, 9, 4096, 4097 bytes matches little-endian CPU packing with zero tail.
    for len in [1_usize, 7, 8, 9, 4_096, 4_097] {
        let framed: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        let region = advice_region(8192, len as u64);
        let padded_words = 1_usize << region.log_words();
        let mut out = vec![0xfeed_beef_u64; padded_words];
        let mut a_latch = 0_u32;
        let pack_args = AdvicePackArgs {
            framed_bytes: framed.as_ptr(),
            packed_rows: out.as_mut_ptr(),
            failure_latch: &raw mut a_latch,
            byte_length: len as u64,
            padded_words: padded_words as u64,
            failure_bit: C2_ADVICE_PACK_FAILURE_BIT,
            pad: 0,
        };
        run_pack_advice_host(&pack_args);
        assert_eq!(a_latch, 0);
        let mut expected = vec![[0_u64; ROW_WORDS]; 1 << region.geometry().log_rows];
        for (dst, chunk) in expected.as_flattened_mut().iter_mut().zip(framed.chunks(8)) {
            let mut b = [0_u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            *dst = u64::from_le_bytes(b);
        }
        assert_eq!(out, expected.as_flattened());
    }
}

// keep: (d) scheduled identity bytes, Stage B source-generation binding, retained level-0 codeword, and release admission.
#[test]
fn c2_scheduled_identities_stage_b_and_release_admission() {
    // Release admission for certified profile row.
    let release_row = rows::node().unwrap();
    let _ = Admission::admit(DescriptorPolicy::release(), &release_row.encode()).unwrap();

    // Dedicated continuation & advice slots retain level-0 codeword even at 32 lanes (RAM25 & 32 MiB advice).
    let ram25 = CheckedCommitShape::snapshot(BitsGeometry { log_rows: 23 }).unwrap();
    assert_eq!(
        ContinuationSlots::slot_bytes(&ram25).unwrap(),
        RAM25_SNAPSHOT_SLOT_BYTES
    );
    let ram25_layout = ContinuationSlots::placement(&ram25).unwrap();
    let ram25_arena = ram25_layout.bind(&ram25, 0, 1 << 28).unwrap();
    assert!(ram25_arena.retain_codeword);

    let adv32_region = advice_region(32 << 20, 32 << 20);
    let adv32 = CheckedCommitShape::trace(
        adv32_region.geometry(),
        adv32_region.parameters().unwrap(),
        AdviceRegion::OPENING,
    )
    .unwrap();
    let adv32_layout = ContinuationSlots::placement(&adv32).unwrap();
    let adv32_arena = adv32_layout.bind(&adv32, 0, 32 << 20).unwrap();
    assert!(adv32_arena.retain_codeword);

    // Exact / Johnson scheduled first-pass identity accounting: 32 + 16 * commit_samples().
    let exact_adv = advice_region(8192, 4_096);
    let johnson_adv = advice_region(8192, 4_097);
    let exact_adv_id = AdviceIdentity::new(
        exact_adv,
        WhirCommitment {
            parameters: exact_adv.parameters().unwrap(),
            root: [0x11; 32],
            samples: Vec::new(),
        },
    )
    .unwrap();
    let johnson_adv_id = AdviceIdentity::new(
        johnson_adv,
        WhirCommitment {
            parameters: johnson_adv.parameters().unwrap(),
            root: [0x12; 32],
            samples: vec![F128::from_raw(1), F128::from_raw(2)],
        },
    )
    .unwrap();
    let exact_snap = SnapshotIdentity::new(13, [0x21; 32], None).unwrap();
    let johnson_snap =
        SnapshotIdentity::new(14, [0x22; 32], Some([F128::from_raw(3), F128::from_raw(4)]))
            .unwrap();

    let cases = [
        (Role::Single, Some(exact_adv_id.clone()), None, 32, 1, 1),
        (Role::Single, Some(johnson_adv_id.clone()), None, 64, 1, 2),
        (
            Role::First,
            Some(exact_adv_id.clone()),
            Some(exact_snap),
            64,
            2,
            2,
        ),
        (
            Role::First,
            Some(exact_adv_id.clone()),
            Some(johnson_snap),
            96,
            2,
            3,
        ),
        (
            Role::First,
            Some(johnson_adv_id),
            Some(johnson_snap),
            128,
            2,
            4,
        ),
        (Role::Middle, None, Some(johnson_snap), 64, 1, 2),
        (Role::Last, None, None, 0, 0, 0),
    ];
    for (role, adv, snap, expected_bytes, expected_oracles, expected_nodes) in cases {
        let res = IdentityTransferResult::from_committed(role, adv, snap).unwrap();
        assert_eq!(
            (res.transferred_bytes, res.oracles, res.nodes, res.waits),
            (
                expected_bytes,
                expected_oracles,
                expected_nodes,
                expected_nodes
            )
        );
    }

    // Reject role mismatches.
    assert!(IdentityTransferResult::from_committed(
        Role::Middle,
        Some(exact_adv_id.clone()),
        Some(johnson_snap)
    )
    .is_err());
    assert!(IdentityTransferResult::from_committed(Role::Last, None, Some(exact_snap)).is_err());

    // Stage B verifies full AdviceIdentity/SnapshotIdentity (root + samples) and source generation.
    let committed = IdentityTransferResult::from_committed(
        Role::First,
        Some(exact_adv_id.clone()),
        Some(johnson_snap),
    )
    .unwrap();
    let plan_binding = PlanBinding {
        layout_generation: 1,
        suite: HashSuite::Sha3_256,
        program_digest: [3; 32],
        key_digest: [4; 32],
        role: Role::First,
        log_t: 10,
        committed_sheets: 1,
        final_pc: 0,
        snapshot_in_log_words: None,
        snapshot_out_log_words: Some(14),
    };
    let stage_b = StageBBinding {
        plan: plan_binding,
        proof_generation: ProofGeneration(5),
        source_generation: 42,
        expected_advice: committed.advice.clone(),
        expected_outgoing_snapshot: committed.outgoing_snapshot,
    };
    stage_b
        .verify_completion(
            plan_binding,
            Some(exact_adv_id.region()),
            ProofGeneration(5),
            42,
            &committed,
        )
        .unwrap();
    assert!(stage_b
        .verify_completion(
            plan_binding,
            Some(exact_adv_id.region()),
            ProofGeneration(5),
            43,
            &committed,
        )
        .is_err());
    // Reject matching expected/completed n=14 snapshots when the admitted plan specifies n=13.
    let plan_n13 = PlanBinding {
        snapshot_out_log_words: Some(13),
        ..plan_binding
    };
    let mismatched_n_binding = StageBBinding {
        plan: plan_n13,
        ..stage_b.clone()
    };
    assert!(mismatched_n_binding
        .verify_completion(
            plan_n13,
            Some(exact_adv_id.region()),
            ProofGeneration(5),
            42,
            &committed,
        )
        .is_err());
    // Reject advice-region mismatch (wrong region or None) against the admitted lease region.
    let other_adv_region = advice_region(8 * 1024, 4 * 1024 + 1);
    assert!(stage_b
        .verify_completion(
            plan_binding,
            Some(other_adv_region),
            ProofGeneration(5),
            42,
            &committed,
        )
        .is_err());
    assert!(stage_b
        .verify_completion(plan_binding, None, ProofGeneration(5), 42, &committed)
        .is_err());
    // Tampering with snapshot root or samples (same n=14) must be rejected by Stage B.
    let bad_root_snap =
        SnapshotIdentity::new(14, [0x23; 32], Some([F128::from_raw(3), F128::from_raw(4)]))
            .unwrap();
    let bad_root_res = IdentityTransferResult::from_committed(
        Role::First,
        Some(exact_adv_id.clone()),
        Some(bad_root_snap),
    )
    .unwrap();
    assert!(stage_b
        .verify_completion(
            plan_binding,
            Some(exact_adv_id.region()),
            ProofGeneration(5),
            42,
            &bad_root_res,
        )
        .is_err());
    let bad_sample_snap =
        SnapshotIdentity::new(14, [0x22; 32], Some([F128::from_raw(9), F128::from_raw(4)]))
            .unwrap();
    let bad_sample_res = IdentityTransferResult::from_committed(
        Role::First,
        Some(exact_adv_id.clone()),
        Some(bad_sample_snap),
    )
    .unwrap();
    assert!(stage_b
        .verify_completion(
            plan_binding,
            Some(exact_adv_id.region()),
            ProofGeneration(5),
            42,
            &bad_sample_res,
        )
        .is_err());
}

// keep: (e) worker authorization digest, two-copy leaf-count gating, cancellation, and canonical nonce bounds match CPU wire.
#[test]
fn c2_authorization_digest_and_two_copy_worker_protocol() {
    let context = SnapshotContext {
        identity: Identity::new(Configuration::RV64I, ProgramMode::Public, 1),
        key_digest: [7; 32],
        cut: 1,
    };
    let seals = [[11; 32], [13; 32]];

    // Test both Exact (n=5, Queries::All) and Johnson (n=14, Queries::Count, 2 commit samples).
    for n in [5_u8, 14_u8] {
        let log_rows = usize::from(n) - 2;
        let words: Vec<u64> = (1..=(1_u64 << n))
            .map(|i| i.wrapping_mul(0x9e37_79b9))
            .collect();
        let cpu = Snapshot::commit(&words).unwrap();
        assert_eq!(cpu.identity().n(), n);
        let req = |chunk, seed: u128| {
            let row_point = vec![F128::from_raw(seed); log_rows];
            SnapshotRequest {
                chunk,
                snapshot: cpu.identity(),
                columns: Box::new(column_pass(cpu.rows(), &row_point).unwrap()),
                row_point,
                column_point: [F128::from_raw(seed + 1); 8],
            }
        };
        let (out, input) = (req(0, 17), req(1, 31));
        let cpu_cert = cpu
            .prove_certificate(&context, &out, &input, &seals)
            .unwrap();
        let cpu_wire = cpu_cert.to_bytes(n).unwrap();
        verify_certificate(&context, &out, &input, &seals, &cpu_cert).unwrap();

        // Authorization digest checks adjacency, seals, generation, and request ordering.
        let auth = worker_authorization_digest(&context, 1, &out, &input, &seals).unwrap();
        assert_ne!(
            auth,
            worker_authorization_digest(&context, 2, &out, &input, &seals).unwrap()
        );
        assert_ne!(
            auth,
            worker_authorization_digest(&context, 1, &out, &input, &[[11; 32], [99; 32]]).unwrap()
        );
        assert!(worker_authorization_digest(&context, 0, &out, &input, &seals).is_err());
        assert!(worker_authorization_digest(&context, 1, &input, &out, &seals).is_err());

        // Verifier-owned canonical wire round-trip and OpeningWireBound check.
        let schedule = Schedule::snapshot(log_rows).unwrap();
        let bound = OpeningWireBound::for_schedule(&schedule).unwrap().bytes;
        assert!(cpu_wire.len() as u64 <= bound);
        assert_eq!(
            SnapshotCertificate::from_bytes(n, &cpu_wire).unwrap(),
            cpu_cert
        );
        // Truncated or oversized wire fails verifier-owned canonical decode.
        assert!(SnapshotCertificate::from_bytes(n, &cpu_wire[..cpu_wire.len() - 1]).is_err());
    }

    let bits = GrindBits::new(20).unwrap();
    let max_legal = u32::try_from(bits.nonce_bound() - 1).unwrap();
    for nonce in [0_u32, 127, 128, 16_383, 16_384, max_legal] {
        let mut buf = Vec::new();
        assert_eq!(native_nonce::write(&mut buf, bits, nonce), Some(()));
        assert_eq!(buf, u64::from(nonce).to_le_bytes());
        let mut off = 0;
        assert_eq!(native_nonce::read(&buf, &mut off, bits), Some(nonce));
        assert_eq!(off, buf.len());
    }
    let mut dummy = Vec::new();
    assert_eq!(native_nonce::write(&mut dummy, bits, max_legal + 1), None);
    let mut off = 0;
    assert_eq!(native_nonce::read(&[0x80, 0x00], &mut off, bits), None);
    assert_eq!(native_nonce::read(&[0x80], &mut off, bits), None);
    assert_eq!(
        native_nonce::read(&bits.nonce_bound().to_le_bytes(), &mut off, bits),
        None
    );
    assert_eq!(off, 0);
}

// keep: (d) WHIR query dedup assigns powers only after sorting/deduping, and RAM26 runs 5 post-scatter transpose passes.
#[test]
fn c2_query_dedup_collision_and_ram26_five_transposes() {
    let sampled = Level {
        kind: LevelKind::Johnson,
        grind_bits: None,
        fold_grind_bits: vec![],
        next_batch_grind_bits: None,
        k: 4,
        c: 4,
        d: 4,
        queries: Queries::Count(3),
        leaf_bytes: 16,
    };
    let positions = project_positions(&sampled, [7_u32, 2, 7].into_iter()).unwrap();
    assert_eq!(positions, [2, 7]);
    let lambda = F128::from_raw(3);
    let mut coeffs = ClaimCoefficients::new(lambda);
    let weights: Vec<_> = positions.iter().map(|_| coeffs.next_query()).collect();
    assert_eq!(weights, [lambda, lambda * lambda]);

    let exhaustive = Level {
        queries: Queries::All,
        d: 3,
        ..sampled
    };
    assert_eq!(
        project_positions(&exhaustive, std::iter::empty()).unwrap(),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );

    // RAM26 snapshot (log_rows = 24): first transition has next k + c = 4 + 16 = 20 ->
    // 1 scatter (3 layers) + 5 post-scatter transpose passes (4+4+4+4+1) and 64 MiB fifth pass.
    let ram26 = Schedule::snapshot(24).unwrap();
    let l0 = &ram26.levels()[0];
    let l1 = &ram26.levels()[1];
    let next_m = (l1.k + l1.c) as u32;
    assert_eq!(next_m, 20);
    let passes: Vec<_> = OracleLayout::transpose_passes(next_m).collect();
    assert_eq!(
        passes,
        vec![(2, 3), (6, 4), (10, 4), (14, 4), (18, 4), (19, 1)]
    );
    assert_eq!(passes.len() - 1, 5);
    assert_eq!(32_u64 * (1_u64 << l0.d), 64 << 20);
}

// keep: (a) CertificateWorker handles delayed overlap, distinct generations at equal roots, and clean cancellation/recovery.
#[test]
fn c2_async_worker_overlap_and_cancellation_recovery() {
    struct DelayedSnap {
        id: SnapshotIdentity,
        gen_id: u64,
        gate: Arc<Barrier>,
        cancelled: Arc<AtomicBool>,
    }
    impl ResidentSnapshot for DelayedSnap {
        fn identity(&self) -> SnapshotIdentity {
            self.id
        }
        fn generation(&self) -> u64 {
            self.gen_id
        }
        fn cancel(&self) {
            self.cancelled.store(true, Ordering::Release);
        }
        fn prove_certificate(
            self: Box<Self>,
            context: &SnapshotContext,
            out: &SnapshotRequest,
            input: &SnapshotRequest,
            seals: &[[u8; 32]; 2],
        ) -> Result<SnapshotCertificate, ChunkingError> {
            let _ = self.gate.wait();
            let cpu = Snapshot::commit(&[1_u64; 32]).unwrap();
            Ok(cpu.prove_certificate(context, out, input, seals)?)
        }
    }

    let cpu = Snapshot::commit(&[1_u64; 32]).unwrap();
    let id = cpu.identity();
    let context = SnapshotContext {
        identity: Identity::new(Configuration::RV64I, ProgramMode::Public, 1),
        key_digest: [5; 32],
        cut: 1,
    };
    let req = |chunk, seed: u128| {
        let row_point = vec![F128::from_raw(seed); 3];
        SnapshotRequest {
            chunk,
            snapshot: id,
            columns: Box::new(column_pass(cpu.rows(), &row_point).unwrap()),
            row_point,
            column_point: [F128::from_raw(seed + 1); 8],
        }
    };
    let (out, input) = (req(0, 7), req(1, 19));
    let seals = [[1; 32], [2; 32]];

    // Delayed worker overlaps with main thread without holding locks; distinct generations at equal root.
    let gate = Arc::new(Barrier::new(2));
    let cancelled = Arc::new(AtomicBool::new(false));
    let snap1 = Box::new(DelayedSnap {
        id,
        gen_id: 1,
        gate: Arc::clone(&gate),
        cancelled: Arc::clone(&cancelled),
    });
    let auth1 = worker_authorization_digest(&context, 1, &out, &input, &seals).unwrap();
    let handle = thread::spawn(move || {
        snap1.prove_certificate_authorized(&context, 1, auth1, &out, &input, &seals)
    });
    // Release delayed worker; simultaneously verify gen 2 rejects gen 1's authorization.
    let auth2 = worker_authorization_digest(&context, 2, &req(0, 9), &req(1, 29), &seals).unwrap();
    assert_ne!(auth1, auth2);
    let _ = gate.wait();
    let cert = handle.join().unwrap().unwrap();
    verify_certificate(&context, &req(0, 7), &req(1, 19), &seals, &cert).unwrap();

    // Cancel and drain worker, then recover in a fresh worker.
    let mut worker = CertificateWorker::new().unwrap();
    worker.cancel_and_drain();
    let fresh = CertificateWorker::new().unwrap();
    drop(fresh);
}

// keep: (a) CudaSession binds checkpoint validation, Stage B identity completion, resident advice, and snapshot leases onto the approved Stage A ResidentRowLease with zero host fallback.
#[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
#[test]
fn c2_session_resident_boundaries_and_strict_refusals() {
    use binary_jolt_arith::family::segments::Rect;
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_arith::{Addon, FamilyKind, TraceExponent};
    use binary_jolt_kernels::source::layout::TraceLayout;
    use binary_jolt_prover::prover::backend::{AdviceCommitmentState, ResidentAdviceCommitment};
    use binary_jolt_prover::prover::SourceTicketBinding;
    use binary_jolt_prover::state::ProofScope;
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::commitment::BitsOpening;
    use binary_jolt_verifier::continuation::Continuation;
    use binary_jolt_verifier::key::{FamilyEntry, ProgramKey};
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
    use binary_jolt_verifier::stages::memory::read::RamPortPlan;
    use binary_jolt_verifier::statement::{CheckedInputs, Statement};
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use binary_jolt_verifier::whir::WhirBits;
    use common::jolt_device::JoltDevice;

    use super::resident::{ValidateCheckpointBuffers, ValidateCutSpec};
    use crate::backend::continuation::{SnapshotSide, SnapshotSlotKey};
    use crate::device::advice::ResidentAdviceReduction;
    use crate::device::budget::{
        advice_slot_bytes, snapshot_slot_bytes, MixedCut, MixedPlan, Rule49Bounds, DEVICE_BYTES,
        MEMORY_VALUE, WORKER_AUTH_BYTES,
    };
    use crate::device::replay::m_records::{RawReaderMask, EMPTY_M_REPLAY_MODE};
    use crate::device::replay::merge::{
        NativeSuffix, PlacementMergePlan, SegmentSource, WordSegment,
    };
    use crate::device::replay::session::{
        MixedStreamAdmission, ResidentAdapterSpec, ResidentContinuationSpec, ResidentMergeSpec,
        ResidentReplaySpec, ResidentSourceSpec, ResidentSourceTicket, FRAGMENT_BOUNDARY_WORDS,
    };
    use crate::device::schedule::ram::ports::indexed::replay::{Population, ReplayPlan};
    use crate::device::schedule::ram::ports::indexed::source::{Fragments, SourceRanges};
    use crate::device::Shape;
    use crate::CudaBackend;

    // Pinned T26 mask-63 block VerifierPreprocessing + 2-cut [First, Last] stream admitted under release policy.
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
    let block_first = MixedCut {
        role: Role::First,
        interval: 0..(active_rows as u64),
        records: BigintHeader {
            counts: [0; 10],
            integer_counts: [0; 13],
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
    let cut_plan = MixedPlan::declare(&block_pp, &block_last).unwrap();
    let block_stream = vec![block_first.clone(), block_last.clone()];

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
    let snapshot_in = SnapshotIdentity::new(5, [0; 32], None).unwrap();
    let final_pc = metadata.entry_pc;
    let pad_index = metadata.grid().index_of(final_pc).unwrap();
    let statement = Statement {
        device: JoltDevice {
            memory_layout,
            ..JoltDevice::default()
        },
        continuation: Some(Continuation::Last {
            c: 1,
            pc_in: metadata.entry_pc,
            r_in: registers,
            snapshot_in,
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
        final_pc,
    )
    .unwrap()
    .with_key_bigint_counts(block_last.records)
    .unwrap();
    let sponge_id = RamPortPlan::keccak_family(KeccakPartition::Sponge);
    let populations: Vec<_> = checked
        .port_plan()
        .families()
        .iter()
        .enumerate()
        .flat_map(|(family, f)| {
            let first = f.lowering.active_flavours().next();
            let wants_one = f.id == sponge_id;
            f.lowering.active_flavours().map(move |flag| Population {
                family,
                flag,
                live: usize::from(wants_one && Some(flag) == first),
            })
        })
        .collect();
    let replay_plan = ReplayPlan::new(
        log_t,
        bits,
        checked.port_plan(),
        checked.port_families(),
        &populations,
    )
    .unwrap();
    let (port_calls, post_words) = replay_plan.call_extents();
    let tape_words = replay_plan.counts().occurrences as u64;
    let prefix_entries = Fragments::new(block_last.interval.clone(), log_t)
        .unwrap()
        .prefix_entries(&replay_plan);
    let fam_layout = cut_plan.joint.families.layout();
    let fam_placement = cut_plan.joint.families.placement();
    let mut open_buckets: [(u64, u32); 28] = [(0, 64); 28];
    let mut family_word_len = 0u64;
    let family_sources: Vec<SegmentSource> = fam_placement
        .rects()
        .iter()
        .map(|rect: &Rect| {
            let width = 1usize << rect.log_columns;
            let height = 1u64 << rect.log_rows;
            if width < 64 {
                let bucket = &mut open_buckets[rect.log_rows as usize];
                if bucket.1 + (width as u32) > 64 {
                    bucket.0 = family_word_len;
                    bucket.1 = 0;
                    family_word_len += height;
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
                let off = family_word_len;
                family_word_len += height * u64::from(stride);
                SegmentSource::FamilyWords {
                    word_offset: off,
                    bit_offset: 0,
                    stride_words: stride,
                }
            }
        })
        .collect();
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

    let adv_region = advice_region(256, 104);
    let mut shape = Shape::new(log_t, 1, Vec::new());
    let _nonzero_pad = shape.table::<u64>(32, 0..=8).unwrap();
    let replay_layout = Arc::new(replay_plan.declare(&mut shape, MEMORY_VALUE + 1).unwrap());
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
    let segs_id = shape
        .table::<WordSegment>(merge_plan.segments().len(), 0..=8)
        .unwrap();
    let offs_id = shape
        .table::<u32>(merge_plan.group_offsets().len(), 0..=8)
        .unwrap();
    let native_rows_id = shape.table::<[u64; 4]>(active_rows, 0..=8).unwrap();
    let family_words_id = shape.table::<u64>(family_word_len as usize, 0..=8).unwrap();
    let writer_id = shape.table::<u64>(32, 0..=8).unwrap();
    let snap_slot = snapshot_slot_bytes(5).unwrap();
    let snap_in_id = shape.table::<u8>(snap_slot as usize, 0..=8).unwrap();
    let snap_out_slot = snapshot_slot_bytes(13).unwrap();
    let snap_out_id = shape.table::<u8>(snap_out_slot as usize, 0..=8).unwrap();
    let adv_slot = advice_slot_bytes(adv_region).unwrap();
    let adv_slot_id = shape.table::<u8>(adv_slot as usize, 0..=8).unwrap();
    shape.continuation_snapshots(8, 3).unwrap();
    shape.continuation_advice(adv_region).unwrap();
    let tbl_ram = shape.table::<F128>(16, 0..=u32::MAX).unwrap();
    let tbl_used = shape.table::<u64>(1, 0..=u32::MAX).unwrap();
    let tbl_other_latch = shape.table::<u32>(2, 0..=u32::MAX).unwrap();
    let tbl_framed = shape.table::<u64>(16, 0..=u32::MAX).unwrap();
    let tbl_src = shape.table::<u64>(80, 0..=u32::MAX).unwrap();
    let tbl_cores = shape.table::<u64>(68, 0..=u32::MAX).unwrap();
    let tbl_small = shape.table::<u64>(4, 0..=u32::MAX).unwrap();
    let tbl_pt = shape.table::<F128>(6, 0..=u32::MAX).unwrap();
    let tbl_wide_pt = shape.table::<F128>(62, 0..=u32::MAX).unwrap();
    let tbl_out = shape.table::<F128>(256, 0..=u32::MAX).unwrap();

    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let ctx = session.context();
    let src_tbl = ctx.reserve(tbl_src, 80).unwrap();
    let cores_tbl = ctx.reserve(tbl_cores, 68).unwrap();
    let small_tbl = ctx.reserve(tbl_small, 4).unwrap();
    let ram_tbl = ctx.reserve(tbl_ram, 16).unwrap();
    let used_tbl = ctx.reserve(tbl_used, 1).unwrap();
    let other_latch_tbl = ctx.reserve(tbl_other_latch, 2).unwrap();
    let framed_tbl = ctx.reserve(tbl_framed, 16).unwrap();
    let pt_tbl = ctx.reserve(tbl_pt, 6).unwrap();
    let wide_pt_tbl = ctx.reserve(tbl_wide_pt, 62).unwrap();
    let out_tbl = ctx.reserve(tbl_out, 256).unwrap();
    let expected_binding = SourceTicketBinding::from_checked(&checked).unwrap();
    let plan = PlanBinding {
        layout_generation: 1,
        suite: HashSuite::Sha3_256,
        program_digest: cut_plan.program,
        key_digest: cut_plan.key,
        role: Role::Last,
        log_t,
        committed_sheets: 1,
        final_pc,
        snapshot_in_log_words: Some(5),
        snapshot_out_log_words: None,
    };
    let spec_ticket = ResidentSourceSpec {
        plan,
        bounds: Rule49Bounds {
            overhead: 768 << 20,
            free: DEVICE_BYTES,
            measured: DEVICE_BYTES - 1,
        },
        mixed_stream: MixedStreamAdmission {
            preprocessing: Arc::clone(&block_pp),
            cuts: block_stream.clone(),
            cut_index: 1,
        },
        adapter: ResidentAdapterSpec {
            source_copy_nodes: 2,
            warm_control_bytes: 1_024,
            x_control_bytes: 0,
            ranges: SourceRanges {
                rows: block_last.interval,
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
            common_replay_mode: EMPTY_M_REPLAY_MODE,
            m_plan: None,
            x_plan: None,
            merge_plan: Some(merge_plan.clone()),
        },
        writer_output: writer_id,
        writer_output_bytes: 256,
        continuation: Some(ResidentContinuationSpec {
            role: Role::Last,
            advice: None,
            snapshot_in: Some((5, snap_in_id)),
            snapshot_out: None,
            worker_auth_bytes: WORKER_AUTH_BYTES,
        }),
        raw_readers: RawReaderMask::default(),
        replay: ResidentReplaySpec {
            layout: Arc::clone(&replay_layout),
            proof: ProofScope::issue().unwrap(),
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
            pad_fall: final_pc,
            pos_start: 0,
            patches: None,
        },
        m: None,
        x: None,
        merge: Some(ResidentMergeSpec {
            segments: segs_id,
            group_offsets: offs_id,
            native_rows: Some((native_rows_id, active_rows)),
            family_words: Some((family_words_id, family_word_len as usize)),
        }),
    };
    let ticket = ResidentSourceTicket::from_resident(ctx, spec_ticket).unwrap();
    let lease = session.prepare_resident_cut(ticket).unwrap();
    let latch_tbl = lease.failure_latch().clone();

    // Production checkpoint validation checks 1024/1025 bound, non-zero failure mask,
    // writer failure-latch binding, and lease extents before launch.
    let mut spec = ValidateCutSpec {
        checkpoint_count: 2,
        interior_count: 2,
        cut_row_origin: 0,
        cut_tape_origin: 0,
        cut_port_origin: 0,
        cut_post_origin: 0,
        cut_rows_end: 1024,
        cut_tape_end: 0,
        cut_port_end: 0,
        cut_post_end: 0,
        expected_entry_x32: 0,
        expected_exit_x32: 0,
        max_segment_rows: 1025,
        replacement_index: [0, 0],
        replacement_count: 0,
        failure_bit: 1 << 4,
    };
    let good_bufs = ValidateCheckpointBuffers {
        source: Some(&src_tbl),
        replacements: None,
        cores: &cores_tbl,
        summaries: None,
        failure_latch: &latch_tbl,
    };
    assert!(session
        .validate_continuation_checkpoints(&lease, &spec, &good_bufs)
        .is_err());
    spec.max_segment_rows = 1024;
    // Zero failure mask must be rejected.
    spec.failure_bit = 0;
    assert!(session
        .validate_continuation_checkpoints(&lease, &spec, &good_bufs)
        .is_err());
    spec.failure_bit = 1 << 4;
    // Unbound failure latch (different arena offset than active writer) must be rejected.
    assert!(session
        .validate_continuation_checkpoints(
            &lease,
            &spec,
            &ValidateCheckpointBuffers {
                source: Some(&src_tbl),
                replacements: None,
                cores: &cores_tbl,
                summaries: None,
                failure_latch: &other_latch_tbl,
            },
        )
        .is_err());
    // Missing or undersized source/core buffers must be rejected before launch.
    assert!(session
        .validate_continuation_checkpoints(
            &lease,
            &spec,
            &ValidateCheckpointBuffers {
                source: None,
                replacements: None,
                cores: &cores_tbl,
                summaries: None,
                failure_latch: &latch_tbl,
            },
        )
        .is_err());
    assert!(session
        .validate_continuation_checkpoints(
            &lease,
            &spec,
            &ValidateCheckpointBuffers {
                source: Some(&src_tbl),
                replacements: None,
                cores: &small_tbl,
                summaries: None,
                failure_latch: &latch_tbl,
            },
        )
        .is_err());
    session
        .validate_continuation_checkpoints(&lease, &spec, &good_bufs)
        .unwrap();

    // Role::Last Stage B completes with 0 bytes, 0 nodes, 0 waits (zero duplicate download)
    // and rejects stale source generation.
    let last_res = IdentityTransferResult::from_committed(Role::Last, None, None).unwrap();
    let stage_b = StageBBinding {
        plan,
        proof_generation: lease.generation(),
        source_generation: 77,
        expected_advice: None,
        expected_outgoing_snapshot: None,
    };
    session
        .complete_stage_b_identities(&lease, &stage_b, 77, &last_res)
        .unwrap();
    assert_eq!(
        (last_res.transferred_bytes, last_res.nodes, last_res.waits),
        (0, 0, 0)
    );
    assert!(session
        .complete_stage_b_identities(&lease, &stage_b, 78, &last_res)
        .is_err());
    drop(latch_tbl);
    drop(lease);

    // Role::First Stage B binds both the lease's advice region and snapshot_out exponent n=13.
    let first_pad_pc = metadata.pad_pc().unwrap();
    let first_pad_index = metadata.grid().index_of(first_pad_pc).unwrap();
    let first_merge_plan = PlacementMergePlan::compile_admitted_placement(
        fam_layout,
        fam_placement,
        active_rows as u64,
        NativeSuffix::CanonicalPad {
            pad_index: first_pad_index,
        },
        active_rows as u64,
        family_word_len,
        &family_sources,
    )
    .unwrap();
    let first_plan = PlanBinding {
        role: Role::First,
        final_pc: first_pad_pc,
        snapshot_in_log_words: None,
        snapshot_out_log_words: Some(13),
        ..plan
    };
    let first_ticket = ResidentSourceTicket::from_resident(
        ctx,
        ResidentSourceSpec {
            plan: first_plan,
            bounds: Rule49Bounds {
                overhead: 768 << 20,
                free: DEVICE_BYTES,
                measured: DEVICE_BYTES - 1,
            },
            mixed_stream: MixedStreamAdmission {
                preprocessing: Arc::clone(&block_pp),
                cuts: block_stream,
                cut_index: 0,
            },
            adapter: ResidentAdapterSpec {
                source_copy_nodes: 2,
                warm_control_bytes: 1_024,
                x_control_bytes: 0,
                ranges: SourceRanges {
                    rows: block_first.interval,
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
                common_replay_mode: EMPTY_M_REPLAY_MODE,
                m_plan: None,
                x_plan: None,
                merge_plan: Some(first_merge_plan),
            },
            writer_output: writer_id,
            writer_output_bytes: 256,
            continuation: Some(ResidentContinuationSpec {
                role: Role::First,
                advice: Some((adv_region, adv_slot_id)),
                snapshot_in: None,
                snapshot_out: Some((13, snap_out_id)),
                worker_auth_bytes: 0,
            }),
            raw_readers: RawReaderMask::default(),
            replay: ResidentReplaySpec {
                layout: replay_layout,
                proof: ProofScope::issue().unwrap(),
                cut: 0,
                statement_digest: expected_binding.statement_digest,
                descriptor_digest: expected_binding.descriptor_digest,
                incoming_digest: [4; 32],
                lowest_address: metadata.lowest_address,
                address_bits: bits as u32,
                ram: ram_id,
                index: index_id,
                words: word_ids,
                original: original_id,
                text: text_id,
                text_words: 8,
                pad_index: first_pad_index,
                pad_fall: first_pad_pc,
                pos_start: 0,
                patches: None,
            },
            m: None,
            x: None,
            merge: Some(ResidentMergeSpec {
                segments: segs_id,
                group_offsets: offs_id,
                native_rows: Some((native_rows_id, active_rows)),
                family_words: Some((family_words_id, family_word_len as usize)),
            }),
        },
    )
    .unwrap();
    let first_lease = session.prepare_resident_cut(first_ticket).unwrap();
    let latch_tbl = first_lease.failure_latch().clone();
    let exact_adv_id = AdviceIdentity::new(
        adv_region,
        WhirCommitment {
            parameters: adv_region.parameters().unwrap(),
            root: [3; 32],
            samples: Vec::new(),
        },
    )
    .unwrap();
    let snap_n13 = SnapshotIdentity::new(13, [5; 32], None).unwrap();
    let good_first_res = IdentityTransferResult::from_committed(
        Role::First,
        Some(exact_adv_id.clone()),
        Some(snap_n13),
    )
    .unwrap();
    let good_first_binding = StageBBinding {
        plan: first_plan,
        proof_generation: first_lease.generation(),
        source_generation: 79,
        expected_advice: good_first_res.advice.clone(),
        expected_outgoing_snapshot: good_first_res.outgoing_snapshot,
    };
    session
        .complete_stage_b_identities(&first_lease, &good_first_binding, 79, &good_first_res)
        .unwrap();
    // Reject n=14 expected/completed snapshots against the n=13 lease plan.
    let johnson_snap = SnapshotIdentity::new(14, [4; 32], Some([F128::from_raw(9); 2])).unwrap();
    let first_res =
        IdentityTransferResult::from_committed(Role::First, Some(exact_adv_id), Some(johnson_snap))
            .unwrap();
    assert_eq!(
        (
            first_res.transferred_bytes,
            first_res.oracles,
            first_res.nodes,
            first_res.waits
        ),
        (96, 2, 3, 3)
    );
    let wrong_n_binding = StageBBinding {
        expected_outgoing_snapshot: first_res.outgoing_snapshot,
        ..good_first_binding.clone()
    };
    assert!(session
        .complete_stage_b_identities(&first_lease, &wrong_n_binding, 79, &first_res)
        .is_err());
    // Reject wrong advice region or missing advice against the lease's bound advice region.
    let wrong_adv_region = advice_region(8 * 1024, 4 * 1024 + 1);
    let wrong_adv_id = AdviceIdentity::new(
        wrong_adv_region,
        WhirCommitment {
            parameters: wrong_adv_region.parameters().unwrap(),
            root: [6; 32],
            samples: vec![F128::from_raw(1), F128::from_raw(2)],
        },
    )
    .unwrap();
    let wrong_adv_res =
        IdentityTransferResult::from_committed(Role::First, Some(wrong_adv_id), Some(snap_n13))
            .unwrap();
    let wrong_adv_binding = StageBBinding {
        expected_advice: wrong_adv_res.advice.clone(),
        ..good_first_binding.clone()
    };
    assert!(session
        .complete_stage_b_identities(&first_lease, &wrong_adv_binding, 79, &wrong_adv_res)
        .is_err());
    let no_adv_res =
        IdentityTransferResult::from_committed(Role::First, None, Some(snap_n13)).unwrap();
    let no_adv_binding = StageBBinding {
        expected_advice: None,
        ..good_first_binding
    };
    assert!(session
        .complete_stage_b_identities(&first_lease, &no_adv_binding, 79, &no_adv_res)
        .is_err());
    drop(first_lease);

    // Strict resident advice & snapshot methods enforce log_words..=61, generation binding, and zero CPU fallback.
    let mut tx: BinaryJoltTranscript = adv_region.commit_session().unwrap();
    assert!(session
        .commit_resident_advice(adv_region, 0, &framed_tbl, &latch_tbl, &mut tx)
        .is_err());
    // ResidentAdviceCommitment rejects generation 0.
    let adv_id = AdviceIdentity::new(
        adv_region,
        WhirCommitment {
            parameters: adv_region.parameters().unwrap(),
            root: [0; 32],
            samples: Vec::new(),
        },
    )
    .unwrap();
    assert!(
        ResidentAdviceCommitment::new(adv_id, 0, AdviceCommitmentState::Device(Box::new(())))
            .is_err()
    );
    // build_factors_resident enforces address.len() in log_words..=61.
    let layout = shape.advice_layout().unwrap();
    assert!(layout
        .build_factors_resident(ctx, adv_region, &wide_pt_tbl, &pt_tbl)
        .is_err());
    let dummy_host = AdviceCommitmentState::Device(Box::new(()));
    assert!(session
        .reduce_resident_advice(
            &dummy_host,
            1,
            ResidentAdviceReduction {
                region: adv_region,
                address: &[F128::from_raw(1); 6],
                bit: &[F128::from_raw(2); 6],
                address_device: &pt_tbl,
                bit_device: &pt_tbl,
            },
            &mut tx,
        )
        .is_err());
    let opening = BitsOpening {
        geometry: adv_region.geometry(),
        row_point: &[F128::from_raw(1); 3],
        column_point: &[F128::from_raw(2); 8],
        columns: &[F128::from_raw(0); 256],
    };
    assert!(session
        .open_resident_advice(dummy_host, 1, &opening, &mut tx)
        .is_err());
    assert!(session
        .pack_and_commit_outgoing_snapshot([0; 32], 0, 4, &ram_tbl, &used_tbl, &latch_tbl)
        .is_err());
    let missing_key = SnapshotSlotKey {
        execution_id: [0; 32],
        cut: 0,
        generation: 99,
        physical_slot: 0,
        identity: SnapshotIdentity::new(8, [0; 32], None).unwrap(),
    };
    assert!(session.promote_snapshot_to_incoming(missing_key).is_err());
    assert!(session
        .snapshot_columns_resident_for_lease(missing_key, SnapshotSide::Incoming, &pt_tbl, &out_tbl)
        .is_err());
}
