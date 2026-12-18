#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "bounded adversarial record fixtures"
)]

use super::gf_tests::class_allowed;
use super::BinaryRecordTable;
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_arith::family::dyadic_tiles::DyadicTiledTable;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_kernels::link::{ColumnTable, ProductTerm, RecordKernel};
use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::gather::SourceIndex;
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::stages::link::binary::gf::packed_claim;
use binary_jolt_verifier::stages::link::binary::{
    self as verifier_binary, BinaryRead, BinaryRecordShape,
};
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::{One, Zero, F128};
use jolt_transcript::{protocol_tag, prover_transcript, Keccak};
use rayon::ThreadPoolBuilder;

#[cfg(feature = "test-utils")]
use crate::witness_fixtures::binary_fixture as fixture;

pub(super) struct Fixture {
    pub(super) descriptor: FamilyDescriptor,
    pub(super) shape: BinaryRecordShape,
    pub(super) r_bit: Vec<F128>,
    pub(super) r_3: Vec<F128>,
}

impl Fixture {
    pub(super) fn new(gf: bool, n: usize, log_T: usize) -> Self {
        let configuration = Configuration::RV64I.with(if gf { Addon::Xgf128 } else { Addon::Zbc });
        let layout = Layout::new_with_configuration(8, 8, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let descriptor = FamilyDescriptor::new(&layout, log_T, &entries, &[1 + n as u8]).unwrap();
        let shape = verifier_binary::shapes(&descriptor).unwrap().remove(0);
        Self {
            descriptor,
            shape,
            r_bit: point(6, 17),
            r_3: point(log_T, 43),
        }
    }
}

pub(super) fn point(bits: usize, seed: u128) -> Vec<F128> {
    (0..bits)
        .map(|i| F128::from_raw(seed + 31 * i as u128))
        .collect()
}

// keep: (e) Only the class from the public tile may place a call, even at rank zero.
#[test]
fn replay_masks_exhaust_all_assignments_modes_and_small_domain_pointers() {
    for gf in [false, true] {
        let f = Fixture::new(gf, 0, if gf { 3 } else { 2 });
        for cycle in 0..1 << f.r_3.len() {
            for flavour in 0..3 {
                for mask in 0_u8..8 {
                    assert_eq!(
                        class_allowed(&f.shape, cycle, flavour, mask),
                        mask == 1 << flavour
                    );
                }
            }
        }
    }
}

// keep: (e) A pair of replay classes cannot supply the single public class.
#[test]
fn each_two_class_mask_is_invalid() {
    for gf in [false, true] {
        let f = Fixture::new(gf, 0, 3);
        for mask in [3, 5, 6] {
            assert!(!class_allowed(&f.shape, 0, 0, mask));
        }
    }
}

fn coverage_case(gf: bool, cycles: &[u64]) -> bool {
    let f = Fixture::new(gf, 2, 3);
    let table = if gf {
        let records = cycles
            .iter()
            .map(|&cycle| GfRecord::new(cycle, 0, [3, 5], 0).unwrap())
            .collect::<Vec<_>>();
        BinaryRecordTable::gf(&records, &f.shape).unwrap()
    } else {
        let records = cycles
            .iter()
            .map(|&cycle| CarrylessRecord::new(cycle, 0, 3, 5).unwrap())
            .collect::<Vec<_>>();
        BinaryRecordTable::carryless(&records, &f.shape).unwrap()
    };
    f.record_proof(&table, cycles.len(), &[1], F128::zero()).0
}

#[test]
fn coverage_rejects_zero_records() {
    for gf in [false, true] {
        assert!(!coverage_case(gf, &[]), "gf={gf}");
    }
}

// keep: (e) two identical records cancel the only call's coverage in characteristic two
#[test]
fn coverage_rejects_two_records() {
    for gf in [false, true] {
        assert!(!coverage_case(gf, &[1, 1]), "gf={gf}");
    }
}

// keep: (c) an odd multiplicity preserves the call's coverage
#[test]
fn coverage_accepts_one_and_three_records() {
    for gf in [false, true] {
        assert!(coverage_case(gf, &[1]), "gf={gf}");
        assert!(coverage_case(gf, &[1, 1, 1]), "gf={gf}");
    }
}

// keep: (c) only the live cycle-zero record contributes to coverage and the high write
#[test]
fn cycle_zero_pair_and_unused_records_share_a_pointer() {
    use binary_jolt_verifier::points::eq_index;
    let f = Fixture::new(true, 2, 3);
    let record = GfRecord::new(0, 0, [1 << 127, 1], 0).unwrap();
    let mut table = BinaryRecordTable::gf(&[record], &f.shape).unwrap();
    let high = eq_index(&f.r_3, 0).unwrap() * eq_index(&f.r_bit, 63).unwrap();
    assert!(f.record_proof(&table, 1, &[0], high).0);
    table.groups[0].set(1, 63, true).unwrap();
    assert!(!f.record_proof(&table, 1, &[0], high).0);
}

#[test]
fn coverage_rejects_a_non_lane_pointer() {
    for gf in [false, true] {
        assert!(!coverage_case(gf, &[4]), "gf={gf}");
    }
}

#[test]
fn gf_coverage_rejects_an_extra_record_at_the_next_cycle() {
    assert!(!coverage_case(true, &[1, 2]));
}

#[test]
fn gf_coverage_rejects_a_record_moved_to_the_last_cycle() {
    assert!(!coverage_case(true, &[7]));
}

// keep: (e) An odd mask cannot pass as a single class.
#[test]
fn three_class_mask_is_invalid() {
    for gf in [false, true] {
        let f = Fixture::new(gf, 0, 3);
        assert!(!class_allowed(&f.shape, 1, 0, 7));
    }
}

// keep: (e) Both virtual operands are independently bound even when their product vanishes.
#[test]
fn coherent_operand_forgery_changes_the_input_gather() {
    for gf in [false, true] {
        for (index, source) in [SourceId::Rs1Value, SourceId::Rs2Value]
            .into_iter()
            .enumerate()
        {
            assert_word_bound(gf, source, index);
        }
    }
}

fn assert_word_bound(is_gf: bool, source: SourceId, index: usize) {
    use binary_jolt_verifier::bitz::bridge::gf;
    let class = if is_gf {
        RecordType::GfMultiply(0)
    } else {
        RecordType::CarrylessMultiply(0)
    };
    let records = RecordEntries::new([RecordEntry::new(class, 1, Some(1)).unwrap()]).unwrap();
    let gather = |value| {
        let mut transcript = prover_transcript::<Keccak>(&protocol_tag(b"gf-word"), b"");
        let mut claims = [F128::zero(); 3];
        claims[index] = value;
        gf::register(class.family(), &records, &[], claims, &[], &mut transcript).unwrap()
    };
    let honest = gather(F128::zero());
    let forged = gather(F128::one());
    let slot = SourceIndex::new(honest.iter().map(|g| g.source))
        .unwrap()
        .slot(source)
        .unwrap();
    let weight = honest[slot]
        .omega
        .evaluate(&[], &[F128::zero(); 6])
        .unwrap();
    let unscale = if source == SourceId::RdPreHi {
        F128::from_raw(1 << 64)
    } else {
        F128::one()
    };
    let target = |claims: &[SourceGather]| claims.iter().map(|g| g.value).sum::<F128>();
    assert_ne!(weight, F128::zero());
    assert_eq!(weight, unscale * (target(&honest) + target(&forged)));
}

// keep: (e) a false high destination changes the virtual product in a multiply
#[test]
fn gf_record_rejects_wrong_extra_word() {
    assert_word_bound(true, SourceId::RdPreHi, 2);
}

// keep: (e) the increment from register value evaluation is zero at cycles with no pair call
#[test]
fn gf_record_rejects_increment_on_a_non_pair_cycle() {
    let mut f = Fixture::new(true, 0, 3);
    f.r_3.fill(F128::zero());
    let table =
        BinaryRecordTable::gf(&[GfRecord::new(1, 0, [1 << 64, 1], 0).unwrap()], &f.shape).unwrap();
    assert!(f.record_proof(&table, 1, &[1], F128::zero()).0);
    assert!(!f.record_proof(&table, 1, &[1], F128::one()).0);
}

// keep: (e) an unused record's product must contribute zero to the register increment
#[test]
fn gf_record_rejects_increment_from_an_unused_product() {
    let f = Fixture::new(true, 0, 3);
    let mut table = BinaryRecordTable::gf(&[], &f.shape).unwrap();
    assert!(f.record_proof(&table, 0, &[], F128::zero()).0);
    assert!(!f.record_proof(&table, 0, &[], F128::one()).0);
    table.groups[0].set(0, 0, true).unwrap();
    assert!(!f.record_proof(&table, 0, &[], F128::zero()).0);
}

// keep: (e) a single record still binds the product when there are no record rounds
#[test]
fn zero_call_dimension_keeps_product_checks_including_cl_bit_127() {
    for gf in [false, true] {
        let mut f = Fixture::new(gf, 0, 3);
        if gf {
            f.check_gf_mutations();
            continue;
        }
        f.r_bit.fill(F128::zero());
        assert_eq!(f.shape.rounds(), 0);
        let record = CarrylessRecord::new(1, 0, 3, 5).unwrap();
        let table = BinaryRecordTable::carryless(&[record], &f.shape).unwrap();
        assert!(f.record_proof(&table, 1, &[1], F128::zero()).0);
        let records =
            RecordEntries::new([
                RecordEntry::new(RecordType::CarrylessMultiply(0), 1, Some(1)).unwrap(),
            ])
            .unwrap();
        let rects = &f.descriptor.binary()[0].rects;
        let claim = packed_claim(&f.shape, rects, &[], F128::zero(), &records).unwrap();
        for column in [0, 63] {
            let (x, y) = rects[0].cell(column);
            assert_eq!(
                claim.lifted_at_cell(x, y),
                F128::from_raw(1 << (64 + column))
            );
        }
    }
}

// keep: (e) Each product endpoint binds the trace and committed parts independently.
#[test]
fn binary_record_batches_reject_mutated_words_classes_cycles_and_counts() {
    for n in [0, 2] {
        Fixture::new(true, n, 8).check_gf_mutations();
        let f = Fixture::new(false, n, 8);
        let calls = (0..if n == 0 { 1 } else { 3 })
            .map(|class| {
                CarrylessRecord::new(19 + u64::from(class), class, 1 << 63, u64::MAX).unwrap()
            })
            .collect::<Vec<_>>();
        let cycles = calls.iter().map(|r| r.cycle).collect::<Vec<_>>();
        let table = BinaryRecordTable::carryless(&calls, &f.shape).unwrap();
        assert!(f.record_proof(&table, calls.len(), &cycles, F128::zero()).0);
        assert!(
            !f.record_proof(&table, calls.len(), &cycles[1..], F128::zero())
                .0
        );
        let mut moved = table.clone();
        for (column, value) in f.shape.pointer().encode(7).unwrap().into_iter().enumerate() {
            moved.groups[1].set(0, column, value.is_one()).unwrap();
        }
        assert!(!f.record_proof(&moved, calls.len(), &cycles, F128::zero()).0);
        let tiles = DyadicTiledTable::from_counts(
            &[RecordType::CarrylessMultiply(1)],
            &[calls.len() as u32],
        )
        .unwrap();
        assert!(BinaryRecordTable::carryless_tiled(&calls, &f.shape, &tiles).is_err());
    }
}

// keep: (e) Only Zbc gates the packed word by the public live mask.
#[test]
fn unused_zbc_words_are_inert_but_gf_increments_are_ungated() {
    for gf in [false, true] {
        let f = Fixture::new(gf, 0, 3);
        if gf {
            let mut table = BinaryRecordTable::gf(&[], &f.shape).unwrap();
            assert!(f.record_proof(&table, 0, &[], F128::zero()).0);
            table.groups[0].set(0, 63, true).unwrap();
            assert!(!f.record_proof(&table, 0, &[], F128::zero()).0);
            continue;
        }
        let mut table = BinaryRecordTable::carryless(&[], &f.shape).unwrap();
        table.groups[0].set(0, 63, true).unwrap();
        assert!(f.record_proof(&table, 0, &[], F128::zero()).0);
        let records =
            RecordEntries::new([
                RecordEntry::new(RecordType::CarrylessMultiply(0), 1, Some(0)).unwrap(),
            ])
            .unwrap();
        let rects = &f.descriptor.binary()[0].rects;
        let claim = packed_claim(&f.shape, rects, &[], F128::zero(), &records).unwrap();
        let (x, y) = rects[0].cell(63);
        assert_eq!(claim.lifted_at_cell(x, y), F128::zero());
        assert!(packed_claim(&f.shape, rects, &[], F128::one(), &records).is_err());
    }
}

#[test]
fn pointer_certificates_reject_missing_multi_hot_and_nonzero_dead_digits() {
    for gf in [false, true] {
        let f = Fixture::new(gf, 0, 3);
        let good = if gf {
            BinaryRecordTable::gf(&[], &f.shape).unwrap()
        } else {
            BinaryRecordTable::carryless(&[], &f.shape).unwrap()
        };
        let aux = good.groups.len() - 1;
        let chunk = f.shape.pointer().chunks()[0].columns.clone();
        for attack in 0..4 {
            let mut bad = good.clone();
            match attack {
                0 => {
                    for column in chunk.clone() {
                        bad.groups[aux].set(0, column, false).unwrap();
                    }
                }
                1 => bad.groups[aux].set(0, chunk.start + 1, true).unwrap(),
                2 => {
                    bad.groups[aux].set(0, chunk.start + 1, true).unwrap();
                    bad.groups[aux].set(0, chunk.start + 2, true).unwrap();
                }
                3 => {
                    bad.groups[aux].set(0, chunk.start, false).unwrap();
                    bad.groups[aux].set(0, chunk.start + 1, true).unwrap();
                }
                _ => unreachable!(),
            }
            let accepted = f.record_proof(&bad, 0, &[], F128::zero()).0;
            assert!(!accepted, "gf={gf} attack={attack}");
        }
    }
}

#[test]
fn field_reads_preserve_affine_values_on_non_boolean_inputs() {
    let values = [
        F128::zero(),
        F128::one(),
        F128::from_raw(0x8000_0000_0000_0000_1234_5678_9abc_def0),
        F128::from_raw(7),
    ];
    let weights = vec![
        F128::from_raw(9),
        F128::from_raw(11),
        F128::from_raw(1 << 127),
        F128::zero(),
    ];
    let constant = F128::from_raw(0x87);
    let read = BinaryRead {
        group: 0,
        weights,
        constant,
    };
    let kernel = RecordKernel::new(
        2,
        [
            values.to_vec(),
            read.weights.clone(),
            vec![F128::one(), F128::zero(), F128::zero(), F128::zero()],
        ]
        .into_iter()
        .map(|values| ColumnTable {
            values,
            variables: vec![true; 2],
        })
        .collect(),
        vec![
            ProductTerm {
                coefficient: F128::one(),
                factors: vec![0, 1],
            },
            ProductTerm {
                coefficient: constant,
                factors: vec![2],
            },
        ],
    )
    .unwrap();
    assert_eq!(
        kernel.initial_sum(),
        F128::from_raw(0xc000_0000_0000_0004_b253_4f93_4dac_a083)
    );
    assert_eq!(
        read.evaluate(&values).unwrap(),
        F128::from_raw(0xc000_0000_0000_0004_b253_4f93_4dac_a083)
    );
    assert!(read.evaluate(&values[..3]).is_err());
}

fn threshold_batch() -> (Fixture, BinaryRecordTable, Vec<u64>) {
    let f = Fixture::new(false, 10, 12);
    assert_eq!(1 << f.shape.rounds(), 1024);
    let records = (0..1 << f.shape.records())
        .map(|i| {
            CarrylessRecord::new(
                (2 * i + 1) as u64,
                (i % 3) as u8,
                i as u64 + 1,
                0x8123_4567_89ab_cdef,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let cycles = records.iter().map(|record| record.cycle).collect();
    let table = BinaryRecordTable::carryless(&records, &f.shape).unwrap();
    (f, table, cycles)
}

#[test]
fn deterministic_record_batches_cross_the_parallel_read_threshold() {
    let (f, table, link) = threshold_batch();
    assert!(f.record_proof(&table, link.len(), &link, F128::zero()).0);
    let f = Fixture::new(true, 10, 12);
    let (table, cycles, high) = f.gf_batch();
    assert!(f.record_proof(&table, cycles.len(), &cycles, high).0);
}

// keep: (b) the hosted binary reduction completes on a bounded Rayon pool
#[test]
fn hosted_binary_siblings_complete_on_rayon() {
    let (fixture, table, link) = threshold_batch();
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    assert!(pool.install(|| fixture
        .record_proof(&table, link.len(), &link, F128::zero())
        .0));
}

/// The parallel record-read fill replays to the same transcript: one and four
/// threads give the same proof, tensor claims and next challenge.
#[test]
fn parallel_record_reads_replay_deterministically_across_thread_counts() {
    let f = Fixture::new(true, 10, 12);
    let (table, cycles, high) = f.gf_batch();
    let run = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| f.record_proof(&table, cycles.len(), &cycles, high))
    };
    assert_eq!(run(1), run(4));
    {
        let (f, table, link) = threshold_batch();
        let run = |threads: usize| {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| f.record_proof(&table, link.len(), &link, F128::zero()))
        };
        assert_eq!(run(1), run(4));
    }
}

#[cfg(feature = "test-utils")]
mod empty_family {
    use super::{fixture, point};
    use binary_jolt_arith::{Mode, Stride};
    use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;

    use binary_jolt_verifier::claims::bytecode_read::{
        BytecodeConsumer, BytecodeReadAddressChallenges, FamilyOccupancy,
    };
    use binary_jolt_verifier::points;
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
    use binary_jolt_verifier::stages::memory::bytecode::{BytecodeReadAddress, BytecodeReadPoints};
    use binary_jolt_verifier::stages::reduce::cycles::{
        BitsReductionChallenges, BitsReductionInputClaims, BitsReductionOutputClaims,
        ChunkMirrorInputClaims, RamRaProductChallenges, RamRaProductInputClaims,
        ReduceCyclesBatchChallenges, ReduceCyclesBatchInputClaims, ReduceCyclesBatchInputPoints,
        ReduceCyclesBatchOutputClaims, ReduceCyclesBatchSumchecks,
    };
    use binary_jolt_verifier::stages::reduce::cycles::{
        BytecodeReadCycle, BytecodeReadCycleInputClaims,
    };
    use binary_jolt_verifier::statement::CheckedInputs;
    use jolt_field::{One, Zero, F128};
    use jolt_poly::UnivariatePoly;
    use jolt_protocol_traits::claims::SumcheckChallenges;
    use jolt_sumcheck::{ClearSumcheckRecorder, SumcheckProof, SumcheckRecorder};
    use jolt_transcript::NoCommitment;
    use jolt_transcript::{protocol_tag, prover_transcript, Keccak};
    use jolt_verifier::VerifierError;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    #[test]
    fn an_executing_binary_lane_cannot_hide_behind_an_empty_family() {
        for kind in [1, 4] {
            for mode in [ProgramMode::Public, ProgramMode::Committed] {
                let configuration = fixture::family_configuration(kind);
                let elf = build_elf64(&fixture::single_record_words(kind), &[], StrtabOrder::GnuLd);
                let prepared = fixture::prepare_elf(&elf, configuration, mode, &[]);
                let witness = &prepared.witness;
                let log_t = usize::from(prepared.witness.trace_exponent().unwrap().get());
                let checked = CheckedInputs::of_header(
                    prepared.preprocessing.verifier(),
                    &prepared.statement,
                    witness.trace_exponent().unwrap(),
                    witness.layout().log_K_ram() as u8,
                    &[0],
                    witness.final_pc(),
                )
                .unwrap();
                assert_eq!(checked.families().binary(), []);
                let index = witness
                    .bytecode()
                    .rows()
                    .iter()
                    .position(|row| {
                        row.mode == Some(if kind == 1 { Mode::Gf(0) } else { Mode::Cl(0) })
                            && Stride::FULL.is_text_pc(row.pc)
                    })
                    .unwrap();
                let bytecode_point = (0..checked.log_K_bytecode())
                    .map(|bit| F128::from_raw(((index >> bit) & 1) as u128))
                    .collect::<Vec<_>>();
                let points = BytecodeReadPoints::configured(
                    configuration,
                    &vec![F128::zero(); SHORT_VARIABLES],
                    vec![F128::zero(); configuration.log_register_count()],
                    point(log_t, 19),
                    point(log_t, 23),
                    point(log_t, 29),
                )
                .unwrap();
                let address = BytecodeReadAddress::new(
                    witness.bytecode().pc_base(),
                    checked.log_K_bytecode(),
                    points.clone(),
                    prepared.preprocessing.program().metadata().entry_pc,
                    witness.final_pc(),
                    configuration,
                    witness.bytecode().extent(),
                )
                .unwrap();
                // Isolate the empty-family coverage term; all native claims are zero.
                let mut coefficients = BytecodeReadAddressChallenges::from_transcript_values(
                    std::iter::repeat_n(F128::zero(), 17),
                )
                .unwrap();
                coefficients.exit = configuration.ap().then_some(F128::zero());
                coefficients.family =
                    BytecodeConsumer::present(configuration, FamilyOccupancy::EMPTY)
                        .into_iter()
                        .filter(|(_, claim)| *claim != BytecodeConsumer::Exit)
                        .map(|(id, claim)| (id, claim, F128::one()))
                        .collect();
                let weights = address.public_weights(&coefficients).unwrap();
                let bytecode = witness.bytecode();
                let pc = bytecode.pc_at_index(index).unwrap();
                let folds = weights.row(&bytecode.rows()[index], pc).unwrap();
                let cycle = BytecodeReadCycle::new(
                    checked.layout(),
                    folds,
                    bytecode_point,
                    points.r_3,
                    points.r_4,
                    points.r_5,
                )
                .unwrap();
                let mut batch =
                    ReduceCyclesBatchSumchecks::for_geometry(log_t, checked.layout()).unwrap();
                batch.bytecode_read_cycle = cycle;
                let input_points = ReduceCyclesBatchInputPoints {
                    bytecode_read_cycle: batch.bytecode_read_cycle.input_points(),
                    ram_ra_product: batch.ram_ra_product.input_points(),
                    bits_reduction: batch.bits_reduction.input_points(),
                    chunk_mirror: batch.chunk_mirror.input_points(),
                };
                let inputs = ReduceCyclesBatchInputClaims {
                    bytecode_read_cycle: BytecodeReadCycleInputClaims {
                        address_claim: F128::zero(),
                    },
                    ram_ra_product: RamRaProductInputClaims::default(),
                    bits_reduction: BitsReductionInputClaims::default(),
                    chunk_mirror: ChunkMirrorInputClaims::default(),
                };
                let isolate = |mut challenges: ReduceCyclesBatchChallenges<F128>| {
                    challenges.ram_ra_product = RamRaProductChallenges::from_transcript_values(
                        std::iter::repeat_n(F128::zero(), 2),
                    )
                    .unwrap();
                    challenges.bits_reduction = BitsReductionChallenges::from_transcript_values(
                        std::iter::repeat_n(F128::zero(), 6),
                    )
                    .unwrap();
                    challenges.chunk_mirror.mu.fill(F128::zero());
                    challenges
                };
                let transcript =
                    || prover_transcript::<Keccak>(&protocol_tag(b"empty-binary-coverage"), b"");
                let mut prover = transcript();
                let challenges = isolate(batch.draw_challenges(&mut prover).unwrap());
                let mut recorder = ClearSumcheckRecorder::new();
                let (head, _) = batch
                    .begin_batch(&inputs, &challenges, &mut recorder, &mut prover)
                    .unwrap();
                // The adversary proves its false zero lane claim with zero round polynomials,
                // while the endpoint is still tied to the actual committed trace.
                let polynomial = UnivariatePoly::new(vec![F128::zero(); head.max_degree + 1]);
                let endpoint = (0..head.max_num_vars)
                    .map(|_| {
                        recorder
                            .absorb_round_with_encoding(
                                &polynomial,
                                head.max_degree,
                                BINARY_ROUND_ENCODING,
                                &mut prover,
                            )
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                let equality = points::equality_table(&endpoint).unwrap();
                let columns = (0..checked.layout().columns())
                    .map(|column| {
                        equality
                            .iter()
                            .enumerate()
                            .map(|(cycle, &weight)| {
                                let row =
                                    &witness.bits()[(column / 256) * witness.cycle_count() + cycle];
                                weight
                                    * F128::from_raw(u128::from(
                                        (row[(column % 256) / 64] >> (column % 64)) & 1,
                                    ))
                            })
                            .sum::<F128>()
                    })
                    .collect::<Vec<_>>();
                let outputs = ReduceCyclesBatchOutputClaims {
                    bytecode_read_cycle: batch.bytecode_read_cycle.project(&columns).unwrap(),
                    ram_ra_product: batch.ram_ra_product.project(&columns).unwrap(),
                    chunk_mirror: batch.chunk_mirror.project(&columns).unwrap(),
                    bits_reduction: BitsReductionOutputClaims { columns },
                };
                let recorded = recorder.finish(&[], &mut prover).unwrap();
                let mut verifier = transcript();
                let challenges = isolate(batch.draw_challenges(&mut verifier).unwrap());
                assert!(
                    matches!(
                        batch.verify_clear(
                            &inputs,
                            &input_points,
                            &challenges,
                            &outputs,
                            &SumcheckProof::<F128, NoCommitment>::from(recorded.proof),
                            &mut verifier,
                            0
                        ),
                        Err(VerifierError::StageClaimOutputMismatch { .. })
                    ),
                    "kind={kind}, mode={mode:?}"
                );
            }
        }
    }
}
