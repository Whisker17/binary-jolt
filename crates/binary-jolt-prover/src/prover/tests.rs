#[expect(
    dead_code,
    reason = "the shared fixture also serves the integration corpus and benchmark"
)]
pub(super) mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/binary_multiply.rs"
    ));
}

use self::fixture::Prepared;
use super::{admit, prove, prove_typed, prove_wide, CpuBackend, SourcePreparation};
use crate::backend::BinaryJoltBackend;
use crate::commitment::transparent::TransparentBits;
use crate::error::BinaryJoltProverError;
use crate::plane::{Witness, WitnessTrace};
use crate::witness_fixtures::asm;
use binary_jolt_arith::{Addon, Configuration, FamilyKind};
use binary_jolt_kernels::source::trace::HostTraceColumns;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use jolt_field::F128;
use std::sync::Arc;

// keep: (c) tied singleton tiles in a capacity-three family reduce all four product claims
#[test]
fn binary_product_endpoints_match_boolean_sums_at_random_points() {
    use crate::stages::hosted::gf;
    use binary_jolt_verifier::bitz::bridge::gf::register;
    use binary_jolt_verifier::points::{eq, eq_index};
    use binary_jolt_verifier::stages::link::binary::{gf::packed_claim, shapes};
    use jolt_transcript::{protocol_tag, prover_transcript, Keccak};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    let words = [
        asm::addi(2, 0, -3),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, -5),
        asm::addi(5, 0, 2),
        asm::addi(6, 0, 7),
        asm::addi(7, 0, 4),
        fixture::binary_word(0x33, 5, 2, 14, 2, 4),
        fixture::binary_word(0x33, 5, 3, 13, 2, 4),
        fixture::binary_word(0x33, 5, 1, 12, 2, 4),
        fixture::binary_word(0xb, 0x60, 2, 6, 2, 4),
        fixture::binary_word(0xb, 0x60, 1, 6, 2, 4),
        fixture::binary_word(0xb, 0x60, 0, 6, 2, 4),
        asm::jolt_success(),
    ];
    let prepared = fixture::prepare_elf(
        &build_elf64(&words, &[], StrtabOrder::GnuLd),
        Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc),
        ProgramMode::Public,
        &[],
    );
    let witness = &prepared.witness;
    let (checked, _, trace, family) =
        admit(&prepared.preprocessing, &prepared.statement, witness).unwrap();
    let records = checked.records().unwrap();
    let shapes = shapes(checked.families()).unwrap();
    let rows = family
        .as_ref()
        .unwrap()
        .committed_trace(trace, checked.families())
        .unwrap();
    let mask = u128::from(u64::MAX);
    let (left, right) = (mask - 2, mask - 4);
    let [a, b, d] = [left | (1 << 64), right | (2 << 64), 7 | (4 << 64)].map(F128::from_raw);
    let horner = d * a + b;
    let product = a * b;
    let [x, y] = [left, right].map(F128::from_raw);
    let mut rng = StdRng::seed_from_u64(0x5847_4631_3238);
    for _ in 0..4 {
        let products = gf::prepare(&checked, Some(witness), family.as_ref()).unwrap();
        assert_eq!(products.len(), 2);
        for (index, (forms, kind, native)) in products.into_iter().enumerate() {
            assert_eq!(records.family_capacity(kind), 3);
            assert_eq!(forms.rounds, 2);
            // The classes tie by size. Their public order reverses the guest's instruction order.
            let direct = if kind == FamilyKind::GfMultiply {
                let row = |l: F128, r: F128, delta: F128| {
                    let high = F128::from_raw(delta.to_raw() & !mask);
                    [l, r, l * r + high, high]
                };
                [row(a, b, horner), row(a, b, product), row(d, a, d + horner)]
            } else {
                assert_eq!(kind, FamilyKind::CarrylessMultiply);
                [0, 64, 63].map(|shift| {
                    let written = F128::from_raw((x * y).to_raw() & (mask << shift));
                    [x, y, written, x * y + written]
                })
            };
            let mut point = || [(); 2].map(|()| F128::from_raw(rng.gen::<u128>() | 2));
            let tau = point();
            let rho = point();
            let mut member = forms.member(&tau).unwrap();
            let mut claim = member.input_claim();
            let mut bind = None;
            for (round, challenge) in rho.into_iter().enumerate() {
                let message = member.prove_round(bind, round, claim).unwrap();
                assert_eq!(
                    message.evaluate(F128::default()) + message.evaluate(F128::from_raw(1)),
                    claim
                );
                claim = message.evaluate(challenge);
                bind = Some(challenge);
            }
            member.finish_rounds(rho[1]).unwrap();
            let mut expected = [F128::default(); 4];
            for (rank, row) in direct.into_iter().enumerate() {
                let weight = eq_index(&rho, rank).unwrap();
                for (sum, value) in expected.iter_mut().zip(row) {
                    *sum += weight * value;
                }
            }
            assert_eq!(member.output_claims().unwrap(), expected);
            let [l, r, p, high] = expected;
            assert_eq!(claim, eq(&tau, &rho).unwrap() * (l * r + p + high));

            let mut transcript = prover_transcript::<Keccak>(
                &protocol_tag(b"binary product"),
                &rng.gen::<[u8; 32]>(),
            );
            let gathers = register(kind, records, &rho, [l, r, p], &tau, &mut transcript).unwrap();
            assert_eq!(gathers.len(), native.sources.len());
            let mut sum = F128::default();
            for (gather, column) in gathers.iter().zip(&native.sources) {
                assert_eq!(gather.source, column.source);
                for (rank, &cycle) in native.record_cycles.iter().enumerate() {
                    let record = [0, 1].map(|i| F128::from_raw(((rank >> i) & 1) as u128));
                    let word = column.values.word(cycle);
                    for bit in 0..64_u64 {
                        if word >> bit & 1 == 1 {
                            let bits = [0, 1, 2, 3, 4, 5]
                                .map(|i| F128::from_raw(u128::from((bit >> i) & 1)));
                            sum += gather.omega.evaluate(&record, &bits).unwrap();
                        }
                    }
                }
            }
            assert_eq!(sum, gathers.iter().map(|g| g.value).sum::<F128>());

            let rects = &checked.families().binary()[index].rects;
            let claim = packed_claim(&shapes[index], rects, &rho, expected[3], records).unwrap();
            let mut actual = F128::default();
            for (row, words) in rows.iter().enumerate() {
                for (limb, &word) in words.iter().enumerate() {
                    for bit in 0..64 {
                        if word >> bit & 1 == 1 {
                            actual += claim.lifted_at_cell(64 * limb + bit, row as u64);
                        }
                    }
                }
            }
            assert_eq!(actual, claim.value);
        }
    }
}

// keep: (e) the product still binds both outputs without a record round
#[test]
fn zero_dimensional_full_proofs_reject_false_binary_products() {
    use crate::plane::BinaryJoltWitness;
    use binary_jolt_verifier::stages::link::binary::shapes;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    for kind in [1, 4] {
        let configuration = fixture::family_configuration(kind);
        let elf = build_elf64(&fixture::single_record_words(kind), &[], StrtabOrder::GnuLd);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let prepared = fixture::prepare_elf(&elf, configuration, mode, &[]);
            let mut bits = prepared.witness.bits().to_vec();
            bits[4][0] ^= 1;
            let witness = BinaryJoltWitness::from_bits(
                prepared.witness.layout().clone(),
                prepared.preprocessing.shared_bytecode().clone(),
                Arc::from(bits),
                prepared.witness.initial_ram().to_vec(),
                prepared.witness.final_pc(),
            )
            .unwrap();
            let (checked, log_K_ram, trace, mut family) =
                admit(&prepared.preprocessing, &prepared.statement, &witness).unwrap();
            assert_eq!(checked.families().exponents(), [1]);
            let shapes = shapes(checked.families()).unwrap();
            assert_eq!(shapes[0].rounds(), 0);
            let table = &mut family.as_mut().unwrap().binary_tables_mut()[0];
            let group = &mut table.groups[0];
            let column = 0;
            group
                .set(0, column, !group.bit(0, column).unwrap())
                .unwrap();
            // Commit both the false low destination and the changed product word.
            let (forged, _) = prove_typed::<TransparentBits, BinaryJoltTranscript, u64>(
                &prepared.preprocessing,
                checked,
                log_K_ram,
                trace,
                family,
                &BinaryJoltBackend::optimized(),
                &CpuBackend,
                &(),
                SourcePreparation::Cpu,
                |_| {},
            )
            .unwrap();
            assert_eq!(
                inspect(
                    &forged,
                    prepared.preprocessing.verifier(),
                    &prepared.statement
                )
                .unwrap()
                .exponents(),
                [1]
            );
            assert!(
                verify(VerifyRequest::bytes(
                    prepared.preprocessing.verifier(),
                    &prepared.statement,
                    &forged,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
                .is_err(),
                "kind {kind}, mode {mode:?}"
            );
        }
    }
}

fn zbc_singleton(funct3: u32) -> Prepared {
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
    let mut words = fixture::single_record_words(4);
    words[4] = fixture::binary_word(0x33, 5, funct3, 8, 2, 4);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    fixture::prepare_elf(
        &elf,
        fixture::family_configuration(4),
        ProgramMode::Public,
        &[],
    )
}

// keep: (e) the product binds H except for bit 63 of CLMULR
#[test]
fn zbc_product_binds_the_committed_complement_of_each_output() {
    use binary_jolt_verifier::error::BinaryJoltVerifierError;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    for funct3 in [1, 3, 2] {
        let prepared = zbc_singleton(funct3);
        for bit in (0..64).filter(|&bit| funct3 == 2 || bit == 0 || bit == 63) {
            let (checked, log_K_ram, trace, mut family) = admit(
                &prepared.preprocessing,
                &prepared.statement,
                &prepared.witness,
            )
            .unwrap();
            let group = &mut family.as_mut().unwrap().binary_tables_mut()[0].groups[0];
            group.set(0, bit, !group.bit(0, bit).unwrap()).unwrap();
            let (proof, _) = prove_typed::<TransparentBits, BinaryJoltTranscript, u64>(
                &prepared.preprocessing,
                checked,
                log_K_ram,
                trace,
                family,
                &BinaryJoltBackend::optimized(),
                &CpuBackend,
                &(),
                SourcePreparation::Cpu,
                |_| {},
            )
            .unwrap();
            let result = verify(VerifyRequest::bytes(
                prepared.preprocessing.verifier(),
                &prepared.statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ));
            if funct3 == 2 && bit == 63 {
                result.unwrap();
            } else {
                let error = result.err();
                assert!(
                    matches!(
                        error,
                        Some(BinaryJoltVerifierError::Batch {
                            batch: "spartan.outer",
                            ..
                        })
                    ),
                    "funct3={funct3} bit={bit}: {error:?}"
                );
            }
        }
    }
}

// keep: (e) unused H is free, while the live class and every padding pointer are bound
#[test]
fn zbc_class_omission_zero_live_and_padding() {
    use crate::stages::link::binary::BinaryRecordTable;
    use binary_jolt_arith::family::binary::CarrylessRecord;
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_verifier::error::BinaryJoltVerifierError;
    use binary_jolt_verifier::stages::link::binary::shapes;
    use binary_jolt_verifier::statement::CheckedInputs;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;

    let prepared = zbc_singleton(2);
    let witness = &prepared.witness;
    let class = |index, capacity, count| {
        RecordEntry::new(RecordType::CarrylessMultiply(index), capacity, Some(count)).unwrap()
    };
    // CLMULH and CLMULR both write zero for 3 times 5 and retain the same H.
    for (entries, wrong_pointer, rejection) in [
        (vec![class(2, 3, 1)], false, None),
        (vec![class(2, 3, 1)], true, Some("memory.bytecode")),
        (vec![class(1, 1, 1)], false, Some("router.cycles")),
        (
            vec![class(1, 1, 1), class(2, 1, 0)],
            false,
            Some("router.cycles"),
        ),
    ] {
        let (original, log_K_ram, trace, mut family) =
            admit(&prepared.preprocessing, &prepared.statement, witness).unwrap();
        let checked = CheckedInputs::of_record_header(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            witness.trace_exponent().unwrap(),
            log_K_ram,
            RecordEntries::new(entries).unwrap(),
            witness.final_pc(),
            false,
        )
        .unwrap();
        let table = &mut family.as_mut().unwrap().binary_tables_mut()[0];
        let cycle = table
            .cycle(0, &shapes(original.families()).unwrap()[0])
            .unwrap();
        let shape = &shapes(checked.families()).unwrap()[0];
        *table = BinaryRecordTable::carryless(
            &[CarrylessRecord::new(cycle as u64, 2, 3, 5).unwrap()],
            shape,
        )
        .unwrap();
        for rank in 1..checked
            .records()
            .unwrap()
            .family_capacity(FamilyKind::CarrylessMultiply) as usize
        {
            assert_eq!(table.cycle(rank, shape).unwrap(), 0);
            table.groups[0].set(rank, rank, true).unwrap();
        }
        if wrong_pointer {
            for (column, bit) in shape.pointer().encode(1).unwrap().into_iter().enumerate() {
                table.groups[1]
                    .set(1, column, bit != F128::default())
                    .unwrap();
            }
        }
        let (proof, _) = prove_typed::<TransparentBits, BinaryJoltTranscript, u64>(
            &prepared.preprocessing,
            checked,
            log_K_ram,
            trace,
            family,
            &BinaryJoltBackend::optimized(),
            &CpuBackend,
            &(),
            SourcePreparation::Cpu,
            |_| {},
        )
        .unwrap();
        let result = verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ));
        if let Some(expected) = rejection {
            let error = result.err();
            assert!(
                matches!(error, Some(BinaryJoltVerifierError::Batch { batch, .. }) if batch == expected),
                "expected {expected}, got {error:?}"
            );
        } else {
            result.unwrap();
        }
    }
}

// keep: (e) false Xgf128 padding and class claims must fail even with freshly committed records
#[test]
fn gf_record_padding_and_zero_live_class_are_bound() {
    use crate::stages::link::binary::BinaryRecordTable;
    use binary_jolt_arith::family::binary::GfRecord;
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_verifier::error::BinaryJoltVerifierError;
    use binary_jolt_verifier::stages::link::binary::shapes;
    use binary_jolt_verifier::statement::CheckedInputs;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use jolt_prover::ProverError;
    use jolt_sumcheck::SumcheckError;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    let elf = build_elf64(&fixture::single_record_words(1), &[], StrtabOrder::GnuLd);
    let prepared = fixture::prepare_elf(
        &elf,
        fixture::family_configuration(1),
        ProgramMode::Public,
        &[],
    );
    let witness = &prepared.witness;
    for (relabel, padding) in [(false, 0), (false, 1), (false, 2), (true, 0)] {
        let (original, log_K_ram, trace, mut family) =
            admit(&prepared.preprocessing, &prepared.statement, witness).unwrap();
        let entries = RecordEntries::new([0, 1].map(|class| {
            RecordEntry::new(
                RecordType::GfMultiply(class),
                1 + u32::from(class),
                Some(u32::from(class == u8::from(relabel))),
            )
            .unwrap()
        }))
        .unwrap();
        let checked = CheckedInputs::of_record_header(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            witness.trace_exponent().unwrap(),
            log_K_ram,
            entries,
            witness.final_pc(),
            false,
        )
        .unwrap();
        let table = &mut family.as_mut().unwrap().binary_tables_mut()[0];
        let cycle = table
            .cycle(0, &shapes(original.families()).unwrap()[0])
            .unwrap();
        let shape = &shapes(checked.families()).unwrap()[0];
        // The destination starts at zero, so multiplication and accumulation
        // have identical products, outputs, pointers and coverage.
        *table =
            BinaryRecordTable::gf(&[GfRecord::new(cycle as u64, 0, [3, 5], 0).unwrap()], shape)
                .unwrap();
        // Two equal padding increments cancel in the high write at cycle
        // zero. The product check must still reject them at distinct ranks.
        for rank in 1..=2 {
            assert_eq!(table.cycle(rank, shape).unwrap(), 0);
            table.groups[0].set(rank, 63, rank <= padding).unwrap();
        }
        let first_product_round = 6 + checked.log_T() - shape.rounds();
        let proof = prove_typed::<TransparentBits, BinaryJoltTranscript, u64>(
            &prepared.preprocessing,
            checked,
            log_K_ram,
            trace,
            family,
            &BinaryJoltBackend::optimized(),
            &CpuBackend,
            &(),
            SourcePreparation::Cpu,
            |_| {},
        );
        let proof = match proof {
            Ok((proof, _)) => proof,
            Err(BinaryJoltProverError::Batch {
                batch: "spartan.outer",
                source,
            }) if padding != 0 => {
                let BinaryJoltProverError::Prover(ProverError::Sumcheck(
                    SumcheckError::RoundCheckFailed {
                        round,
                        expected,
                        actual,
                    },
                )) = *source
                else {
                    panic!("expected a failed product round, got {source:?}");
                };
                assert_eq!(round, first_product_round);
                assert_eq!(expected, F128::default());
                assert_ne!(actual, expected);
                continue;
            }
            Err(error) => panic!("relabel={relabel} padding={padding}: {error:?}"),
        };
        assert_eq!(
            inspect(
                &proof,
                prepared.preprocessing.verifier(),
                &prepared.statement,
            )
            .unwrap()
            .exponents(),
            [3]
        );
        let result = verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ));
        if relabel || padding != 0 {
            let batch = if relabel {
                "router.cycles"
            } else {
                "spartan.outer"
            };
            let err = result.err();
            assert!(
                matches!(err, Some(BinaryJoltVerifierError::Batch { batch: failed, .. }) if failed == batch),
                "relabel={relabel} padding={padding}: {err:?}"
            );
        } else {
            result.unwrap();
        }
    }
}

#[test]
fn wide_cpu_entry_proves_checked_binary_family_columns() {
    let configuration = Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128);
    let mut prepared = fixture::prepare(configuration, ProgramMode::Committed);
    let backend = BinaryJoltBackend::<F128, u128>::optimized();
    assert!(matches!(
        prove_wide::<TransparentBits>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &backend,
            &CpuBackend,
        ),
        Err(BinaryJoltProverError::OutputLayoutMismatch)
    ));
    let packed = match &prepared.witness.trace {
        WitnessTrace::Narrow(packed) => {
            let source = packed.trace.as_slice();
            let columns = HostTraceColumns {
                words: std::array::from_fn(|word| source.word_column(word).to_vec()),
                digits: source.digits().iter().copied().map(u128::from).collect(),
            };
            // Exercise the checked u128 CPU path without allocating the
            // large address domains needed to exceed 64 packed bits.
            let mut widened = Witness::new(
                Arc::clone(packed.trace.layout()),
                columns,
                &prepared.witness.bytecode,
            )
            .unwrap();
            widened.copy_precompile_positions_from(packed);
            widened
        }
        WitnessTrace::Wide(_) => panic!("small fixture should have narrow packed indices"),
    };
    prepared.witness.trace = WitnessTrace::Wide(packed);
    assert!(matches!(
        prove::<TransparentBits>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        ),
        Err(BinaryJoltProverError::RowCount { .. })
    ));
    let proof = prove_wide::<TransparentBits>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &backend,
        &CpuBackend,
    )
    .unwrap();
    verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
}

#[test]
fn repeated_integer_instructions_prove_and_duplicate_producer_cycles_reject() {
    use crate::integer::{IntegerRecords, IntegerWitnessError};
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_verifier::{admission::descriptor::rows, whir::WhirBits};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
    assert_eq!(
        IntegerRecords::new(&[(2, MOpcode::MUL, 0), (2, MOpcode::MUL, 0)]),
        Err(IntegerWitnessError::Order)
    );
    let configuration = Configuration::RV64I.with(Addon::M);
    let mut words = fixture::guest_words(configuration);
    let copies = [
        fixture::binary_word(0x33, 1, 0, 10, 2, 4),
        fixture::binary_word(0x33, 1, 4, 11, 10, 2),
    ];
    let _ = words.splice(
        words.len() - 1..words.len() - 1,
        copies.into_iter().cycle().take(4),
    );
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let row = rows::fixture(
            configuration,
            if mode == ProgramMode::Public { 1 } else { 2 },
        )
        .unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let prepared = fixture::prepare_elf_with_scheme::<WhirBits>(
            &elf,
            configuration,
            mode,
            &[],
            (),
            &admission,
        );
        let counts = prepared.witness.integer_records().unwrap().counts();
        assert_eq!(counts[MOpcode::MUL as usize], 3);
        assert_eq!(counts[MOpcode::DIV as usize], 3);
        assert_eq!(prepared.witness.final_registers()[10], 15);
        assert_eq!(prepared.witness.final_registers()[11], 5);
        let proof = prove::<WhirBits>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        for admission in [ByteAdmission::Execution, ByteAdmission::Integer] {
            verify(VerifyRequest::bytes(
                prepared.preprocessing.verifier(),
                &prepared.statement,
                &proof,
                admission,
                Single::default(),
            ))
            .unwrap();
        }
    }
}

// keep: (e) prepare_resident_cut binds ticket to admitted statement, role, program, and geometry before backend launch
#[test]
fn prepare_resident_cut_rejects_mismatched_ticket_binding_before_backend() {
    use super::{
        prepare_resident_cut, BoundSourcePayload, ProvingBackend, ResidentRowHandle, SourceTicket,
        SourceTicketBinding,
    };
    use crate::commitment::BitsCommitmentProver;
    use binary_jolt_verifier::continuation::Role;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct BoundValue(SourceTicketBinding, u64);
    impl BoundSourcePayload for BoundValue {
        fn ticket_binding(&self) -> SourceTicketBinding {
            self.0
        }
    }

    struct SpyBackend(AtomicUsize);
    impl ProvingBackend for SpyBackend {
        type Oracle<S: BitsCommitmentProver> = <CpuBackend as ProvingBackend>::Oracle<S>;
        type Resident = ();
        fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> Self::Oracle<S> {
            CpuBackend::from_host_state::<S>(state)
        }
        fn host_state<S: BitsCommitmentProver>(
            oracle: Self::Oracle<S>,
        ) -> Result<S::DispatchState, Self::Oracle<S>> {
            CpuBackend::host_state::<S>(oracle)
        }
        fn prepare_resident_source(
            &self,
            ticket: SourceTicket,
        ) -> Result<ResidentRowHandle, BinaryJoltProverError> {
            let _ = self.0.fetch_add(1, Ordering::Relaxed);
            let (_, value) = ticket.downcast_bound::<BoundValue>().unwrap();
            Ok(ResidentRowHandle::new(value.1))
        }
    }

    let prepared = fixture::prepare(
        Configuration::RV64I.with(Addon::Zbc),
        ProgramMode::Committed,
    );
    let (checked, _, _, _) = admit(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )
    .unwrap();
    let expected = SourceTicketBinding::from_checked(&checked).unwrap();
    let spy = SpyBackend(AtomicUsize::new(0));

    let mut mismatches = [expected; 12];
    mismatches[0].statement_digest[0] ^= 1;
    mismatches[1].program_digest[0] ^= 1;
    mismatches[2].key_digest[0] ^= 1;
    mismatches[3].descriptor_digest[0] ^= 1;
    mismatches[4].role = Role::First;
    mismatches[5].log_t += 1;
    mismatches[6].final_pc ^= 4;
    mismatches[7].continuation_t_c = Some(1);
    mismatches[8].lowest_address ^= 8;
    mismatches[9].snapshot_out_log_words = Some(5);
    mismatches[10].m_counts[0] ^= 1;
    mismatches[11].x_counts[0] ^= 1;
    for bad in mismatches {
        assert!(prepare_resident_cut(
            &prepared.preprocessing,
            &checked,
            SourceTicket::new(BoundValue(bad, 1u64)),
            &spy
        )
        .is_err());
    }
    assert_eq!(spy.0.load(Ordering::Relaxed), 0);

    let handle = prepare_resident_cut(
        &prepared.preprocessing,
        &checked,
        SourceTicket::new(BoundValue(expected, 42u64)),
        &spy,
    )
    .unwrap();
    assert_eq!(spy.0.load(Ordering::Relaxed), 1);
    assert_eq!(*handle.downcast::<u64>().unwrap(), 42);
}

// keep: (b) dirty-destination binary scatter matches BinaryRecordTable::write across pool widths
#[test]
fn fused_binary_scatter_matches_write_on_dirty_destination() {
    use super::WitnessAdmission;
    use crate::plane::BinaryJoltWitness;
    use crate::stages::link::binary::BinaryRecordTable;
    use binary_jolt_arith::family::binary::CarrylessRecord;
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_verifier::stages::link::binary::shapes;
    use binary_jolt_verifier::statement::CheckedInputs;
    use rayon::ThreadPoolBuilder;

    let prepared = zbc_singleton(2);
    let witness = &prepared.witness;
    let (original, log_K_ram, orig_trace, mut family) =
        admit(&prepared.preprocessing, &prepared.statement, witness).unwrap();
    let orig_desc = original.families();
    let orig_rows = family
        .as_ref()
        .unwrap()
        .committed_trace(orig_trace, orig_desc)
        .unwrap();

    // Capacity 3 with 1 live record provides two padded records and a partially nonzero run.
    let entry = RecordEntry::new(RecordType::CarrylessMultiply(2), 3, Some(1)).unwrap();
    let checked = CheckedInputs::of_record_header(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        witness.trace_exponent().unwrap(),
        log_K_ram,
        RecordEntries::new(vec![entry]).unwrap(),
        witness.final_pc(),
        false,
    )
    .unwrap();
    let desc = checked.families();
    let binary_shapes = shapes(desc).unwrap();
    let shape = &binary_shapes[0];
    assert!(shape
        .physical_group_widths()
        .iter()
        .all(|&width| width != 0 && width.is_power_of_two()));
    let family = family.as_mut().unwrap();
    let orig_shapes = shapes(orig_desc).unwrap();
    let table = &mut family.binary_tables_mut()[0];
    let cycle = table.cycle(0, &orig_shapes[0]).unwrap();
    *table = BinaryRecordTable::carryless(
        &[CarrylessRecord::new(cycle as u64, 2, 1 << 63, 5).unwrap()],
        shape,
    )
    .unwrap();
    table.groups[0].set(0, 0, true).unwrap();
    table.groups[0].set(0, 1, false).unwrap();
    table.groups[0].set(0, 63, true).unwrap();
    assert!(!table.groups[0].bit(1, 0).unwrap());

    let rows_needed = (1_usize << desc.log_T()) << desc.placement().log_committed_sheets();
    let rects = &desc.binary()[0].rects;
    let mut jobs = Vec::new();
    assert!(table
        .collect_jobs(rows_needed, shape, rects, false, &mut jobs)
        .unwrap());
    drop(jobs);
    let mut dirty = vec![[0xAAAA_5555_AAAA_5555; 4]; rows_needed];
    for rect in rects {
        let r0 = rect.row as usize;
        let cols = 1_usize << rect.log_columns;
        for row in &mut dirty[r0..r0 + (1_usize << rect.log_rows)] {
            for col in rect.column..rect.column + cols {
                row[col / 64] |= 1_u64 << (col % 64);
            }
        }
    }
    let mut expected = dirty.clone();
    table.write(&mut expected, shape, rects).unwrap();
    assert_ne!(expected, dirty);

    for threads in [Some(1), Some(2), None] {
        let actual = if let Some(width) = threads {
            ThreadPoolBuilder::new()
                .num_threads(width)
                .build()
                .unwrap()
                .install(|| family.committed_rows(&dirty, desc).unwrap())
        } else {
            family.committed_rows(&dirty, desc).unwrap()
        };
        assert_eq!(&*actual, expected.as_slice());
    }

    // Same-layout supplied `from_bits` admission clears pre-set ones inside binary rectangles.
    let native_rows = witness.cycle_count() << orig_desc.layout().log_sheets();
    let mut dirty_native = orig_rows[..native_rows].to_vec();
    for rect in &orig_desc.binary()[0].rects {
        let r0 = rect.row as usize;
        let r1 = (r0 + (1_usize << rect.log_rows)).min(native_rows);
        if r0 < r1 {
            let cols = 1_usize << rect.log_columns;
            for row in &mut dirty_native[r0..r1] {
                for col in rect.column..rect.column + cols {
                    row[col / 64] |= 1_u64 << (col % 64);
                }
            }
        }
    }
    let supplied = BinaryJoltWitness::from_bits(
        orig_desc.layout().clone(),
        witness.bytecode.clone(),
        Arc::from(dirty_native),
        witness.initial_ram().to_vec(),
        witness.final_pc(),
    )
    .unwrap();
    let (sup_checked, _, sup_trace, sup_family) =
        admit(&prepared.preprocessing, &prepared.statement, &supplied).unwrap();
    let sup_rows = sup_family
        .as_ref()
        .unwrap()
        .committed_trace(sup_trace, sup_checked.families())
        .unwrap();
    assert_eq!(sup_rows, orig_rows);
    let (_, owned_admission) = WitnessAdmission::admit_assembled(
        &prepared.preprocessing,
        &prepared.statement,
        supplied,
        None,
    )
    .unwrap();
    let (_, owned_rows) = owned_admission.family_for_test().unwrap();
    assert_eq!(owned_rows, &orig_rows);
}

// keep: (b) initial RAM mismatch takes precedence over initial registers and final RAM length
#[test]
fn admission_checks_initial_ram_before_registers_and_final_ram_length() {
    use super::WitnessAdmission;

    let prepared = zbc_singleton(2);
    let mut bad_ram = prepared.witness.initial_ram().to_vec();
    if let Some((_, word)) = bad_ram.first_mut() {
        *word ^= 1;
    } else {
        bad_ram.push((0, 1));
    }
    let bad_ram = Arc::new(bad_ram);

    let mut both_reg = prepared.witness.clone();
    both_reg.initial_ram = Arc::clone(&bad_ram);
    both_reg.initial_registers[1] = 1;
    assert!(matches!(
        admit(&prepared.preprocessing, &prepared.statement, &both_reg),
        Err(BinaryJoltProverError::InitialRamMismatch)
    ));
    assert!(matches!(
        WitnessAdmission::admit_assembled(
            &prepared.preprocessing,
            &prepared.statement,
            both_reg,
            None,
        ),
        Err(BinaryJoltProverError::InitialRamMismatch)
    ));

    let mut both_len = prepared.witness.clone();
    both_len.initial_ram = bad_ram;
    both_len.final_ram = Arc::new(Vec::new());
    assert!(matches!(
        admit(&prepared.preprocessing, &prepared.statement, &both_len),
        Err(BinaryJoltProverError::InitialRamMismatch)
    ));
    assert!(matches!(
        WitnessAdmission::admit_assembled(
            &prepared.preprocessing,
            &prepared.statement,
            both_len,
            None,
        ),
        Err(BinaryJoltProverError::InitialRamMismatch)
    ));

    let mut reg_and_len = prepared.witness.clone();
    reg_and_len.initial_registers[1] = 1;
    reg_and_len.final_ram = Arc::new(Vec::new());
    assert!(matches!(
        admit(&prepared.preprocessing, &prepared.statement, &reg_and_len),
        Err(BinaryJoltProverError::InitialRegisters)
    ));
    assert!(matches!(
        WitnessAdmission::admit_assembled(
            &prepared.preprocessing,
            &prepared.statement,
            reg_and_len,
            None,
        ),
        Err(BinaryJoltProverError::InitialRegisters)
    ));
}
