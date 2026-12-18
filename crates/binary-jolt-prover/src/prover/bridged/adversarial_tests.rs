#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "malicious prover fixtures must reach their typed verifier rejection boundary"
)]

use super::{
    admit, prove_in_execution, prove_with_integer, prove_with_integer_transcript, ProofExecution,
    SourcePreparation,
};
use crate::backend::BinaryJoltBackend;
use crate::bitz::auxiliary::{self, AuxProverCommitted};
use crate::bitz::bridge::committed::CoverageSlot;
use crate::bitz::front::{error, IntegerSlot};
use crate::bitz::piop::Witness;
use crate::bitz::witness::BuiltWitness;
use crate::commitment::BitsCommitmentProver;
use crate::error::BinaryJoltProverError;
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, CycleReader, WitnessTrace};
use crate::prover::backend::{AuxiliaryCommitted, BitzAuxiliaryState, BitzInput, IntegerRun};
use crate::prover::{prove, prove_owned, CpuBackend, ProvingBackend, WitnessAdmission};
use crate::witness_fixtures::{
    asm,
    bigint_fixture::{self, Call},
    binary_fixture::{self, Prepared},
};
use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_arith::{Addon, Configuration, LOG_SHEET_COLUMNS};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::admission::{descriptor::rows, Admission};
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::leaves::{AuxiliaryEndpoint, NormalizedLeaves};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};
use binary_jolt_verifier::bitz::proof::{ArithmeticProof, AuxiliaryProof};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::stages::reduce::cycles::columns::{ColumnsClaim, PARTIALS};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{
    recorded_fixture, BinaryJoltTranscript, PreparedTranscript,
};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::F128;
use jolt_verifier::VerifierError;
use std::{
    cell::{Cell, RefCell},
    sync::Arc,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const ADVICE_COVERAGE: &str = "advice coverage disagrees with Advice(r_3)";

fn prepare(
    direct_rd: u8,
    general_rd: u8,
    mode: ProgramMode,
    admission: &Admission,
) -> Prepared<WhirBits> {
    prepare_with_lhs(-21, direct_rd, general_rd, mode, admission)
}

fn prepare_with_lhs(
    lhs: i32,
    direct_rd: u8,
    general_rd: u8,
    mode: ProgramMode,
    admission: &Admission,
) -> Prepared<WhirBits> {
    prepare_with_operands(lhs, 3, direct_rd, general_rd, mode, admission)
}

fn prepare_with_operands(
    lhs: i32,
    rhs: i32,
    direct_rd: u8,
    general_rd: u8,
    mode: ProgramMode,
    admission: &Admission,
) -> Prepared<WhirBits> {
    let words = [
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, lhs),
        asm::addi(4, 0, rhs),
        binary_fixture::binary_word(0x33, 1, 0, direct_rd, 2, 4),
        binary_fixture::binary_word(0x33, 1, 4, general_rd, 2, 4),
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    binary_fixture::prepare_elf_with_scheme::<WhirBits>(
        &elf,
        Configuration::RV64I.with(Addon::M),
        mode,
        &[],
        (),
        admission,
    )
}

#[derive(Default)]
struct CountingBitz {
    calls: Cell<usize>,
    bigint: bool,
}

impl ProvingBackend for CountingBitz {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        CpuBackend::from_host_state::<S>(state)
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        CpuBackend::host_state::<S>(state)
    }

    fn prove_bitz_stream<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        assert_eq!(matches!(input, BitzInput::Bigint { .. }), self.bigint);
        if let BitzInput::Prepared(slot) = &input {
            assert!(slot.built.borrow().is_none());
        }
        self.calls.set(self.calls.get() + 1);
        CpuBackend.prove_bitz_stream(checked, input, transcript, wire)
    }

    fn open_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        state: BitzAuxiliaryState,
        _: &ColumnsClaim,
        _: &mut T,
    ) -> Result<Vec<u8>, BinaryJoltProverError> {
        Ok(*state.downcast::<Vec<u8>>().unwrap())
    }
}

// keep: (a) both RV64IM proof entries dispatch BitZ and preserve the CPU wire bytes.
#[test]
fn bitz_backend_runs_for_owned_and_bridged_proofs() {
    let row = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let Prepared {
        preprocessing,
        statement,
        witness,
    } = prepare(10, 11, ProgramMode::Public, &admission);
    let kernels = BinaryJoltBackend::optimized();
    let counting = CountingBitz::default();
    let (checked, _) = WitnessAdmission::new(&preprocessing, &statement, &witness).unwrap();
    assert!(checked.prepared_integer().unwrap().plan().is_some());

    let observed = prove_owned(
        &preprocessing,
        &statement,
        witness.clone(),
        &kernels,
        &counting,
        |_| {},
    )
    .unwrap();
    assert_eq!(counting.calls.replace(0), 1);
    let expected = prove_with_integer(&preprocessing, &statement, &witness, &kernels).unwrap();
    assert_eq!(observed, expected);
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &observed,
        ByteAdmission::Integer,
        Single::default(),
    ))
    .unwrap();

    let (native, _) = prove_with_integer_transcript::<_, BinaryJoltTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &kernels,
        &counting,
    )
    .unwrap();
    assert_eq!(counting.calls.get(), 1);
    assert_eq!(native, expected);
}

// keep: (a) occupied Xbigint proofs dispatch BitZ and preserve the registered CPU wire bytes.
#[test]
fn bitz_backend_runs_for_occupied_xbigint_proofs() {
    let row = bigint_fixture::descriptor();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let call = Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0]);
    let prepared = bigint_fixture::trace_calls(6, &[call], false, &admission);
    let (key, statement) = (&prepared.preprocessing, &prepared.statement);
    let kernels = BinaryJoltBackend::optimized();
    let counting = CountingBitz {
        calls: Cell::new(0),
        bigint: true,
    };
    let cpu = prove(key, statement, &prepared.witness, &kernels).unwrap();
    let witness = prepared.witness;
    let observed = prove_owned(key, statement, witness, &kernels, &counting, |_| {}).unwrap();
    assert_eq!(counting.calls.get(), 1);
    assert_eq!(
        inspect(&observed, key.verifier(), statement)
            .unwrap()
            .counts()
            .unwrap()
            .counts[0],
        1
    );
    assert_eq!(observed, cpu);
}

fn device_auxiliary_arithmetic() -> ArithmeticProof {
    ArithmeticProof {
        prime_nonce: None,
        piop: Default::default(),
        auxiliary: None,
        partials: Vec::new(),
        exponent: Vec::new(),
        splits: Vec::new(),
        prologue_nonce: None,
        sparse_endpoints: Vec::new(),
    }
}

fn device_auxiliary_root(
    transcript: &mut impl PreparedTranscript,
) -> (AuxSource, Vec<u8>, AuxProverCommitted) {
    let levels = Levels::checked(9, &[8, 8], &BitzVersion::DEFAULT).unwrap();
    let root = AuxRoot::planned(&levels, &BitzVersion::DEFAULT).unwrap();
    let source = AuxSource::new(&levels, root.as_ref()).unwrap().unwrap();
    let rows = vec![[0; 4]; 1 << source.geometry().log_rows].into();
    let (commitment, state) = auxiliary::commit(source.clone(), rows, transcript).unwrap();
    (source, commitment, state)
}

// keep: (b) the device closing hooks require the admitted root and a complete opening.
#[test]
fn bitz_backend_reduces_and_opens_device_auxiliary() {
    let mut transcript = recorded_fixture(b"device-auxiliary");
    let (source, commitment, state) = device_auxiliary_root(&mut transcript);
    let normalized = NormalizedLeaves {
        auxiliary: vec![AuxiliaryEndpoint {
            terms: Vec::new(),
            value: F128::default(),
        }],
        ..Default::default()
    };
    use binary_jolt_verifier::bitz::sparse::{SparseGeometry, SparsePrologue};
    use binary_jolt_verifier::stages::hosted::HostSchedule;
    let member = state
        .member(&normalized.auxiliary, &mut transcript)
        .unwrap();
    let schedule = HostSchedule::standalone(&[member.degrees()])
        .unwrap()
        .into_schedule();
    let (_, outcomes) =
        crate::stages::hosted::prove_standalone(vec![member], schedule, &mut transcript).unwrap();
    let output = &outcomes[0];
    let partials = output.output_claims.as_slice().try_into().unwrap();
    let (column, row) = output.point.split_at(LOG_SHEET_COLUMNS);
    let pending = state.into_pending(ColumnsClaim::new(column.to_vec(), row.to_vec(), partials));
    let opening = auxiliary::open(pending, &mut transcript).unwrap();
    let mut counts = Witness::default().counts();
    counts[MOpcode::MUL as usize] = 1;
    let layout = IntegerLayout::new(&counts).unwrap();
    let geometry = SparseGeometry::new(&layout, 0, Some(source.variables())).unwrap();
    let prologue = SparsePrologue::draw(&layout, &geometry, [].iter(), &mut transcript).unwrap();
    let run = |auxiliary| {
        IntegerRun::from_arithmetic_with_source(
            device_auxiliary_arithmetic(),
            normalized.clone(),
            auxiliary,
            Some(&source),
        )
    };
    let commit = |opening| AuxiliaryCommitted::Device {
        commitment: commitment.clone(),
        state: Box::new(opening),
        rows: vec![[0; 4]; 1 << source.geometry().log_rows].into(),
    };
    let proving = CountingBitz::default();
    let is_shape = |error| {
        matches!(
            error,
            Some(BinaryJoltProverError::Verifier(
                BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape)
            ))
        )
    };
    assert!(is_shape(run(None).validate_auxiliary(false).err()));
    let finish = |run: &mut IntegerRun, transcript: &mut _| {
        run.validate_auxiliary(false).unwrap();
        let member = run.auxiliary_member(transcript).unwrap().unwrap();
        let schedule = HostSchedule::standalone(&[member.degrees()])
            .unwrap()
            .into_schedule();
        let (_, outcomes) =
            crate::stages::hosted::prove_standalone(vec![member], schedule, transcript).unwrap();
        run.finish_outer(Some(prologue.clone()), &[], &outcomes)
            .unwrap();
    };
    for invalid in [vec![9], [opening.as_slice(), &[9]].concat()] {
        let mut run = run(Some(commit(invalid)));
        finish(&mut run, &mut transcript);
        assert!(is_shape(run.open(&proving, &mut transcript).err()));
    }

    let mut run = run(Some(commit(opening.clone())));
    finish(&mut run, &mut transcript);
    let proof = run.open(&proving, &mut transcript).unwrap().unwrap();
    assert_eq!(
        proof.auxiliary,
        Some(AuxiliaryProof {
            commitment,
            partials,
            opening,
        })
    );
}

// keep: (b) a device root for a plan without one fails before the reduction hook.
#[test]
fn bitz_backend_rejects_device_auxiliary_without_planned_root() {
    let (_, commitment, _) = device_auxiliary_root(&mut recorded_fixture(b"unexpected-auxiliary"));
    let run = IntegerRun::from_arithmetic_with_source(
        device_auxiliary_arithmetic(),
        NormalizedLeaves::default(),
        Some(AuxiliaryCommitted::Device {
            commitment,
            state: Box::new(()),
            rows: Vec::new().into(),
        }),
        None,
    );
    assert!(matches!(
        run.validate_auxiliary(false),
        Err(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape)
        ))
    ));
}

// keep: (b) a rootless run rejects a backend's prefilled auxiliary proof at either closing hook.
#[test]
fn bitz_backend_rejects_prefilled_auxiliary_without_planned_root() {
    let mut arithmetic = device_auxiliary_arithmetic();
    arithmetic.auxiliary = Some(AuxiliaryProof {
        commitment: Vec::new(),
        partials: [F128::default(); PARTIALS],
        opening: Vec::new(),
    });
    let run = || {
        IntegerRun::from_arithmetic_with_source(arithmetic.clone(), Default::default(), None, None)
    };
    let mut transcript = recorded_fixture(b"prefilled-auxiliary");
    for error in [
        run().validate_auxiliary(false).err(),
        run().open(&CpuBackend, &mut transcript).err(),
    ] {
        assert!(matches!(
            error,
            Some(BinaryJoltProverError::Verifier(
                BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape)
            ))
        ));
    }
}

fn replace_ledger(target: &mut BinaryJoltWitness, source: &BinaryJoltWitness) {
    assert_eq!(target.cycle_count(), source.cycle_count());
    let records = source.integer_records().cloned();
    match &mut target.trace {
        WitnessTrace::Narrow(trace) => trace.integer_records = records,
        WitnessTrace::Wide(trace) => trace.integer_records = records,
    }
}

fn mul_record(prepared: &Prepared<WhirBits>) -> Record {
    let (_, _, trace, _) = admit(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )
    .unwrap();
    let host = trace.host_trace().unwrap();
    let mut records = [Record::default()];
    prepared
        .witness
        .integer_records()
        .unwrap()
        .gather_records(
            MOpcode::MUL,
            0,
            &CycleReader::new(trace.plane_view(), host),
            &mut records,
        )
        .unwrap();
    records[0]
}

#[test]
fn a_precommitted_empty_direct_group_cannot_hide_an_active_native_lane() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let row = rows::fixture(
            Configuration::RV64I.with(Addon::M),
            match mode {
                ProgramMode::Public => 1,
                ProgramMode::Committed => 2,
            },
        )
        .unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let mut prepared = prepare(10, 11, mode, &admission);
        let suppressed = prepare(0, 11, mode, &admission);
        assert_eq!(
            prepared
                .witness
                .integer_records()
                .unwrap()
                .cycles(MOpcode::DIV),
            suppressed
                .witness
                .integer_records()
                .unwrap()
                .cycles(MOpcode::DIV)
        );
        let backend = BinaryJoltBackend::optimized();
        let native = prove_with_integer(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &backend,
        )
        .unwrap();
        verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &native,
            ByteAdmission::Integer,
            Single::default(),
        ))
        .unwrap();

        // The false declaration is bound before commitment; only the retained ledger changes.
        replace_ledger(&mut prepared.witness, &suppressed.witness);
        assert_eq!(
            prepared.witness.integer_records().unwrap().counts()[MOpcode::MUL as usize],
            0
        );
        assert_eq!(
            prepared.witness.integer_records().unwrap().counts()[MOpcode::DIV as usize],
            1
        );
        let error = prove_with_integer(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &backend,
        )
        .err()
        .unwrap();
        assert!(
            matches!(&error, BinaryJoltProverError::Verifier(BinaryJoltVerifierError::Verifier(
                VerifierError::StageClaimSumcheckFailed { stage, reason }
            )) if stage == "router.cycles" && reason == ADVICE_COVERAGE),
            "unexpected checked prover rejection: {error:?}"
        );
    }
}

fn prove_with_false_arithmetic(
    prepared: &Prepared<WhirBits>,
    donor: &Prepared<WhirBits>,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    let (checked, log_K_ram, trace, family) = admit(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )?;
    let (_, _, donor_trace, _) = admit(&donor.preprocessing, &donor.statement, &donor.witness)?;
    let donor_records = donor.witness.integer_records().unwrap();
    let records = Arc::clone(prepared.witness.integer_records().unwrap());
    let layout = IntegerLayout::new(&records.counts().map(|count| count as u64)).map_err(error)?;
    let host = donor_trace
        .host_trace()
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let reader = CycleReader::new(donor_trace.plane_view(), host);
    let mut supplied = Witness::default();
    for opcode in MOpcode::ALL {
        let out = &mut supplied.records[opcode as usize];
        out.resize(donor_records.cycles(opcode).len(), Record::default());
        donor_records
            .gather_records(opcode, 0, &reader, out)
            .map_err(error)?;
    }
    assert_eq!(
        supplied.records[MOpcode::MUL as usize][0],
        mul_record(donor)
    );
    let built = BuiltWitness::supplied(&layout, supplied).map_err(error)?;
    let mut execution = ProofExecution::new(SourcePreparation::Cpu);
    execution.coverage = Some(CoverageSlot {
        records: Some(records),
        integer: Some(IntegerSlot {
            witness: Some(prepared.witness.clone()),
            built: RefCell::new(Some(built)),
        }),
    });
    execution.run(|execution| {
        let backend = BinaryJoltBackend::optimized();
        let (native, _) = prove_in_execution::<WhirBits, BinaryJoltTranscript, u64>(
            &prepared.preprocessing,
            checked,
            log_K_ram,
            trace,
            family.as_ref().map(|family| (family, None)),
            &backend,
            &CpuBackend,
            &prepared.preprocessing.registered_parameters()?,
            execution,
            None,
            |_| {},
        )?;
        Ok(native)
    })
}

fn assert_native_source_rejection(prepared: &Prepared<WhirBits>, native: &[u8]) {
    let error = verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        native,
        ByteAdmission::Integer,
        Single::default(),
    ))
    .unwrap_err();
    let BinaryJoltVerifierError::Batch {
        batch: "router.cycles",
        source,
    } = error
    else {
        panic!("unexpected verifier gather rejection: {error:?}");
    };
    assert!(
        matches!(source.as_ref(), BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { stage, .. }) if stage == "router.cycles")
            || matches!(
                source.as_ref(),
                BinaryJoltVerifierError::TerminalMismatch {
                    batch: "router.cycles"
                }
            ),
        "{source:?}"
    );
}

#[test]
fn valid_arithmetic_for_other_operands_cannot_close_on_honest_native_sources() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let row = rows::fixture(
            Configuration::RV64I.with(Addon::M),
            match mode {
                ProgramMode::Public => 1,
                ProgramMode::Committed => 2,
            },
        )
        .unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let prepared = prepare(10, 0, mode, &admission);
        let donor = prepare_with_lhs(-22, 10, 0, mode, &admission);
        let honest_records = prepared.witness.integer_records().unwrap();
        let false_records = donor.witness.integer_records().unwrap();
        assert_eq!(honest_records.counts(), false_records.counts());
        assert_eq!(
            honest_records.advice(MOpcode::MUL),
            false_records.advice(MOpcode::MUL)
        );
        let record = mul_record(&donor);
        assert_eq!(record.rs1, (-22i64) as u64);
        assert_eq!(record.rd, (-66i64) as u64);
        let native = prove_with_false_arithmetic(&prepared, &donor).unwrap();
        assert_native_source_rejection(&prepared, &native);
    }
}

#[test]
fn valid_arithmetic_with_only_rs2_changed_cannot_close_on_native_sources() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let row = rows::fixture(
            Configuration::RV64I.with(Addon::M),
            match mode {
                ProgramMode::Public => 1,
                ProgramMode::Committed => 2,
            },
        )
        .unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let prepared = prepare_with_operands(0, 3, 10, 0, mode, &admission);
        let donor = prepare_with_operands(0, 4, 10, 0, mode, &admission);
        let honest = mul_record(&prepared);
        let changed = mul_record(&donor);
        assert_eq!(
            (honest.rs1, honest.rs2, honest.rd, honest.advice),
            (0, 3, 0, 0)
        );
        assert_eq!(changed, Record { rs2: 4, ..honest });
        let original = prepared.witness.integer_records().unwrap();
        let replacement = donor.witness.integer_records().unwrap();
        assert_eq!(original.counts(), replacement.counts());
        assert_eq!(original.all_cycles(), replacement.all_cycles());
        for opcode in MOpcode::ALL {
            assert_eq!(original.advice(opcode), replacement.advice(opcode));
        }
        let native = prove_with_false_arithmetic(&prepared, &donor).unwrap();
        assert_native_source_rejection(&prepared, &native);
    }
}

#[test]
fn valid_arithmetic_cannot_close_on_only_a_changed_native_result() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let row = rows::fixture(
            Configuration::RV64I.with(Addon::M),
            match mode {
                ProgramMode::Public => 1,
                ProgramMode::Committed => 2,
            },
        )
        .unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let donor = prepare_with_operands(0, 3, 10, 0, mode, &admission);
        let mut prepared = prepare_with_operands(0, 3, 10, 0, mode, &admission);
        let honest = mul_record(&donor);
        assert_eq!(
            (honest.rs1, honest.rs2, honest.rd, honest.advice),
            (0, 3, 0, 0)
        );
        let cycle = donor
            .witness
            .integer_records()
            .unwrap()
            .cycles(MOpcode::MUL)[0] as usize;
        let mut rows = donor.witness.bits().to_vec();
        rows[cycle][0] ^= 2;
        let mut witness = BinaryJoltWitness::from_bits(
            donor.witness.layout().clone(),
            StaticBytecode::new(Arc::clone(donor.witness.bytecode())).unwrap(),
            rows.into(),
            donor.witness.initial_ram().to_vec(),
            donor.witness.final_pc(),
        )
        .unwrap();
        replace_ledger(&mut witness, &donor.witness);
        for index in 0..witness.cycle_count() {
            assert_eq!(
                witness.cycle_words(index).unwrap(),
                donor.witness.cycle_words(index).unwrap()
            );
        }
        assert_eq!(witness.final_ram(), donor.witness.final_ram());
        let mut final_registers = donor.witness.final_registers().to_vec();
        final_registers[10] ^= 2;
        assert_eq!(witness.final_registers(), final_registers);
        let mut restored = witness.bits().to_vec();
        restored[cycle][0] ^= 2;
        assert_eq!(restored, donor.witness.bits().as_ref());
        prepared.witness = witness;
        assert_eq!(mul_record(&prepared), Record { rd: 2, ..honest });
        assert_eq!(
            prepared.witness.integer_records(),
            donor.witness.integer_records()
        );
        let native = prove_with_false_arithmetic(&prepared, &donor).unwrap();
        assert_native_source_rejection(&prepared, &native);
    }
}
