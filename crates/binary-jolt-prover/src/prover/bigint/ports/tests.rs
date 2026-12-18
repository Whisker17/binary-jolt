use super::super::{collect_advice_jobs, collect_jobs, collect_pointer_jobs};
use super::{write, BigintRows};
use crate::bitz::bridge::bigint::coverage_tests::{closes, Emitted};
use crate::error::BinaryJoltProverError;
use crate::family::scatter::execute_band_jobs;
use crate::family::BigintRecords;
use crate::stages::link::ports::PortRecord;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout, PortBytecode, PortFixture};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::bitz::bridge::bigint::BigintCycleValues;
use binary_jolt_verifier::bitz::plan::IntegerClass;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::reduce::ports::WordSource;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use jolt_field::{Zero, F128};
use std::sync::Arc;
use support::binary_fixture::{prepare_elf_padded_with_scheme, Prepared};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

mod support {
    use crate::witness_fixtures::asm;

    #[expect(dead_code, reason = "the shared fixture includes other guest profiles")]
    pub(super) mod binary_fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/binary_multiply.rs"
        ));
    }

    pub(super) fn halt() -> u32 {
        asm::jolt_success()
    }
}

/// The port bytecode of one call under the private port fixture.
fn port_code(word: u32) -> PortBytecode {
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let call = (fixture.decoder())
        .decode_instruction(word, RAM_START_ADDRESS, false)
        .unwrap();
    PortBytecode::preprocess(&[call], &layout, fixture).unwrap()
}

/// The one-class MULMOD key's statement, `ported` with that class planned.
struct Key {
    prepared: Prepared<WhirBits>,
    configuration: Configuration,
    flavour: BigintFlavour,
}

impl Key {
    fn new() -> Self {
        let configuration = Configuration::RV64I.with(Addon::Xbigint);
        let row = rows::fixture(configuration, 1).unwrap();
        let elf = build_elf64(&[support::halt()], &[], StrtabOrder::GnuLd);
        let prepared = prepare_elf_padded_with_scheme::<WhirBits>(
            &elf,
            configuration,
            ProgramMode::Public,
            &[],
            (),
            Some(8),
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        );
        Self {
            prepared,
            configuration,
            flavour: BigintFlavour::from_index(0).unwrap(),
        }
    }

    /// One live MULMOD record under an explicit port plan or the key's plan.
    fn placed(&self, explicit_plan: bool) -> CheckedInputs<'_, WhirBits> {
        let Prepared {
            preprocessing,
            statement,
            witness,
        } = &self.prepared;
        let checked = CheckedInputs::of_header(
            preprocessing,
            statement,
            witness.trace_exponent().unwrap(),
            witness.layout().log_K_ram() as u8,
            &vec![0; self.configuration.families().count()],
            witness.final_pc(),
        )
        .unwrap();
        let checked = if explicit_plan {
            let family = RamPortPlan::family(PortCall::Bigint(self.flavour));
            (checked.with_port_plan(&port_code(self.flavour.word()), &[(family, 1)])).unwrap()
        } else {
            checked
        };
        let header = BigintHeader {
            counts: std::array::from_fn(|ordinal| u64::from(ordinal == MULMOD)),
            integer_counts: [0; MOpcode::ALL.len()],
        };
        checked.with_bigint_counts(header).unwrap()
    }
}

const MULMOD: usize = 0;
const INVMOD: usize = 1;

/// An honest arithmetic row of `ordinal`.
fn row(ordinal: usize) -> Vec<u64> {
    let class = IntegerClass::bigint_arithmetic(ordinal).unwrap();
    let encoded = if class.flavour().is_inverse() {
        class.encode_invmod_words(&[2, 0, 0, 0])
    } else {
        class.encode_mulmod_words(&[1, 0, 0, 0], &[2, 0, 0, 0])
    };
    encoded.unwrap().logical_words().to_vec()
}

fn committed(checked: &CheckedInputs<'_, WhirBits>) -> Vec<BitsRow> {
    let rows = (checked.families().placement().committed_sheets() as usize) << checked.log_T();
    vec![[0; 4]; rows]
}

fn assert_shape(result: Result<(), BinaryJoltProverError>, case: &str) {
    let error = result.err();
    assert!(
        matches!(
            error,
            Some(BinaryJoltProverError::Verifier(
                BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape)
            ))
        ),
        "expected ProofShape for {case}, got {error:?}"
    );
}

// keep: (c) adding reserved classes must not rescan the interleaved port trace
#[test]
fn interleaved_port_records_visit_each_call_once() {
    use super::{group_records, PortClass, PortClasses};
    use binary_jolt_isa::{KeccakCall, PortCycle, PortWords};

    let bigint = |ordinal| PortCall::Bigint(BigintFlavour::from_index(ordinal).unwrap());
    let keccak = PortCall::Keccak(KeccakCall::KeccakF);
    let calls = [bigint(1), keccak, bigint(0), bigint(1), bigint(0), keccak]
        .into_iter()
        .enumerate()
        .map(|(cycle, call)| PortCycle {
            cycle,
            call,
            ports: call
                .ports()
                .map(|port| PortWords {
                    first_address: RAM_START_ADDRESS + cycle as u64 * 8,
                    pre_words: vec![0; port.words],
                    xor_deltas: port.access.writes().then(|| vec![cycle as u64; port.words]),
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    let mut pointers = std::array::from_fn(|_| Vec::new());
    pointers[MULMOD] = vec![2, 4];
    pointers[INVMOD] = vec![0, 3];
    let mut classes = PortClasses::default();
    classes[MULMOD] = Some(PortClass { live: 2, writer: 2 });
    classes[INVMOD] = Some(PortClass { live: 2, writer: 1 });
    for reserved in [None, Some(PortClass { live: 0, writer: 2 })] {
        classes[2] = reserved;
        let mut visits = 0;
        let groups = group_records(
            calls.iter().inspect(|_| visits += 1),
            RAM_START_ADDRESS,
            &classes,
            &pointers,
        )
        .unwrap();
        assert_eq!(visits, calls.len());
        assert_eq!(groups[2].as_slice(), &[]);
        for ordinal in [MULMOD, INVMOD] {
            let cycles = groups[ordinal].iter().map(|r| r.cycle).collect::<Vec<_>>();
            assert_eq!(cycles, pointers[ordinal]);
            for record in &groups[ordinal] {
                assert_eq!(record.bases[0], record.cycle);
                assert_eq!(record.words[0].1[0], record.cycle as u64);
            }
        }
    }
}

// keep: (e) lane data alone cannot fill a placement that carries port tiles
#[test]
fn lane_write_rejects_a_port_placement() {
    let key = Key::new();
    let mut rows = BigintRows::fixture_classes();
    rows[MULMOD].push(&row(MULMOD)).unwrap();
    let records = BigintRecords {
        rows,
        pointers: std::array::from_fn(|ordinal| {
            if ordinal == MULMOD {
                vec![3]
            } else {
                Vec::new()
            }
        }),
        witness: Arc::new(key.prepared.witness.clone()),
    };
    for checked in [key.placed(false), key.placed(true)] {
        let placement = checked.families().bigint_placement().unwrap();
        let class = &placement.classes()[0];
        assert!(class.ports().is_some());
        let mut rows = committed(&checked);
        let mut jobs = Vec::new();
        collect_advice_jobs(rows.len(), class, &records.rows[MULMOD], &mut jobs).unwrap();
        let pointers = &records.pointers[MULMOD];
        let pointer = class.pointer().unwrap();
        collect_pointer_jobs(
            rows.len(),
            pointer,
            pointers.len(),
            move |idx| Ok(pointers[idx] as u64),
            &mut jobs,
        )
        .unwrap();
        execute_band_jobs(&mut rows, &jobs).unwrap();
        let mut port_rows = committed(&checked);
        let mut port_jobs = Vec::new();
        let result = collect_jobs(port_rows.len(), placement, &records, &mut port_jobs)
            .and_then(|()| execute_band_jobs(&mut port_rows, &port_jobs));
        assert_shape(result, "a port placement with only lane data");
    }
}

// keep: (e) the port writer refuses records of a class the placement does not carry
#[test]
fn port_write_rejects_records_for_an_absent_class() {
    let key = Key::new();
    let checked = key.placed(true);
    let placement = checked.families().bigint_placement().unwrap();
    let mut rows = BigintRows::fixture_classes();
    rows[MULMOD].push(&row(MULMOD)).unwrap();
    let record = |bases: usize, writer: usize| PortRecord {
        flavour: Some(0),
        cycle: 3,
        bases: (5..5 + bases).collect(),
        words: vec![(WordSource::Increment(writer), vec![7; 4].into())],
    };
    let mut records = vec![Vec::new(); rows.len()];
    records[MULMOD].push(record(3, 2));
    write(&mut committed(&checked), placement, &rows, &records).unwrap();
    rows[INVMOD].push(&row(INVMOD)).unwrap();
    records[INVMOD].push(record(2, 1));
    let result = write(&mut committed(&checked), placement, &rows, &records);
    assert_shape(result, "an INVMOD record without a placed INVMOD class");
}

// keep: (e) a zero coverage entry in the bridge prover's emitted cycle message fails the class's pointer-bound record check
#[test]
fn a_zero_emitted_class_coverage_fails_its_record_check() {
    let emitted = Emitted::new();
    let zero = BigintCycleValues {
        coverage: vec![F128::zero()],
        ..emitted.cycle.clone()
    };
    assert!(!closes(&emitted.prepare(&zero).unwrap()[0]));
}

// keep: (a) resident bigint sources prepare port carriers and class link records without host bigint records
#[test]
fn resident_bigint_ports_and_links_need_no_host_records() {
    use crate::bitz::bridge::bigint_record::PointerRows;
    use crate::bitz::front::{shape, IntegerRun};
    use crate::bitz::piop::BigintRows;
    use crate::family::{BigintRecordSource, BigintRecords, FamilyWitness, ResidentBigintSource};
    use crate::plane::WitnessTraceRef;
    use crate::prover::batches::ports::{family_records, link_records};
    use crate::prover::batches::FamilyInput;
    use crate::prover::bigint::{ResidentBigintBridge, ResidentBigintRun};
    use crate::stages::hosted::device::{HostedDeviceSpec, PortReplaySpec};
    use crate::stages::hosted::HostedProver;
    use crate::stages::link::ports::{
        prepare_ports_factored_with_replay, FamilyPortRecords, PreparedPortInput,
    };
    use crate::stages::reduce::cycles::family::FamilyProver;
    use crate::stages::router::cycles::ports::resident_class_member;
    use crate::stages::router::cycles::PortLinkRecords;
    use binary_jolt_verifier::bitz::bridge::ports::PortView;
    use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
    use binary_jolt_verifier::bitz::piop::BigintCounts;
    use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
    use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
    use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
    use binary_jolt_verifier::stages::reduce::ports::{parameter_groups, FamilyBound, PortPoints};
    use binary_jolt_verifier::stages::router::cycles::ports::{ClassLink, ClassLinkDraw};
    use binary_jolt_verifier::statement::FamilyDescriptor;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use jolt_sumcheck::ProveRounds;

    #[derive(Debug)]
    struct DummyBridge(BigintCounts);

    impl ResidentBigintBridge for DummyBridge {
        fn counts(&self) -> BigintCounts {
            self.0
        }
        fn prove_arithmetic(
            &self,
            _: &FamilyDescriptor,
            _: &mut BinaryJoltTranscript,
            _: &mut VectorProver,
        ) -> Result<IntegerRun, BinaryJoltProverError> {
            Err(shape())
        }
        fn register(
            &self,
            _: &FamilyDescriptor,
            _: &NormalizedLeaves,
            _: &mut BinaryJoltTranscript,
            _: &mut VectorProver,
        ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
            Err(shape())
        }
        fn class_link_target(
            &self,
            _: &ClassLink,
            _: &ClassLinkDraw,
            _: &[F128],
        ) -> Result<F128, BinaryJoltProverError> {
            Ok(F128::from_raw(0x1234))
        }
    }

    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let flavour = BigintFlavour::from_index(0).unwrap();
    let row = rows::fixture(configuration, 1).unwrap();
    let elf = build_elf64(&[support::halt(), flavour.word()], &[], StrtabOrder::GnuLd);
    let prepared = prepare_elf_padded_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Public,
        &[],
        (),
        Some(8),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    );
    let header = BigintHeader {
        counts: std::array::from_fn(|ordinal| u64::from(ordinal == MULMOD)),
        integer_counts: [0; MOpcode::ALL.len()],
    };
    let checked = CheckedInputs::of_header(
        &prepared.preprocessing,
        &prepared.statement,
        prepared.witness.trace_exponent().unwrap(),
        prepared.witness.layout().log_K_ram() as u8,
        &vec![0; configuration.families().count()],
        prepared.witness.final_pc(),
    )
    .unwrap()
    .with_key_bigint_counts(header)
    .unwrap();
    let placement = checked.families().bigint_placement().unwrap();
    let counts = *placement.counts();
    let fam_witness = FamilyWitness::with_resident_bigint(
        None,
        ResidentBigintSource::new(counts, Arc::new(DummyBridge(counts))),
        None,
    );
    assert!(fam_witness.bigint_records().is_none());

    let fam_records = family_records(&checked, &fam_witness).unwrap();
    assert!(!fam_records.is_empty());
    assert!(fam_records
        .iter()
        .all(|r| matches!(r, FamilyPortRecords::Resident { live } if *live > 0)));

    let routes = checked
        .preprocessing()
        .route_tensors(checked.layout(), checked.families().has_straddle_load())
        .unwrap();
    let empty_host = FamilyWitness::with_bigint_source(
        None,
        Some(BigintRecordSource::Host(Box::new(BigintRecords {
            rows: BigintRows::fixture_classes(),
            pointers: Default::default(),
            witness: Arc::new(prepared.witness.clone()),
        }))),
        None,
    )
    .unwrap();
    match prepared.witness.trace() {
        WitnessTraceRef::Narrow(trace) => {
            let _state = prepared
                .preprocessing
                .statics
                .proof_state(trace, &routes)
                .unwrap();
        }
        WitnessTraceRef::Wide(trace) => {
            let _state = prepared
                .preprocessing
                .statics
                .proof_state(trace, &routes)
                .unwrap();
        }
    }
    let prepared_input = FamilyInput::prepare(Some(&fam_witness), None)
        .unwrap()
        .unwrap();
    assert!(matches!(
        prepared_input.tables().pointer_rows(),
        PointerRows::Device
    ));
    assert!(prepared_input.tables().host().is_err());
    assert!(FamilyInput::prepare(Some(&empty_host), None).is_err());

    let fam_input = FamilyInput::resident_for_test(&fam_witness);
    assert!(matches!(
        fam_input.tables().pointer_rows(),
        PointerRows::Device
    ));
    assert!(fam_input.tables().host().is_err());
    let (links, _) = link_records(&checked, Some(&fam_input), prepared.witness.view()).unwrap();
    assert!(!links.is_empty());
    assert_eq!(links.len(), checked.port_links().classes.len());
    assert!(links
        .iter()
        .all(|l| matches!(l, PortLinkRecords::Resident { .. })));

    // Resident class port-link member publishes the bridge's real `z_link` (never hardcoded zero).
    let class_link = &checked.port_links().classes[0];
    let class_draw = ClassLinkDraw {
        r_link: vec![F128::from_raw(3); class_link.record_bits],
        registers: vec![F128::from_raw(5); class_link.registers.len()],
        inc: F128::from_raw(7),
    };
    let (family_id, bridge) = match &links[0] {
        PortLinkRecords::Resident { family_id, bridge } => (*family_id, bridge.as_ref()),
        PortLinkRecords::Host(_) => unreachable!("checked resident class link above"),
    };
    let mut link_member = resident_class_member(
        class_link,
        &class_draw,
        &[F128::from_raw(9); 6],
        checked.log_T(),
        family_id,
        bridge,
    )
    .unwrap();
    assert_eq!(link_member.input_claim(), F128::from_raw(0x1234));
    assert_eq!(link_member.degrees(), &vec![2; checked.log_T()]);
    assert!(link_member.prove_round(None, 0, F128::zero()).is_err());

    // Resident family reduction member carries no host committed rows and refuses CPU execution.
    let mut t_fam = BinaryJoltTranscript::new_with_seed(&[2u8; 32].into(), &0u64, [0; 32]);
    let fam_member = FamilyMember::draw(Vec::new(), checked.log_T(), 0, 0, &mut t_fam).unwrap();
    let mut res_family = FamilyProver::new_resident(&fam_member, false).unwrap();
    assert!(matches!(
        res_family.device_spec(),
        Some(HostedDeviceSpec::FamilyReduction(spec)) if spec.rows.is_none()
    ));
    assert!(res_family.prove_round(None, 0, F128::zero()).is_err());

    let ports = checked.port_families();
    let addr_bits = ports.families()[0].family.bases[0].bits();
    let points = PortPoints {
        a_ram: vec![F128::from_raw(3); addr_bits],
        r_4: vec![F128::from_raw(5); checked.log_T()],
        r_5: vec![F128::from_raw(7); checked.log_T()],
        r_bit: vec![F128::from_raw(9); 6],
        r_3: Some(vec![F128::from_raw(11); checked.log_T()]),
        straddle: None,
    };
    let pushed = |_: usize, _: PortView, _: usize| F128::zero();
    let inputs: Vec<_> = fam_records
        .into_iter()
        .map(|records| PreparedPortInput {
            records,
            bound: FamilyBound {
                link: None,
                access: Some(F128::zero()),
                written: Some(F128::zero()),
                protected: Some(F128::zero()),
                residual: Some(F128::zero()),
                virtual_view: None,
            },
            pushed: &pushed,
        })
        .collect();
    let no_factored = vec![None; inputs.len()];
    let no_links = vec![None; inputs.len()];
    let mut transcript = BinaryJoltTranscript::new_with_seed(&[1u8; 32].into(), &0u64, [0; 32]);
    let replay = PortReplaySpec {
        before_ports: transcript.duplex_sponge_state.clone(),
        late_values: Default::default(),
        keccak_addresses: Vec::new(),
        has_prefix: false,
    };
    let fields = RamPortFields::default();
    let phase = parameter_groups(ports.families().iter().map(|g| &g.family), fields);
    let plan = PhaseTable::for_phases([phase]).unwrap();
    let mut vectors = VectorProver::for_statement(plan.planned_phases());
    let mut prepared = prepare_ports_factored_with_replay(
        ports,
        &inputs,
        &no_factored,
        &no_links,
        (&points, fields),
        replay,
        &mut transcript,
        &mut vectors,
    )
    .unwrap()
    .unwrap();
    assert!(!prepared.members.is_empty());
    assert!(prepared.members.iter().all(|m| matches!(
        m.device_spec(),
        Some(HostedDeviceSpec::PortCarrier(spec))
            if spec.kernel.is_none()
                && spec.symbolic.is_some_and(|sym| {
                    m.serial_group() == Some(sym.identity) && !sym.terms.is_empty()
                })
    )));
    assert!(prepared.members[0]
        .prove_round(None, 0, F128::zero())
        .is_err());
}
