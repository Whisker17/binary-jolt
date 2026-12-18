#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "fixture setup on admitted port geometry"
)]

use super::Run;
use crate::backend::BinaryJoltBackend;
use crate::bitz::piop::BigintRows;
use crate::family::BigintRecords;
use crate::plane::{BinaryJoltPlane, BinaryJoltWitness, WitnessTraceRef};
use crate::stages::router::{cycles, slots};
use crate::stages::spartan::lane;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout, MemoryFamily, PortBytecode, PortFixture};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortEvents, RamPortId, RamPortWord};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::bitz::bridge::bigint::{record_phase, registration_phase};
use binary_jolt_verifier::bitz::bridge::bigint::{BigintCycleValues, RegisteredBigint};
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::PhaseTable;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use jolt_field::F128;
use jolt_kernels::KernelContext;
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
}

/// The one `MULMOD` call's trace cycle.
const CALL: usize = 40;
const LOG_T: u8 = 8;

/// A halting Xbigint program whose statement plans one `MULMOD` call in port
/// mode.
fn checked(
    prepared: &Prepared<WhirBits>,
    configuration: Configuration,
) -> CheckedInputs<'_, WhirBits> {
    let Prepared {
        preprocessing,
        statement,
        witness,
    } = prepared;
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let flavour = BigintFlavour::from_index(0).unwrap();
    let call = (fixture.decoder())
        .decode_instruction(flavour.word(), RAM_START_ADDRESS, false)
        .unwrap();
    let code = PortBytecode::preprocess(&[call], &layout, fixture).unwrap();
    let family = RamPortPlan::family(PortCall::Bigint(flavour));
    let mut counts = [0; 10];
    counts[0] = 1;
    let header = BigintHeader {
        counts,
        integer_counts: [0; MOpcode::ALL.len()],
    };
    CheckedInputs::of_header(
        preprocessing,
        statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        &vec![0; configuration.families().count()],
        witness.final_pc(),
    )
    .unwrap()
    .with_port_plan(&code, &[(family, 1)])
    .unwrap()
    .with_bigint_counts(header)
    .unwrap()
}

/// The RAM port events of the call: each view word on its own address, the
/// writer's words with an increment.
fn events(checked: &CheckedInputs<'_, WhirBits>) -> RamPortEvents {
    let tiles = checked.families().bigint_placement().unwrap().classes()[0]
        .ports()
        .unwrap();
    let family = 256 * usize::from(MemoryFamily::Bigint.kind());
    let mut events = Vec::new();
    for port in 0..tiles.bases().len() {
        for lane in 0..tiles.words() {
            let address = 0x400 + 0x10 * port + lane;
            let old = Some(address as u64 ^ 0x5bd1_e995);
            let access = if port == tiles.writer() {
                RamPortAccess::Write { old, delta: 3 }
            } else {
                RamPortAccess::Read { old }
            };
            let id = RamPortId {
                family,
                record: 0,
                port,
                lane,
            };
            events.push((
                CALL,
                RamPortWord {
                    id,
                    address,
                    access,
                },
            ));
        }
    }
    RamPortEvents::new(1 << LOG_T, 1 << 14, events).unwrap()
}

/// Whether `reduction`'s zero-round record check closes at [`CALL`].
pub(crate) fn closes(reduction: &BigintRecordReduction) -> bool {
    let indicators = (reduction.pointer().pointer())
        .indicators(CALL as u64)
        .unwrap();
    let raw = indicators
        .into_iter()
        .map(|bit| F128::from_raw(u128::from(bit)))
        .collect::<Vec<_>>();
    let values = reduction.outputs_from_indicators(&[], &raw).unwrap();
    let member = reduction.member(values).unwrap();
    member.expected_final_claim(&[]).unwrap() == member.input_claim()
}

/// The bridge prover's emitted cycle message for one `MULMOD` call in port
/// mode, read at `router.cycles`' endpoint after the production stage provers
/// ran `spartan.outer`, `router.slots` and `router.cycles` with its members.
pub(crate) struct Emitted {
    prepared: Prepared<WhirBits>,
    configuration: Configuration,
    pub(crate) cycle: BigintCycleValues,
    r_bit: Vec<F128>,
    r_3: Vec<F128>,
}

impl Emitted {
    pub(crate) fn new() -> Self {
        let configuration = Configuration::RV64I.with(Addon::Xbigint);
        let row = rows::fixture(configuration, 1).unwrap();
        let elf = build_elf64(
            &[crate::witness_fixtures::asm::jolt_success()],
            &[],
            StrtabOrder::GnuLd,
        );
        let prepared = prepare_elf_padded_with_scheme::<WhirBits>(
            &elf,
            configuration,
            ProgramMode::Public,
            &[],
            (),
            Some(LOG_T),
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        );
        let checked = checked(&prepared, configuration);
        let families = checked.families();
        let witness = Arc::new(BinaryJoltWitness {
            ram_ports: events(&checked),
            ..prepared.witness.clone()
        });
        let records = BigintRecords {
            rows: BigintRows::fixture_classes(),
            pointers: std::array::from_fn(
                |ordinal| if ordinal == 0 { vec![CALL] } else { Vec::new() },
            ),
            witness: Arc::clone(&witness),
        };
        let mut transcript = recorded_fixture(b"rf-e2-pr21-coverage");
        let leaves = NormalizedLeaves::default();
        let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
        let mut run =
            Run::register(families, &records, &leaves, (&mut transcript, &mut vectors)).unwrap();
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            panic!("the fixture trace fits 64-bit digits");
        };
        let routes = (checked.preprocessing())
            .route_tensors(checked.layout(), checked.families().has_straddle_load())
            .unwrap();
        let backend = BinaryJoltBackend::optimized();
        let mut kernels = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
            &backend,
            Box::new(trace.plane_view()),
            (prepared.preprocessing.statics())
                .proof_state(trace, &routes)
                .unwrap(),
        );
        let (_, spartan_outer_output) =
            lane::prove(&checked, &mut kernels, &mut transcript, &mut vectors).unwrap();
        run.queue_prefix(&mut kernels).unwrap();
        let (_, router_slots_output) = slots::prove(
            &checked,
            &mut kernels,
            &mut transcript,
            &spartan_outer_output,
        )
        .unwrap();
        let r_bit = router_slots_output.x[..6].to_vec();
        run.finish_prefix(&mut kernels, &r_bit, F128::default())
            .unwrap();
        (run.cycle_registration(families).unwrap())
            .queue(&mut kernels)
            .unwrap();
        let (_, router_cycles_output) = cycles::prove(
            &checked,
            &mut kernels,
            (&mut transcript, &mut vectors),
            &spartan_outer_output,
            &router_slots_output,
        )
        .unwrap();
        let r_3 = router_cycles_output.r_3().to_vec();
        let outcome = Run::cycle_values(&mut kernels, &r_3).unwrap();
        let cycle = BigintCycleValues::from_fields(&outcome.output_claims, families).unwrap();
        Self {
            prepared,
            configuration,
            cycle,
            r_bit,
            r_3,
        }
    }

    /// The verifier's class record reductions on `cycle` at the emitted points.
    pub(crate) fn prepare(
        &self,
        cycle: &BigintCycleValues,
    ) -> Result<Vec<BigintRecordReduction>, BinaryJoltVerifierError> {
        let checked = checked(&self.prepared, self.configuration);
        let placement = checked.families().bigint_placement().unwrap();
        let mut t = recorded_fixture(b"rf-e2-pr21-coverage");
        let phases = PhaseTable::for_phases([
            registration_phase(placement),
            record_phase(placement).unwrap(),
        ])
        .unwrap();
        let mut vectors = VectorProver::for_statement(phases.planned_phases());
        let registered = RegisteredBigint::register(placement, &[], (&mut t, &mut vectors))?;
        registered.prepare(
            placement,
            cycle,
            &self.r_bit,
            &self.r_3,
            (&mut t, &mut vectors),
        )
    }
}

// keep: (e) MULMOD sends the call's coverage and the verifier rejects its omission.
#[test]
fn a_ported_class_emits_its_literal_coverage_and_a_missing_copy_rejects() {
    let emitted = Emitted::new();
    let cycle = &emitted.cycle;
    assert_eq!(cycle.coverage, [eq_index(&emitted.r_3, CALL).unwrap()]);
    assert!(closes(&emitted.prepare(cycle).unwrap()[0]));
    let missing = BigintCycleValues {
        coverage: Vec::new(),
        ..cycle.clone()
    };
    let error = emitted.prepare(&missing).err().unwrap().to_string();
    assert!(error.contains("bigint coverage count"), "{error}");
}
