//! Exercise the Keccak guest under the admitted public and committed session preambles.
use super::super::{History, HistoryIdentity, Plan};
use super::{
    duplex, Calls, Driver, Fixture, Identity, KeccakPartition, PlacementFixture, PortCall, ID,
};
use crate::device::schedule::ram::ports::indexed::replay::{Population, ReplayPlan};
use binary_jolt_arith::{Addon, Configuration, CycleFacts, FamilyKind, TraceExponent};
use binary_jolt_isa::{DecodeMode, PortCycle};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::{
    plane::{BinaryJoltWitness, WitnessTraceRef},
    state::BinaryProofState,
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    transcript::{preamble, BinaryJoltTranscript},
    whir::{params::ParameterSet, WhirBits},
    HashSuite,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};

const ELF: &[u8] = include_bytes!("../../../../../binary-jolt-trace/tests/fixtures/keccak.elf");
pub(super) struct Case {
    pub(super) id: Identity,
    pub(super) replay: HistoryIdentity,
    pub(super) recipe: ReplayPlan,
    #[cfg(feature = "cuda")]
    pub(super) events: Vec<PortCycle>,
    #[cfg(feature = "cuda")]
    pub(super) initial: Vec<(u64, u64)>,
    slots: [u8; 2],
    calls: [Calls; 2],
    families: FamilyDescriptor,
    placement: PlacementFixture,
    starts: [BinaryJoltTranscript; 4],
}

impl Case {
    pub(super) fn build(self, d: &mut dyn Driver) -> (Fixture, [BinaryJoltTranscript; 3]) {
        self.build_with(d, |_| None)
    }
    pub(super) fn build_with(
        self,
        d: &mut dyn Driver,
        bind: impl FnOnce(&Plan) -> Option<History>,
    ) -> (Fixture, [BinaryJoltTranscript; 3]) {
        let mut f = Fixture::with_inputs(
            d,
            self.slots,
            self.calls,
            self.id,
            (self.families.layout().clone(), self.families.log_T()),
            Some((self.replay, &self.families, self.placement)),
            bind,
        );
        let [start, cpu, verification, route] = self.starts;
        f.start = start;
        d.upload(f.inputs[0], &duplex(&f.start)).unwrap();
        (f, [cpu, verification, route])
    }
}

pub(super) fn cases() -> impl Iterator<Item = Case> {
    HashSuite::ALL.into_iter().flat_map(|suite| {
        [ProgramMode::Public, ProgramMode::Committed]
            .into_iter()
            .map(move |mode| prepare(suite, mode, [10, 10], [2, 2]))
    })
}

pub(super) fn subset(slots: [u8; 2], live: [usize; 2]) -> Case {
    prepare(HashSuite::Sha3_256, ProgramMode::Public, slots, live)
}

fn program(
    configuration: Configuration,
    suite: HashSuite,
    mode: ProgramMode,
) -> (ProverPreprocessing<WhirBits>, MemoryConfig, u64) {
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65536,
        heap_size: 0x4000,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(ELF, memory, DecodeMode::Strict, configuration).unwrap();
    let mode_id = if mode == ProgramMode::Public { 1 } else { 2 };
    let row = rows::fixture_for(configuration, mode_id, suite).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let pre = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )
    .unwrap();
    (pre, program.memory_config, program.entry_pc)
}

pub(super) fn bridge_placement() {
    use super::{KeccakGkrBackend, KeccakGkrError, Layout, ShardPlan};
    use binary_jolt_verifier::{
        bitz::bigint::BigintHeader, chains::Chains, continuation::Role, key::FamilyEntry,
    };
    let case = subset([10, 0], [1, 0]);
    let config = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let (pre, _, _) = program(config, case.replay.suite, ProgramMode::Public);
    let layout = Layout::new_with_configuration(
        8,
        case.replay.address_bits as usize,
        case.replay.lowest_address,
        config,
    )
    .unwrap();
    let mut header = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    header.counts[0] = 1;
    let entries = &pre.verifier().program().metadata().families;
    let slots: Vec<_> = FamilyEntry::exponent_slots(entries)
        .map(|(entry, slot)| {
            if entry.kind == FamilyKind::Keccak.code() {
                case.slots[slot]
            } else {
                0
            }
        })
        .collect();
    let base = FamilyDescriptor::new(&layout, case.replay.log_t as usize, entries, &slots).unwrap();
    let provisional = base
        .clone()
        .with_bigint_counts(pre.verifier(), &header, None)
        .unwrap();
    let families = base
        .with_bigint_counts(pre.verifier(), &header, Some(Role::Single))
        .unwrap();
    let place = |families: &FamilyDescriptor, ticks| {
        let mut history = case.replay;
        history.descriptor = families.digest(history.suite);
        let shards = ShardPlan::new(case.slots, [1, 0]).unwrap();
        KeccakGkrBackend::records(case.id, families.layout(), shards, ticks, false)
            .unwrap()
            .unwrap()
            .with_history(history)
            .unwrap()
            .with_placement(families, 4096)
    };
    let levels = &families
        .record_arithmetic(None)
        .unwrap()
        .plan()
        .schedule
        .levels;
    let mask = Chains::of_families(Some(levels), &families)
        .unwrap()
        .ticked_keccak();
    assert_ne!(mask, 0);
    for (descriptor, ticks) in [(&families, mask), (&families, 0), (&provisional, 0)] {
        assert!(matches!(
            place(descriptor, ticks),
            Err(KeccakGkrError::BridgeUnavailable)
        ));
    }
    assert!(place(&case.families, 0).is_ok());
    assert!(place(&case.families, mask).is_ok());
}

fn prepare(suite: HashSuite, mode: ProgramMode, slots: [u8; 2], live: [usize; 2]) -> Case {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let (pre, mut memory, entry_pc) = program(configuration, suite, mode);
    let metadata = pre.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
    memory.program_size = Some(
        memory
            .program_size
            .unwrap_or_default()
            .max(8 * (image_end - ram_start)),
    );
    let output = trace_adapt(
        ELF,
        &7u64.to_le_bytes(),
        &memory,
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    assert_eq!(
        output.device.outputs,
        0x7b17_e827_d294_fa3eu64.to_le_bytes()
    );
    let mut trace = output.trace;
    // The header reserves up to two 512-row partitions even for empty prefixes.
    let stall = CycleFacts::stall(pre.bytecode(), trace.final_pc()).unwrap();
    trace.facts.resize(trace.facts.len().max(1024), stall);
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let ram = trace.log_K_ram.max((image_end - 1).bit_width() as u8);
    let checked = CheckedInputs::of_header(
        pre.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(trace.log_T())).unwrap(),
        ram,
        &slots,
        trace.final_pc(),
    )
    .unwrap();
    let starts = std::array::from_fn(|_| preamble(&checked, ParameterSet::default().id()).unwrap());
    let short_id = |digest: &[u8; 32]| u64::from_le_bytes(digest[..8].try_into().unwrap());
    let id = Identity {
        program: short_id(pre.verifier().program().binding_digest()),
        descriptor: short_id(&checked.families().digest(suite)),
        statement: suite.digest(&duplex(&starts[0])),
        suite: u64::from(suite.id()),
        ..ID
    };
    let mut remaining = live;
    let events = trace
        .ports
        .iter()
        .filter(|event| {
            let PortCall::Keccak(call) = event.call else {
                unreachable!()
            };
            let left = &mut remaining[KeccakPartition::of(call).index()];
            if *left == 0 {
                return false;
            }
            *left -= 1;
            true
        })
        .cloned()
        .collect::<Vec<_>>();
    let calls = calls(&checked, &events);
    let mut population = Vec::new();
    for (family, f) in checked.port_plan().families().iter().enumerate() {
        for flag in f.lowering.active_flavours() {
            let call = f.lowering.flavours()[flag].call;
            population.push(Population {
                family,
                flag,
                live: events.iter().filter(|event| event.call == call).count(),
            });
        }
    }
    let recipe = ReplayPlan::new(
        checked.log_T() as u32,
        ram as usize,
        checked.port_plan(),
        checked.port_families(),
        &population,
    )
    .unwrap();
    let initial = pre.initial_ram(&checked);
    let incoming = suite.digest(
        &initial
            .iter()
            .flat_map(|(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes()))
            .collect::<Vec<_>>(),
    );
    let witness = BinaryJoltWitness::from_facts_with_ports(
        checked.layout().clone(),
        pre.shared_bytecode().clone(),
        &trace.facts,
        initial.clone(),
        &statement.device.memory_layout,
        &trace.ports,
        &trace.straddles,
    )
    .unwrap();
    let proof = match witness.trace() {
        WitnessTraceRef::Narrow(trace) => {
            BinaryProofState::for_witness(trace).unwrap().proof_scope()
        }
        WitnessTraceRef::Wide(trace) => BinaryProofState::for_witness(trace).unwrap().proof_scope(),
    };
    let replay = HistoryIdentity {
        proof,
        cut: id.cut,
        generation: id.generation,
        statement: id.statement,
        program: *pre.verifier().program().binding_digest(),
        descriptor: checked.families().digest(suite),
        suite,
        incoming,
        lowest_address: checked.layout().lowest_address(),
        address_bits: ram.into(),
        log_t: checked.log_T() as u32,
    };

    let families = checked.families().clone();
    let mut geometries = checked.keccak_link_geometry().unwrap().into_iter();
    let mut ports = families.keccak_ports().iter();
    let placement = PlacementFixture {
        ports: std::array::from_fn(|p| {
            if slots[p] == 0 {
                return None;
            }
            Some((
                ports.next().unwrap().shape.clone(),
                geometries.next().unwrap(),
            ))
        }),
    };
    Case {
        id,
        replay,
        recipe,
        #[cfg(feature = "cuda")]
        events,
        #[cfg(feature = "cuda")]
        initial,
        slots,
        calls,
        families,
        placement,
        starts,
    }
}

fn calls(checked: &CheckedInputs<'_, WhirBits>, ports: &[PortCycle]) -> [Calls; 2] {
    let mut calls = [Calls::default(), Calls::default()];
    for event in ports {
        let PortCall::Keccak(call) = event.call else {
            unreachable!()
        };
        let p = KeccakPartition::of(call).index();
        let shape = &checked
            .families()
            .keccak_ports()
            .iter()
            .find(|port| port.shape.partition().index() == p)
            .unwrap()
            .shape;
        calls[p].push(event, shape, checked.layout());
    }
    calls
}

#[cfg(not(feature = "cuda"))]
use crate::device::schedule::ram::ports::indexed::replay::ReplayTargets;

// keep: (b) A declared empty family retains both counters even as the sole provider.
#[cfg(not(feature = "cuda"))]
#[test]
fn declared_empty_directory() {
    for (slots, live) in [
        ([10, 0], [0, 0]),
        ([0, 10], [0, 0]),
        ([10, 10], [0, 0]),
        ([10, 10], [0, 1]),
        ([10, 10], [1, 0]),
    ] {
        check_reservation(slots, live, |_, _| {});
    }
}

#[cfg(not(feature = "cuda"))]
fn check_reservation(
    slots: [u8; 2],
    live: [usize; 2],
    check: impl FnOnce(Plan, &ReplayTargets<'_>),
) {
    use super::HostDriver;
    use crate::device::{ProofContext, Shape, MEMORY_VALUE};

    let mut case = subset(slots, live);
    let mut shape = Shape::new(case.replay.log_t, 1, vec![]);
    let layout = case
        .recipe
        .clone()
        .declare(&mut shape, MEMORY_VALUE + 1)
        .unwrap();

    let ctx = ProofContext::unsubmitted(&shape).unwrap();
    let targets = layout.reserve(&ctx, case.replay).unwrap();
    case.id.history_token = targets.invocation();
    let d = &mut HostDriver::default();
    let (mut f, _) = case.build(d);
    let expected = targets.identity();
    let ticket = f.plan.reserve_replay(&targets).unwrap();
    assert_eq!(ticket.counts(), live);
    f.plan.identity.history_token += 1;
    assert!(f.plan.reserve_replay(&targets).is_err());
    f.plan.identity.history_token -= 1;
    f.history.counters = ticket.counters;
    let population = layout.plan().population();
    for index in 0..=population.len() {
        let counts = population
            .iter()
            .enumerate()
            .map(|(i, p)| p.live as u32 + u32::from(i + 1 == index));
        f.history.fault = super::upload(d, &super::ranked_counts(counts));
        let mut chain = f.chain();
        d.upload(f.history.invocation, &chain.invocation().unwrap().bytes())
            .unwrap();
        // SAFETY: the host fixture retains the entire counter table until projection returns.
        let _ = unsafe { chain.project_host() }.unwrap();
        assert_eq!(super::read(d, chain.status(), 4) == [0; 4], index == 0);
    }
    check(f.plan, &targets);
    drop(targets);
    assert!(layout.reserve(&ctx, expected).is_err());
    drop(ticket);
    assert!(layout.reserve(&ctx, expected).is_ok());
}

// keep: (e) A new proof, image, generation or extent cannot borrow the old replay.
#[cfg(not(feature = "cuda"))]
#[test]
fn replay_identity_and_leases() {
    check_reservation([10, 0], [2, 0], |mut plan, targets| {
        let id = targets.identity();
        let [mut foreign, mut wrong_image, mut previous] = [id; 3];
        foreign.proof = subset([10, 0], [2, 0]).replay.proof;
        wrong_image.incoming[0] ^= 1;
        previous.generation -= 1;
        for stale in [foreign, wrong_image, previous] {
            plan.expected_history = Some(stale);
            assert!(plan.reserve_replay(targets).is_err());
        }
        plan.expected_history = Some(id);
        for bits in [[0, 0], [9, 9], [10, 0]] {
            plan.bits = bits;
            assert!(plan.reserve_replay(targets).is_err());
        }
        plan.bits = [9, 0];
        plan.live[0] = 1;
        assert!(plan.reserve_replay(targets).is_err());
    });
}
