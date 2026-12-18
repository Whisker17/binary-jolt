//! The late `LinkAddr_P` in batch `reduce.ports`: the traced family's port
//! members and its link member, with the RAM batches' bound values and the
//! address share from the traced calls' RAM facts.

use super::{assert_rejected, random_fields, transcript, Early};
use crate::asm;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{
    Addon, Bytecode, Configuration, Layout, PortBytecode, PortFixture, TraceExponent,
};
use binary_jolt_isa::PortCall;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::stages::link::keccak::port_link::address_share;
use binary_jolt_prover::stages::link::keccak::port_record::port_records;
use binary_jolt_prover::stages::link::ports::PortFamilyWitness;
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver, VectorVerifier};
use binary_jolt_verifier::points::{eq, eq_index, equality_table, lift};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::StandalonePortProof;
use binary_jolt_verifier::stages::link::keccak_port::link::late_link;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::{
    draw_parameters, parameter_groups, verify_linked_batch, FamilyBound, FamilyInput, FamilyLink,
    PortFamilies, PortPoints, PushedWeight, VirtualView,
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_field::{Zero, F128};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;
use std::sync::Arc;

/// The traced family's plan: an RV64I key over the guest's memory and the partition's port bytecode.
fn ports(early: &Early, protected: bool) -> (PortFamilies, RamPortFields) {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let port = PortFixture::new(configuration).unwrap();
    let source: Vec<_> = early
        .shape
        .partition()
        .flavours()
        .iter()
        .enumerate()
        .map(|(i, call)| {
            let pc = RAM_START_ADDRESS + 4 * i as u64;
            port.decoder()
                .decode_instruction(call.word(), pc, false)
                .unwrap()
        })
        .collect();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let bytecode = PortBytecode::preprocess(&source, &layout, port).unwrap();
    let device = JoltDevice::new(&MemoryConfig {
        max_untrusted_advice_size: 0,
        heap_size: 0x2100,
        program_size: Some(0x1400),
        ..MemoryConfig::default()
    });
    let lowest = device.memory_layout.get_lowest_address();
    let extent = bytecode.extent();
    let rows: Vec<_> = (0..extent)
        .map(|i| {
            let word = if i == 0 { asm::jolt_success() } else { 0x6f };
            decode_instruction(word, RAM_START_ADDRESS + 4 * i, false, RV64IMAC_JOLT).unwrap()
        })
        .collect();
    let bits = extent.next_power_of_two().trailing_zeros() as usize + 1;
    let rv64i = Configuration::RV64I;
    let public = Layout::new_with_configuration(bits, rv64i.min_log_ram(), lowest, rv64i).unwrap();
    let public = Arc::new(Bytecode::preprocess(&rows, &public).unwrap());
    let config = MachineConfig {
        program: ProgramMode::Public,
        ..MachineConfig::default()
    };
    let preprocessing =
        ProverPreprocessing::<WhirBits>::new(public, Vec::new(), config, (), RAM_START_ADDRESS)
            .unwrap();
    let log_T = early.traced.log_T;
    let statement = Statement {
        device,
        continuation: None,
    };
    let log_K_ram = early.traced.layout.log_K_ram();
    let records = early.shape.record_bits();
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(log_T as u64).unwrap(),
        log_K_ram as u8,
        RAM_START_ADDRESS,
    )
    .unwrap()
    .with_port_plan(&bytecode, &[(early.geometry.port().id, records as u8 + 1)])
    .unwrap();
    let plan = checked.port_plan();
    let families = PortFamilies::new(
        vec![early.geometry.port().clone()],
        (plan, &[records]),
        protected,
        (log_T, log_K_ram),
    )
    .unwrap();
    (families, plan.fields(protected))
}

/// The RAM batches' draws and the values they bind for the traced calls.
struct Bound {
    points: PortPoints,
    virtual_fold: F128,
    pushed: Vec<Vec<F128>>,
    access: F128,
    written: F128,
    protected: F128,
    residual: F128,
}

impl Bound {
    /// Each call's flavour-selected ports from their write deltas, addresses and cycle.
    fn new(early: &Early) -> Self {
        let family = &early.family;
        let mut random = random_fields(0x1f83_d9ab_fb41_bd6b);
        let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
        let width = family.lane_bits() + family.records;
        let points = PortPoints {
            a_ram: take(family.ram.log_K_ram()),
            r_bit: early.r_bit.clone(),
            r_4: take(family.cycle.bits()),
            r_5: take(family.cycle.bits()),
            r_3: None,
            straddle: None,
        };
        let virtual_fold = take(1)[0];
        let pushed: Vec<_> = (0..family.lowering.ports()).map(|_| take(width)).collect();
        let at = |point: &[F128], index| eq_index(point, index).unwrap();
        let lowest = family.ram.lowest_address();
        let [mut access, mut written, mut protected, mut residual] = [F128::zero(); 4];
        for (call, facts) in early.traced.calls.iter().enumerate() {
            let PortCall::Keccak(traced) = facts.call else {
                panic!("call {call} is not a Keccak call");
            };
            for (flavour, port, lowering) in family.lowering.active() {
                if family.lowering.flavours()[flavour].call != PortCall::Keccak(traced) {
                    continue;
                }
                let words = &facts.ports[port];
                let base = ((words.first_address - lowest) / 8) as usize;

                for lane in 0..lowering.words {
                    let row = lane + (call << family.lane_bits());
                    let ram = at(&points.a_ram, base + lane);
                    let delta = words.xor_deltas.as_ref().map_or(0, |deltas| deltas[lane]);
                    let delta = lift(delta, &points.r_bit).unwrap();
                    let weight = virtual_fold * at(&pushed[port], row);
                    access += weight * ram * at(&points.r_4, facts.cycle);
                    if lowering.increment.is_some() {
                        written += delta * ram * at(&points.r_5, facts.cycle);
                        protected += delta * ram * at(&points.r_4, facts.cycle);
                        if lowering.output.is_some() {
                            residual += delta * at(&pushed[port], row);
                        }
                    }
                }
            }
        }
        Self {
            points,
            virtual_fold,
            pushed,
            access,
            written,
            protected,
            residual,
        }
    }

    fn family<'a>(&'a self, early: &Early, pushed: &'a dyn PushedWeight) -> FamilyBound<'a> {
        let lowering = &early.family.lowering;
        let writes = lowering.writes();
        FamilyBound {
            link: None,
            access: Some(self.access),
            written: writes.then_some(self.written),
            protected: writes.then_some(self.protected),
            residual: lowering.increment_residual().then_some(self.residual),
            virtual_view: Some(VirtualView {
                fold: self.virtual_fold,
                pushed,
            }),
        }
    }
}

/// The early link and the linked batch of the traced records on one
/// transcript, `LinkAddr_P` claiming the early proof's address share, which
/// must verify, and the verifier's check of it after `perturb` edits the
/// verifier's bound values and the share it reads from the early proof.
fn linked(
    early: &Early,
    perturb: impl FnOnce(&mut FamilyBound<'_>, &mut F128),
) -> Result<(), BinaryJoltVerifierError> {
    let (ports, fields) = ports(early, true);
    let bound = Bound::new(early);
    let tables: Vec<_> = (bound.pushed.iter())
        .map(|point| equality_table(point).unwrap())
        .collect();
    let rows = |port: usize, _: PortView, row: usize| tables[port][row];
    let points = bound.pushed.clone();
    let weight =
        move |port: usize, _: PortView, x: &[F128]| eq(&points[port], x).map_err(Into::into);
    let witness = PortFamilyWitness {
        records: port_records(early.shape.partition(), &early.records)
            .unwrap()
            .into(),
        bound: bound.family(early, &weight),
        pushed: &rows,
    };
    let mut plan = early.standalone_plan();
    plan.extend(
        PhaseTable::for_phases([parameter_groups([&early.family], fields)])?.planned_phases(),
    );
    let mut prover = transcript();
    let mut vectors = VectorProver::for_statement(plan.clone());
    let (record_proof, _, shards) = early.prove_on(&early.records, &mut prover, &mut vectors);
    let late = late_link(&early.family, &early.flag).unwrap();
    let links = [Some(FamilyLink {
        link: &late,
        target: record_proof.proof.address,
        weight: None,
    })];
    let (proof, _): (StandalonePortProof, _) = PortFamilyWitness::prove_linked(
        &ports,
        &[witness],
        &links,
        &bound.points,
        fields,
        &mut prover,
        &mut vectors,
    )
    .unwrap()
    .unwrap();

    let points = &bound.points;
    let prepared = ports.prepare_standalone_links(
        &[Some(FamilyLink {
            link: &late,
            target: record_proof.proof.address,
            weight: None,
        })],
        points.r_3.is_some(),
    )?;
    let inputs = early.inputs(&early.records);
    let link = early.link(&inputs);
    let nonces = vectors.finish()?;
    let verify = |family: FamilyBound<'_>, target: F128| {
        let mut transcript = transcript();
        let mut vectors = VectorVerifier::planned(nonces.clone(), plan.clone());
        early.verify_on(&link, &record_proof, &shards, &mut transcript, &mut vectors)?;
        let families = ports.families().iter().map(|geometry| &geometry.family);
        let draws = draw_parameters(families, fields, &mut transcript, &mut vectors)?;
        let inputs = [FamilyInput {
            draws: &draws[0],
            bound: family,
        }];
        let links = [Some(FamilyLink {
            link: &late,
            target,
            weight: None,
        })];
        let _endpoints = verify_linked_batch(
            &prepared,
            &inputs,
            &links,
            points,
            fields,
            &proof,
            &mut transcript,
        )?;
        Ok(())
    };
    verify(bound.family(early, &weight), record_proof.proof.address).unwrap();
    let mut family = bound.family(early, &weight);
    let mut target = record_proof.proof.address;
    perturb(&mut family, &mut target);
    verify(family, target)
}

// keep: (a) the linked batch proves the traced calls: Keccak-256 reads and writes one range, and KeccakF's 25 words carry past a base digit
#[test]
fn keccak_port_link_proves_overlapping_inputs_and_the_25_word_carry() {
    let short = Early::for_partition(KeccakPartition::Short);
    assert_eq!(short.records[1].bases, [2672, 2660, 2672]);
    check_address_share(&short);
    linked(&short, |_, _| {}).unwrap();
    let early = Early::new();
    // Base 0xa00 in 4-bit digits: lanes 16–24 carry into the middle digit.
    assert_eq!(early.records[0].bases[0], 0xa00);
    check_address_share(&early);
    linked(&early, |_, _| {}).unwrap();
}

fn check_address_share(early: &Early) {
    // `z_{addr,P}` from the traced byte addresses of each call's used ports.
    let r_call = &early.flag.r_link;
    let mut share = F128::zero();
    for (call, facts) in early.traced.calls.iter().enumerate() {
        let PortCall::Keccak(traced) = facts.call else {
            panic!("call {call} is not a Keccak call");
        };
        for (flavour, port, _) in early.family.lowering.active() {
            if early.family.lowering.flavours()[flavour].call == PortCall::Keccak(traced) {
                let address = lift(facts.ports[port].first_address, &early.r_bit).unwrap();
                share += eq_index(r_call, call).unwrap() * early.flag.ports[port] * address;
            }
        }
    }
    let address = address_share(
        &early.family,
        &early.records,
        &late_link(&early.family, &early.flag).unwrap(),
        &early.r_bit,
    );
    assert_eq!(address.unwrap(), share);
}

// keep: (e) a perturbed protected write target WA_P(a_ram, b, r_4) fails batch reduce.ports
#[test]
fn a_perturbed_protected_write_target_rejects() {
    let early = Early::new();
    let perturbed = linked(&early, |bound, _| {
        *bound.protected.as_mut().unwrap() += F128::from_raw(1);
    });
    assert_rejected(perturbed, "reduce.ports");
}

// keep: (e) LinkAddr_P claiming another share than the bound z_addr fails batch reduce.ports
#[test]
fn a_false_address_split_rejects() {
    let early = Early::new();
    let split = linked(&early, |_, address| *address += F128::from_raw(1));
    assert_rejected(split, "reduce.ports");
}
