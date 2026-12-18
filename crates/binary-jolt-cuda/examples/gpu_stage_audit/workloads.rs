#[path = "workloads/elf.rs"]
mod elf;
#[path = "workloads/synthetic.rs"]
mod synthetic;

pub(super) use synthetic::ethereum_integer_counts;
use synthetic::Ethereum;

use std::io::Write;

use crate::reducer::REFERENCE_FAMILY_CAPACITY;
use binary_jolt_arith::TraceExponent;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_cuda::device::{ArenaPlan, ExpandCapacity};
use binary_jolt_cuda::{fits, Shape, DEVICE_BYTES};
use binary_jolt_isa::DecodeMode;
use binary_jolt_kernels::outer::lane_rows::LaneSplit;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::plane::DigitWord;
use binary_jolt_prover::plane::{BinaryJoltWitness, TraceRef, WitnessTraceRef};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Program};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor, Statement};
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use serde_json::{json, Value};

use super::fixture::{fixture_memory, Fixture};
use super::shape::{declare_memory, ProofGeometry};
use super::workload::Case;
use super::{debug, Failure, GIB};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Workload {
    Sha2,
    BtreeMap,
    DenseM,
    Ethereum,
}

impl Workload {
    pub(super) const ALL: [Self; 4] = [Self::Sha2, Self::BtreeMap, Self::DenseM, Self::Ethereum];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Sha2 => "real_sha2",
            Self::BtreeMap => "real_btreemap",
            Self::DenseM => "real_dense_m",
            Self::Ethereum => "eth_geometry",
        }
    }
}

pub(super) fn check_arena(plan: &ArenaPlan, capacity: ExpandCapacity) -> Result<u64, Failure> {
    if plan.bytes() >= DEVICE_BYTES {
        return Err(format!("arena {} B reaches the 31 GiB limit", plan.bytes()).into());
    }
    let bytes = capacity
        .static_bytes()
        .ok_or("static table size overflow")? as u64;
    let reserved = plan
        .regions()
        .iter()
        .find(|(region, _)| region.name == "static program")
        .ok_or("no static program reservation")?
        .0
        .bytes;
    if bytes > reserved {
        return Err(format!(
            "expansion static table needs {bytes} B, program reserve is {reserved} B"
        )
        .into());
    }
    Ok(reserved)
}

pub(super) fn budget(
    out: &mut impl Write,
    stderr: &mut impl Write,
    failures: &mut Vec<String>,
) -> Result<(), Failure> {
    let log_t = 26;
    let log_k_bytecode = 19;
    let log_k_ram = 25;
    let log_image_words = 22;
    let configuration = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(log_k_bytecode, log_k_ram, 0, configuration)?;
    let counts = ethereum_integer_counts(log_t as u8);
    let entries = FamilyEntry::of(configuration);
    let families = FamilyDescriptor::new(
        &layout,
        log_t,
        &entries,
        &vec![0; FamilyEntry::exponent_entries(&entries).count()],
    )
    .and_then(|families| families.with_integer_counts(&counts))
    .map_err(debug)?;
    let layout = families.layout();
    let placement = families
        .integer_placement()
        .ok_or("missing Ethereum M records")?;
    let log_sheets = placement.geometry().log_committed_sheets();
    let sheets = 1 << log_sheets;
    let statics = StaticGeometry::configured(configuration, log_k_bytecode, log_image_words)
        .map_err(debug)?;
    let opening = TraceOpening::Committed { statics };
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: log_t + log_sheets,
        },
        ParameterSet::default(),
        opening,
    )
    .map_err(debug)?;
    let capacity = ExpandCapacity::for_trace(log_t as u32, false, 1 << log_k_bytecode);
    let family_domains = vec![24];
    let mut shape = Shape::new(log_t as u32, sheets, family_domains.clone());
    shape.commit(&commit).map_err(debug)?;
    shape
        .bitz(&PreparedInteger::new(&families).map_err(debug)?)
        .map_err(debug)?;
    shape.outer(capacity.patches).map_err(debug)?;
    declare_memory(&mut shape, layout, log_image_words)?;
    shape.records(placement).map_err(debug)?;
    shape.expand(capacity)?;
    shape
        .reduce_cycles(layout, Some(REFERENCE_FAMILY_CAPACITY))
        .map_err(debug)?;
    let mut line = json!({
        "workload": "eth_geometry",
        "budget_only": true,
        "config": "rv64im",
        "log_t": log_t,
        "log_K_bytecode": log_k_bytecode,
        "log_K_ram": log_k_ram,
        "initial_image_words": 1_u64 << log_image_words,
        "committed_sheets": sheets,
        "bytecode_chunks": layout.bytecode_ra().len(),
        "ram_chunks": layout.ram_ra().len(),
        "m_records": placement.live(),
        "live_m_domain_exponent": placement.log_records(),
        "family_domain_exponents": family_domains,
        "expand_tape_capacity": capacity.tape,
        "expand_patch_capacity": capacity.patches,
        "expand_static_bytes": capacity.static_bytes(),
        "device_bytes": DEVICE_BYTES,
    });
    match fits(&shape) {
        Ok(plan) => {
            let reserved = check_arena(&plan, capacity);
            line["fits"] = json!(reserved.is_ok());
            line["arena_bytes"] = json!(plan.bytes());
            line["arena_gib"] = json!(plan.bytes() as f64 / GIB);
            line["upload_bytes"] = json!(plan.upload_bytes());
            match reserved {
                Ok(reserved) => line["program_reserve_bytes"] = json!(reserved),
                Err(error) => failures.push(format!("eth_geometry log T 26: {error}")),
            }
            writeln!(
                stderr,
                "eth_geometry log T 26: arena {:.3} GiB",
                plan.bytes() as f64 / GIB
            )?;
        }
        Err(refusal) => {
            line["fits"] = json!(false);
            line["refusal"] = json!(format!("{refusal:?}"));
            failures.push(format!("eth_geometry log T 26: refused: {refusal:?}"));
        }
    }
    writeln!(out, "{line}")?;
    Ok(())
}

fn registered_program(program: Program) -> Result<ProverPreprocessing<WhirBits>, Failure> {
    let row = rows::benchmark(program.bytecode.configuration(), 2)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let machine = MachineConfig {
        program: ProgramMode::Committed,
        ..MachineConfig::default()
    };
    ProverPreprocessing::new_descriptor(
        program.bytecode,
        program.image,
        machine,
        (),
        row.digest(),
        &admission,
        program.entry_pc,
    )
    .map_err(debug)
}

pub(super) struct Geometry {
    pub(super) fields: Value,
    pub(super) capacity: ExpandCapacity,
    pub(super) outer_patches: usize,
}

/// Plans the session from the statement and its measured opcode counts.
pub(super) fn plan_geometry(fixture: &Fixture, geometry: &mut Geometry) -> Result<(), Failure> {
    let verifier = fixture.preprocessing.verifier();
    let meta = verifier.program().metadata();
    let log_k_ram = fixture.witness.layout().log_K_ram().try_into()?;
    let counts = fixture
        .witness
        .integer_records()
        .ok_or("missing RV64IM integer records")?
        .counts()
        .map(|count| count as u64);
    let checked = CheckedInputs::of_integer_header(
        verifier,
        &fixture.statement,
        fixture.witness.trace_exponent().map_err(debug)?,
        log_k_ram,
        &vec![0; FamilyEntry::exponent_entries(&meta.families).count()],
        fixture.witness.final_pc(),
        &counts,
    )
    .map_err(debug)?;
    plan_checked_geometry(&fixture.preprocessing, &checked, geometry)
}

pub(super) fn plan_checked_geometry(
    preprocessing: &ProverPreprocessing<WhirBits>,
    checked: &CheckedInputs<'_, WhirBits>,
    geometry: &mut Geometry,
) -> Result<(), Failure> {
    let log_sheets = checked.families().placement().log_committed_sheets();
    let proof = ProofGeometry::of(checked, checked.layout());
    geometry.fields["family_domain_exponents"] = json!(proof.family_domains);
    geometry.fields["bytecode_chunks"] = json!(proof.layout.bytecode_ra().len());
    geometry.fields["ram_chunks"] = json!(proof.layout.ram_ra().len());
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: checked.log_T() + log_sheets,
        },
        ParameterSet::default(),
        checked.trace_opening(),
    )
    .map_err(debug)?
    .with_hash_suite(preprocessing.hash_suite());
    let shape = Shape::rv64im(
        preprocessing,
        checked.families(),
        &commit,
        geometry.capacity,
        geometry.outer_patches,
    )
    .map_err(debug)?;
    let plan = fits(&shape).map_err(debug)?;
    geometry.fields["program_reserve_bytes"] = json!(check_arena(&plan, geometry.capacity)?);
    geometry.fields["arena_bytes"] = json!(plan.bytes());
    geometry.fields["upload_bytes"] = json!(plan.upload_bytes());
    geometry.fields["committed_sheets"] = json!(1 << log_sheets);
    Ok(())
}

fn expansion<D: DigitWord>(trace: TraceRef<'_, D>) -> Result<(ExpandCapacity, usize), Failure> {
    let reader = trace.reader();
    let expansion = ExpandCapacity::measure(&reader).map_err(debug)?;
    let cycles = trace.plane_view().cycle_count();
    let chunk = cycles.min(1 << 14);
    let mut words = vec![[0; 3]; chunk];
    let mut flags = vec![0; chunk];
    let mut patches = 0;
    for start in (0..cycles).step_by(chunk) {
        patches += LaneSplit::split_into(start, &mut words, &mut flags, |cycle| {
            reader.lane(cycle).map(|lane| lane.lane_values())
        })?
        .len();
    }
    Ok((expansion, patches))
}

pub(super) fn prepare(case: &Case, workload: Workload) -> Result<(Fixture, Geometry), Failure> {
    let (elf, input, memory, decode, iterations) = match workload {
        Workload::Sha2 | Workload::BtreeMap => {
            let guest = if workload == Workload::Sha2 {
                elf::sha2(case.log_t)?
            } else {
                elf::btreemap(case.log_t)?
            };
            (
                guest.elf,
                guest.input,
                guest.memory,
                guest.decode,
                Some(guest.iterations),
            )
        }
        Workload::DenseM => (
            synthetic::dense_m_elf(case.log_t),
            Vec::new(),
            fixture_memory(),
            DecodeMode::Strict,
            None,
        ),
        Workload::Ethereum => (
            synthetic::ethereum_elf(case.log_t),
            Vec::new(),
            synthetic::ethereum_memory(case.log_t),
            DecodeMode::Strict,
            None,
        ),
    };
    let program =
        preprocess_with_configuration(&elf, memory, decode, case.configuration).map_err(debug)?;
    let entry_pc = program.entry_pc;
    let memory_config = program.memory_config;
    let preprocessing = registered_program(program)?;
    let meta = preprocessing.verifier().program().metadata();
    let initial_image_words = 1_u64 << meta.geometry.log_image_words();
    let image_end = meta.image_start + initial_image_words;
    let ram_start = (RAM_START_ADDRESS - meta.lowest_address) / 8;
    let memory = MemoryConfig {
        program_size: Some(
            memory_config
                .program_size
                .unwrap_or(0)
                .max(8 * (image_end - ram_start)),
        ),
        ..memory_config
    };
    let output = trace_adapt(
        &elf,
        &input,
        &memory,
        decode,
        preprocessing.bytecode(),
        &preprocessing.image(),
        entry_pc,
    )
    .map_err(debug)?;
    if output.device.panic {
        return Err("guest panicked".into());
    }
    if workload == Workload::Sha2 {
        elf::check_sha2_output(
            iterations.ok_or("missing SHA-2 iteration count")?,
            &output.device.outputs,
        )?;
    }
    let cycles = 1_usize << case.log_t;
    let active_cycles = output.trace.source_rows;
    let max_stalls = match workload {
        Workload::Sha2 => (cycles / 100).min(4096),
        Workload::BtreeMap => cycles / 100,
        Workload::DenseM | Workload::Ethereum => 0,
    };
    let minimum = cycles - max_stalls;
    if output.trace.facts.len() != cycles || active_cycles < minimum {
        return Err(
            format!("expected {minimum} to {cycles} active cycles, got {active_cycles}").into(),
        );
    }
    let log_k_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let final_pc = output.trace.final_pc();
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(case.log_t)).map_err(debug)?,
        log_k_ram,
        final_pc,
    )
    .map_err(debug)?;
    let ram_ops = output
        .trace
        .facts
        .iter()
        .take(active_cycles)
        .filter_map(|fact| {
            preprocessing
                .bytecode()
                .rows()
                .get(fact.bytecode_index as usize)?
                .variant
        })
        .filter(|variant| variant.access().is_some_and(|access| access.kind.is_some()))
        .count();
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &output.trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        output.trace.precompile_records,
    )
    .map_err(debug)?;
    drop(output.trace.facts);
    if workload == Workload::Ethereum
        && witness
            .integer_records()
            .map(|records| records.counts().map(|count| count as u64))
            != Some(ethereum_integer_counts(case.log_t))
    {
        return Err("Ethereum M opcode counts differ from the budget shape".into());
    }
    let geometry = geometry(
        case,
        workload,
        &witness,
        active_cycles,
        ram_ops,
        initial_image_words,
        iterations,
    )?;
    Ok((
        Fixture {
            statement,
            preprocessing,
            witness,
        },
        geometry,
    ))
}

fn geometry(
    case: &Case,
    workload: Workload,
    witness: &BinaryJoltWitness,
    active_cycles: usize,
    ram_ops: usize,
    initial_image_words: u64,
    iterations: Option<u32>,
) -> Result<Geometry, Failure> {
    let cycles = witness.cycle_count();
    let log_k_bytecode = witness.layout().log_K_bytecode();
    let log_k_ram = witness.layout().log_K_ram();
    let m_records = witness
        .integer_records()
        .map_or(0, |records| records.counts().into_iter().sum::<usize>());
    let stall_cycles = cycles - active_cycles;
    if matches!(workload, Workload::DenseM | Workload::Ethereum)
        && (stall_cycles != 0 || m_records < cycles / 32)
    {
        return Err(format!("expected a zero-stall dense M trace, got {stall_cycles} stalls and {m_records} M records").into());
    }
    if workload == Workload::Ethereum {
        let expected = Ethereum::at(case.log_t);
        if ram_ops < cycles * 10_000_000 / (1 << 26)
            || (case.log_t == 26 && log_k_bytecode != 19)
            || log_k_ram != usize::from(expected.log_ram)
            || initial_image_words != 1 << expected.log_image
        {
            return Err(format!("unexpected Ethereum geometry: bytecode {log_k_bytecode}, RAM {log_k_ram}, image {initial_image_words}, RAM operations {ram_ops}").into());
        }
    }

    let (used, outer_patches) = match witness.trace() {
        WitnessTraceRef::Narrow(trace) => expansion(trace)?,
        WitnessTraceRef::Wide(trace) => expansion(trace)?,
    };
    let default = ExpandCapacity::for_trace(case.log_t.into(), false, used.bytecode_rows);
    let capacity = default.covering(used);
    let fields = json!({
        "log_K_bytecode": log_k_bytecode,
        "log_K_ram": log_k_ram,
        "initial_image_words": initial_image_words,
        "guest_iterations": iterations,
        "active_cycles": active_cycles,
        "stall_cycles": stall_cycles,
        "ram_ops": ram_ops,
        "m_records": m_records,
        "outer_patches": outer_patches,
        "expand_tape_entries": used.tape,
        "expand_patches": used.patches,
        "expand_default_tape_capacity": default.tape,
        "expand_default_patch_capacity": default.patches,
        "expand_tape_capacity": capacity.tape,
        "expand_patch_capacity": capacity.patches,
        "expand_static_bytes": capacity.static_bytes(),
        "expand_fallback_pct": null,
    });
    Ok(Geometry {
        fields,
        capacity,
        outer_patches,
    })
}

// keep: (b) check the full T26 Ethereum header without materializing 2^26 cycles
#[test]
fn ethereum_t26_committed_header_is_admitted() -> Result<(), Failure> {
    use common::jolt_device::JoltDevice;

    let log_t = 26;
    let expected = Ethereum::at(log_t);
    let program = preprocess_with_configuration(
        &synthetic::ethereum_elf(log_t),
        synthetic::ethereum_memory(log_t),
        DecodeMode::Strict,
        Configuration::RV64I.with(Addon::M),
    )?;
    let statement = Statement {
        continuation: None,
        device: JoltDevice::new(&program.memory_config),
    };
    let preprocessing = registered_program(program)?;
    let verifier = preprocessing.verifier();
    let meta = verifier.program().metadata();
    assert_eq!(meta.geometry.log_K_bytecode(), 19);
    assert_eq!(
        meta.geometry.log_image_words(),
        usize::from(expected.log_image)
    );
    let checked = CheckedInputs::of_integer_header(
        verifier,
        &statement,
        TraceExponent::try_from(u64::from(log_t))?,
        expected.log_ram,
        &vec![0; FamilyEntry::exponent_entries(&meta.families).count()],
        meta.entry_pc,
        &ethereum_integer_counts(log_t),
    )?;
    let capacity =
        ExpandCapacity::for_trace(log_t.into(), false, preprocessing.bytecode().rows().len());
    let mut geometry = Geometry {
        fields: json!({}),
        capacity,
        outer_patches: capacity.patches,
    };
    plan_checked_geometry(&preprocessing, &checked, &mut geometry)
}
