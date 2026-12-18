//! Binary family fixtures exercise the registered execution stream.
use super::*;
use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::stages::link::binary::shapes;
use binary_jolt_verifier::test_utils::grind_audit::{check_phase_table, record};
use binary_jolt_verifier::verifier::{read_router, CycleSession};

pub(super) fn cycles<S: BitsCommitmentProver>(
    prepared: &Prepared<S>,
    proof: &[u8],
) -> CycleSession {
    let header = header(prepared, proof);
    let checked = checked(prepared, proof);
    let mut router = read_router::<_, RecordedTranscript>(&checked, &header, None, &[]).unwrap();
    router.read_cycles(&checked).unwrap()
}

pub(super) fn gather_cells(
    items: &[Item],
    cycle: &CycleSession,
    config: Configuration,
) -> Vec<usize> {
    let outputs = wire::ranges(items, "router.cycles", "output").collect::<Vec<_>>();
    // The two shared cells and each straddle family’s trace and link weights follow the products.
    let end = outputs.len()
        - cycle
            .values
            .straddle
            .as_ref()
            .map_or(0, |s| 2 + 2 * s.families.iter().flatten().count());
    // Each family sends its weights and Inc. Only Xgf128 sends reflected reads.
    let count = 13 * usize::from(config.xgf128()) + 6 * usize::from(config.zbc());
    outputs[end - count..end]
        .iter()
        .map(|field| field.start)
        .collect()
}

pub(super) fn family_case<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()> + 'static>(
    configuration: Configuration,
) -> bool
where
    Prepared<S>: Sync,
{
    let mut portless = false;
    for mode in MODES {
        let prepared = prepare::<S>(configuration, mode);
        let (proof, items) = wire::capture(|| prove(&prepared));
        execution(&prepared, &proof).unwrap();
        for threads in [1, 4] {
            assert_eq!(
                proof,
                run_in_pool(threads, || prove(&prepared)),
                "{configuration} {mode:?} threads={threads}"
            );
        }
        let checked = checked(&prepared, &proof);
        assert!(
            !checked.families().binary().is_empty(),
            "{configuration} {mode:?}"
        );
        if !configuration.m() && mode == ProgramMode::Public {
            portless |= checked.port_plan().is_empty();
            assert!(checked
                .hosting()
                .unwrap()
                .members(RoundBatch::Bytecode)
                .next()
                .is_some());
            let key = prepared.preprocessing.verifier();
            let phases = record(key, &prepared.statement, &proof).unwrap();
            let _ = check_phase_table(key, &prepared.statement, &proof, &phases).unwrap();
        }
        let cycle = cycles(&prepared, &proof);
        let shapes = shapes(checked.families()).unwrap();
        let mut cells = gather_cells(&items, &cycle, configuration);
        assert_eq!(cycle.output.reflected.is_some(), configuration.xgf128());
        if let Some(inc) = cycle.values.inc {
            let straddles = cycle
                .values
                .straddle
                .as_ref()
                .map_or(0, |s| s.families.iter().flatten().count());
            let field = wire::ranges(&items, "router.cycles", "output")
                .nth(15 + usize::from(cycle.values.advice.is_some()) + straddles)
                .unwrap();
            assert_eq!(wire::values(&proof, field.clone()), [inc]);
            cells.push(field.start);
        }
        let outer = wire::ranges(&items, "spartan.outer", "output").collect::<Vec<_>>();
        cells.extend(
            outer[outer.len() - 4 * shapes.len()..]
                .iter()
                .map(|r| r.start),
        );
        let coverage = wire::ranges(&items, "binary.coverage", "fields")
            .flat_map(|field| field.step_by(16))
            .collect::<Vec<_>>();
        assert_eq!(coverage.len(), shapes.len());
        cells.extend(coverage);
        let window = shapes.iter().map(|shape| shape.rounds()).max().unwrap();
        let native = 1 + 256 * usize::from(checked.static_geometry().is_some());
        let integer = cycle
            .integer
            .iter()
            .map(|member| member.certificate().read_count())
            .sum::<usize>();
        let records = shapes.iter().map(BinaryRecordShape::record_outputs).sum();
        let outputs = wire::ranges(&items, "memory.bytecode", "output")
            .skip(native + integer)
            .take(records)
            .map(|field| field.start)
            .collect::<Vec<_>>();
        assert_eq!(outputs.len(), records);
        cells.extend(outputs);
        let rounds = wire::ranges(&items, "memory.bytecode", "fields").collect::<Vec<_>>();
        for field in &rounds[rounds.len() - window..] {
            cells.extend(field.clone().step_by(16));
        }
        for at in cells {
            let mut changed = proof.clone();
            changed[at] ^= 1;
            assert!(
                execution(&prepared, &changed).is_err(),
                "{configuration} {mode:?}: accepted change at {at}"
            );
        }
    }
    portless
}

pub(super) fn placement_case<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    configuration: Configuration,
) {
    let prepared = prepare::<S>(configuration, ProgramMode::Committed);
    let (exponents, family) = family_commitment(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )
    .unwrap();
    let checked = checked(&prepared, &prove(&prepared));
    let descriptor = checked.families();
    assert_eq!(descriptor.exponents(), exponents);
    let (family, committed) = family.unwrap();
    assert_eq!(descriptor.binary().len(), family.binary_tables().len());
    for ((placed, table), shape) in descriptor
        .binary()
        .iter()
        .zip(family.binary_tables())
        .zip(shapes(descriptor).unwrap())
    {
        let capacity = shape.physical_capacity(&placed.rects).unwrap();
        let mut rects = placed.rects.iter();
        for (tile, width) in shape.physical_group_widths().into_iter().enumerate() {
            for (first, bits) in ranges(capacity) {
                let rect = rects.next().unwrap();
                for offset in 0..1usize << bits {
                    for column in 0..width {
                        let expected =
                            shape
                                .physical_source(tile, column)
                                .is_some_and(|(group, col)| {
                                    table.groups[group]
                                        .bit(first as usize + offset, col)
                                        .unwrap()
                                });
                        let (column, row) = rect.cell((offset * width + column) as u64);
                        let actual = (committed[row as usize][column / 64] >> (column % 64)) & 1;
                        assert_eq!(actual != 0, expected);
                    }
                }
            }
        }
        assert!(rects.next().is_none());
    }
}

pub(super) fn compiled_case<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    name: &str,
    elf: &[u8],
    configuration: Configuration,
    output: u64,
) {
    let prepared = fixture::prepare_elf_with_scheme::<S>(
        elf,
        configuration,
        ProgramMode::Committed,
        &7_u64.to_le_bytes(),
        (),
        &Admission::fixture::<S>(configuration, ProgramMode::Committed),
    );
    assert_eq!(
        prepared.statement.device.outputs,
        output.to_le_bytes(),
        "{name}"
    );
    let proof = prove(&prepared);
    execution(&prepared, &proof).unwrap();
}

pub(super) fn scaled_case<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    labels: (&str, &str, bool),
    elf: &[u8],
    configuration: Configuration,
    output: u64,
    input: u64,
    padded_log_t: Option<u8>,
) -> u8 {
    let (workload, suffix, realistic) = labels;
    let prepared = fixture::prepare_elf_padded_with_scheme::<S>(
        elf,
        configuration,
        ProgramMode::Committed,
        &input.to_le_bytes(),
        (),
        padded_log_t,
        &Admission::fixture::<S>(configuration, ProgramMode::Committed),
    );
    let integer_records = if configuration.m() {
        prepared
            .witness
            .integer_records()
            .unwrap()
            .counts()
            .iter()
            .sum::<usize>()
    } else {
        match prepared.witness.trace() {
            WitnessTraceRef::Narrow(trace) => family::calls(&trace.reader()).unwrap().len(),
            WitnessTraceRef::Wide(trace) => family::calls(&trace.reader()).unwrap().len(),
        }
    };
    assert_eq!(
        integer_records,
        if workload == "mixed" && suffix != "-software" {
            14
        } else {
            0
        }
    );
    assert_eq!(
        prepared.statement.device.outputs,
        output.to_le_bytes(),
        "{workload}{suffix} realistic={realistic}"
    );
    if suffix == "-control" {
        assert_eq!(
            Some(prepared.witness.trace_exponent().unwrap().get()),
            padded_log_t
        );
        let proof = prove(&prepared);
        assert_eq!(checked(&prepared, &proof).families().binary().len(), 0);
        execution(&prepared, &proof).unwrap();
    }
    prepared.witness.trace_exponent().unwrap().get()
}
