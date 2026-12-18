use crate::plane::{BinaryJoltWitness, DigitWord, Witness, WitnessTrace};
use binary_jolt_arith::CycleFacts;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_pcs::snapshot::Snapshot;
use std::mem::{size_of, size_of_val};

pub(super) fn record_facts(rows: &Vec<CycleFacts>, chunk: usize) {
    tracing::info!(target: "continuation.resources", chunk, owner = "producer_facts", bytes = rows.capacity() * size_of::<CycleFacts>());
}

/// The facts a build consumes, apart from the cutter's buffer it may overlap with.
pub(super) fn record_cut_facts(chunk: usize, bytes: usize) {
    tracing::info!(target: "continuation.resources", chunk, owner = "cut_facts", bytes);
}

pub(super) fn record_sparse(rows: &Vec<(u64, u64)>) {
    tracing::info!(target: "continuation.resources", owner = "carried_sparse_ram", bytes = rows.capacity() * size_of::<(u64, u64)>());
}

pub(super) fn record_snapshot(owner: &'static str, snapshot: Option<&Snapshot>) {
    let bytes = snapshot.map_or(0, |snapshot| {
        size_of_val(snapshot.rows().as_ref()) + snapshot.retained_encoding_bytes()
    });
    tracing::info!(target: "continuation.resources", owner, bytes);
}

fn replay_bytes<D: DigitWord>(witness: &Witness<D>) -> usize {
    let trace = &witness.trace;
    trace.digit_buffer().capacity() * size_of::<D>()
        + (0..TraceLayout::TRACE_WORDS)
            .filter_map(|column| trace.word_buffer(column))
            .map(|words| words.capacity() * size_of::<u64>())
            .sum::<usize>()
}

pub(super) fn record_witness(witness: Option<&BinaryJoltWitness>) {
    let capacities = witness.map_or([0; 5], |witness| {
        let replay = match &witness.trace {
            WitnessTrace::Narrow(witness) => replay_bytes(witness),
            WitnessTrace::Wide(witness) => replay_bytes(witness),
        };
        [
            size_of_val(witness.bits().as_ref()),
            replay,
            witness.final_ram.capacity() * size_of::<u64>(),
            witness.initial_ram.capacity() * size_of::<(u64, u64)>(),
            witness.integer_records().map_or(0, |records| {
                size_of_val(records.all_cycles()) + records.len() * size_of::<u64>()
            }),
        ]
    });
    let owners = [
        "witness_bits",
        "witness_replay",
        "witness_dense_ram",
        "witness_sparse_ram",
        "witness_integer_records_payload",
    ];
    for (owner, bytes) in owners.into_iter().zip(capacities) {
        tracing::info!(target: "continuation.resources", owner, bytes);
    }
}
