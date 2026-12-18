//! Host cost of splitting every cycle's lane for `spartan.outer`, the old way
//! against the staged way, on the RV64I counting-loop fixture.
//!
//! The old way, `lane_split`, collects one owned `LaneSplit` (24 bytes of
//! words and a flag byte per cycle) and drops it after the upload. The staged
//! way writes the words of one upload slot at a time into a reused buffer of
//! the device plan's slot size, so only the flags are allocated per proof.
//! Both decode each cycle the same way; the difference is the allocation,
//! its page faults, and its release.
//!
//! ```text
//! cargo run --release -p binary-jolt-cuda --features test-utils \
//!     --example outer_split_bench -- [log_t] [repeats]
//! ```
#![expect(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::panic,
    reason = "a benchmark binary reports to stdout and stops on fixture errors"
)]

use std::time::{Duration, Instant};

use binary_jolt_arith::Configuration;
use binary_jolt_kernels::outer::lane_rows::LaneSplit;
use binary_jolt_prover::plane::WitnessTraceRef;
use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::whir::WhirBits;

/// Bytes of one upload slot per eight cycles, as the device budget sizes it.
const SLOT_BYTES_PER_EIGHT_CYCLES: usize = 21;

fn main() {
    let mut args = std::env::args().skip(1);
    let log_t: u8 = args.next().map_or(26, |arg| arg.parse().unwrap());
    let repeats: usize = args.next().map_or(3, |arg| arg.parse().unwrap());

    let start = Instant::now();
    let program = Program::CountingLoop;
    let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
        program,
        log_t,
        program.words(),
        3,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    let WitnessTraceRef::Narrow(trace) = witness.trace() else {
        panic!("the RV64I fixture uses 64-bit digits");
    };
    let reader = trace.reader();
    let cycles = witness.cycle_count();
    let lane = |cycle: usize| reader.lane(cycle).map(|lane| lane.lane_values());
    println!(
        "fixture: log_t {log_t}, {cycles} cycles, {} rayon threads, built in {:.1} s",
        rayon::current_num_threads(),
        start.elapsed().as_secs_f64()
    );

    let slot_cycles = (cycles * SLOT_BYTES_PER_EIGHT_CYCLES / 8) / size_of::<[u64; 3]>();
    let mut slot = vec![[0_u64; 3]; slot_cycles.max(1)];
    for run in 0..repeats {
        let start = Instant::now();
        let split = LaneSplit::collect(cycles, lane).unwrap();
        let collected = start.elapsed();
        let irregular = split.irregular.len();
        drop(split);
        let total = start.elapsed();
        println!(
            "run {run} old: collect {:.2} ms, drop {:.2} ms, total {:.2} ms, {irregular} irregular",
            ms(collected),
            ms(total.saturating_sub(collected)),
            ms(total)
        );

        let start = Instant::now();
        let mut flags = vec![0_u8; cycles];
        let mut irregular = Vec::new();
        for (flags, first) in flags
            .chunks_mut(slot.len())
            .zip((0..cycles).step_by(slot.len()))
        {
            let words = &mut slot[..flags.len()];
            irregular.extend(LaneSplit::split_into(first, words, flags, lane).unwrap());
        }
        let filled = start.elapsed();
        let count = irregular.len();
        drop((flags, irregular));
        let total = start.elapsed();
        println!(
            "run {run} staged: fill {:.2} ms in slots of {} cycles, drop {:.2} ms, total {:.2} ms, {count} irregular",
            ms(filled),
            slot.len(),
            ms(total.saturating_sub(filled)),
            ms(total)
        );
    }
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}
