//! Storage release and allocation bounds for the shared value group.

use super::*;
use crate::support::allocation_tests;
use crate::support::allocator::{
    drain_drops, with_allocation_pool, AllocationMeasurement, CountingAllocator,
    RAYON_WORKER_ALLOWANCE,
};
use rayon::ThreadPool;
use std::mem::{size_of, take};

// keep: (a) construction releases RAM bytes and the first bind releases the input tables
#[test]
fn new_releases_ram_and_first_bind_releases_the_input_tables() {
    with_allocation_pool(1, |pool| {
        pool.install(|| {
            let mut fixture = Fixture::new(8, Stores::Mixed);
            let memory = fixture.memory();
            let relation = fixture.relation([REGISTERS_OUTER.1, RAM_OUTER.1]);
            let inc = take(&mut fixture.inc);
            let weak = Arc::downgrade(&inc);
            let mut core =
                ValEvaluationCore::new(Arc::clone(&memory), inc, &fixture.r_cycle).unwrap();
            let ram = MemoryTrace::into_ram_chunks(memory).unwrap();
            assert_eq!(ram.cycles(), 256);
            let _members = BOTH.map(|slot| fixture.register(&mut core, slot).unwrap());
            core.configure(&inputs(&[REGISTERS_OUTER, RAM_OUTER]))
                .unwrap();
            let challenge = F128::from_raw(173);
            let first = core.prove_round(None, 0, relation.claim()).unwrap();
            assert!(weak.upgrade().is_some());
            let before = CountingAllocator::live_bytes();
            let second = core
                .prove_round(Some(challenge), 1, first.evaluate(challenge))
                .unwrap();
            assert_eq!(second, relation.message(&[challenge]));
            drop(second);
            // The first bind queues the input tables' release on the pool.
            drain_drops(pool);
            assert!(weak.upgrade().is_none());
            assert!(
                CountingAllocator::live_bytes()
                    <= before - 8 * 256
                        + (32 + 1) * size_of::<F128>()
                        + RAYON_WORKER_ALLOWANCE.bytes
            );
        });
    });
}

// keep: (a) configuration frees exactly the unselected RAM table
#[test]
fn configuration_releases_an_unselected_ram_table() {
    with_allocation_pool(1, |pool| {
        pool.install(|| {
            let fixture = Fixture::new(12, Stores::Mixed);
            // Net bytes a registers-only configuration frees. The control core never
            // registers RAM, so the difference is the table alone.
            let freed = |registered: &[usize]| {
                let (mut core, _members) = fixture.group(registered);
                let selected = inputs(&[REGISTERS_OUTER]);
                let before = CountingAllocator::live_bytes();
                core.configure(&selected).unwrap();
                before.cast_signed() - CountingAllocator::live_bytes().cast_signed()
            };
            let control = freed(&[REGISTERS]);
            assert_eq!(
                freed(&BOTH) - control,
                (size_of::<F128>() << 12).cast_signed()
            );
        });
    });
}

// keep: (a) the fourth bind frees the last source bytes the core holds
#[test]
fn fourth_bind_releases_source_bytes_without_an_external_trace_owner() {
    with_allocation_pool(1, |pool| {
        pool.install(|| {
            let fixture = Fixture::new(13, Stores::Mixed);
            let cycles = 1 << 13;
            let (mut core, _members) = fixture.group(&[RAM]);
            core.configure(&inputs(&[RAM_OUTER])).unwrap();
            let _ = core.prove_round(None, 0, ZERO).unwrap();
            let challenges = &fixture.r_cycle;
            for round in 1..4 {
                let _ = core
                    .prove_round(Some(challenges[round - 1]), round, ZERO)
                    .unwrap();
            }
            drain_drops(pool);
            let before = CountingAllocator::live_bytes();
            let _ = core.prove_round(Some(challenges[3]), 4, ZERO).unwrap();
            drain_drops(pool);
            // Four source bytes per cycle become the store column's one field
            // element per sixteen cycles at LazyFoldedRa's fourth bind.
            assert!(
                CountingAllocator::live_bytes() + 3 * cycles
                    <= before + RAYON_WORKER_ALLOWANCE.bytes,
                "before={before} after={}",
                CountingAllocator::live_bytes()
            );
        });
    });
}

/// The allocation count of registration through the finish, whose storage must
/// return to the level before construction.
fn measure_allocations(pool: &ThreadPool, log_t: usize) -> usize {
    let threads = pool.current_num_threads();
    let runtime_bytes = threads * RAYON_WORKER_ALLOWANCE.bytes;
    let mut fixture = Fixture::new(log_t, Stores::Mixed);
    let memory = fixture.memory();
    let ra = take(&mut fixture.ra);
    let selected = inputs(&[REGISTERS_OUTER, RAM_OUTER]);
    let [registers, ram] = fixture.coefficients;
    let challenges = point(log_t, &mut rng(1411));
    let baseline = CountingAllocator::live_bytes();
    let mut core = ValEvaluationCore::new(
        Arc::clone(&memory),
        Arc::clone(&fixture.inc),
        &fixture.r_cycle,
    )
    .unwrap();
    let measurement = AllocationMeasurement::begin();
    let _members = [
        core.registers(&fixture.a_reg, registers).unwrap(),
        core.ram(ra, Vec::new(), ram, None).unwrap(),
    ];
    core.configure(&selected).unwrap();
    let mut claim = ZERO;
    for round in 0..log_t {
        let bind = round.checked_sub(1).map(|previous| challenges[previous]);
        claim = core
            .prove_round(bind, round, claim)
            .unwrap()
            .evaluate(challenges[round]);
    }
    drain_drops(pool);
    let before_finish = CountingAllocator::live_bytes();
    core.finish_rounds(challenges[log_t - 1]).unwrap();
    // LazyFoldedRa queues branch/source drops at bind four; finish
    // that owned work before checking this pool's released bytes.
    drain_drops(pool);
    let live = CountingAllocator::live_bytes();
    assert!(
        live + (24 << log_t) <= before_finish + runtime_bytes,
        "log_t={log_t} threads={threads} before_finish={before_finish} after_finish={live}"
    );
    let stats = measurement.finish();
    assert!(
        stats.allocs <= 16 * log_t + 64 + threads * RAYON_WORKER_ALLOWANCE.allocs,
        "log_t={log_t} threads={threads} allocs={}",
        stats.allocs
    );
    assert_eq!(stats.final_bytes, 0);
    assert!(
        CountingAllocator::live_bytes() <= baseline + runtime_bytes,
        "log_t={log_t} threads={threads} live={live} baseline={baseline}"
    );
    assert_eq!(Arc::strong_count(&fixture.inc), 1);
    assert_eq!(Arc::strong_count(&memory), 1);
    stats.allocs
}

fn check_allocations(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    let sizes = if threads == 1 { [8, 14] } else { [13, 19] };
    let counts = sizes.map(|log_t| {
        pool.install(|| {
            let baseline = CountingAllocator::live_bytes();
            let allocs = measure_allocations(pool, log_t);
            drain_drops(pool);
            let live = CountingAllocator::live_bytes();
            assert!(
                live <= baseline + threads * RAYON_WORKER_ALLOWANCE.bytes,
                "log_t={log_t} threads={threads}: lifecycle live={live} baseline={baseline}"
            );
            allocs
        })
    });
    assert!(
        counts[1] <= counts[0] + 16 * 6 + threads * RAYON_WORKER_ALLOWANCE.allocs,
        "threads={threads} counts={counts:?}"
    );
}

// keep: (a) allocations are linear in the rounds and the finish releases all storage
allocation_tests! {
    allocations => check_allocations;
}
