#![expect(
    clippy::unwrap_used,
    reason = "test assertions fail on accounting errors"
)]

#[expect(
    dead_code,
    reason = "the tests exercise accounting contracts without installing the global bench subscriber"
)]
#[path = "../benches/support/stage_timing.rs"]
mod stage_timing;

use stage_timing::rusage::{self, Error, Sample, Usage};
use stage_timing::{cpu_sum, StageTiming};

#[test]
fn rusage_raw_samples_preserve_user_system_and_negative_errors() {
    let start = Sample {
        user_sec: 7,
        user_usec: 900_000,
        system_sec: 2,
        system_usec: 750_000,
    };
    let end = Sample {
        user_sec: 9,
        user_usec: 150_000,
        system_sec: 3,
        system_usec: 250_000,
    };
    let usage = start.delta(&end).unwrap();
    assert_eq!(
        usage,
        Usage {
            user: 1.25,
            system: 0.5,
            total: 1.75
        }
    );
    assert!(end.delta(&start).is_err());
    assert!(start
        .delta(&Sample {
            user_usec: 1_000_000,
            ..end
        })
        .is_err());
    assert!(Sample {
        system_sec: -1,
        ..start
    }
    .delta(&end)
    .is_err());
    assert_eq!(
        usage
            .unattributed(Usage {
                user: 0.25,
                system: 0.25,
                total: 0.5
            })
            .unwrap(),
        Usage {
            user: 1.0,
            system: 0.25,
            total: 1.25
        }
    );
    assert!(Usage::default().unattributed(usage).is_err());
    let unavailable = rusage::usage_json(&Err(Error("clock failed".to_owned())));
    assert!(unavailable.contains("\"status\":\"unavailable\""));
    assert!(unavailable.contains("clock failed"));
    assert!(!unavailable.contains("total_s"));
}

#[test]
fn top_level_stage_cpu_never_adds_nested_span_cpu() {
    let timing = StageTiming::scoped_with_cpu(|| {
        tracing::info_span!("rv64i.spartan.outer").in_scope(|| {
            tracing::info_span!("f2.position").in_scope(|| {
                tracing::info_span!("cuda.readback").in_scope(|| {});
            });
        });
        tracing::info_span!("rv64i.spartan.inner").in_scope(|| {});
    });
    let cpu = timing.take_cpu();
    assert_eq!(
        cpu.iter().map(|(key, _)| key.as_ref()).collect::<Vec<_>>(),
        ["rv64i.spartan.outer", "rv64i.spartan.inner"]
    );
    assert!(cpu
        .iter()
        .all(|(_, total)| total.intervals.len() == 1 && total.usage.is_ok()));
    assert!(cpu_sum(&cpu).is_ok());
    let wall = timing.take();
    assert_eq!(wall.len(), 4);
    assert!(wall.iter().all(|(_, total)| total.count == 1));
}

#[test]
fn overlapping_process_intervals_are_unavailable() {
    let timing = StageTiming::scoped_with_cpu(|| {
        let first = tracing::info_span!(parent: None, "rv64i.spartan.outer");
        let second = tracing::info_span!(parent: None, "rv64i.spartan.inner");
        let _first = first.enter();
        let _second = second.enter();
    });
    let cpu = timing.take_cpu();
    assert_eq!(cpu.len(), 2);
    assert!(cpu.iter().all(|(_, total)| total.usage.is_err()));
    assert!(cpu_sum(&cpu).is_err());
    assert!(stage_timing::cpu_json(&cpu).contains("\"host_cpu_s\":null"));
}

#[test]
fn process_rusage_includes_worker_cpu() {
    use libc::{timespec as Timespec, CLOCK_THREAD_CPUTIME_ID};
    use std::hint::black_box;
    use std::mem::MaybeUninit;

    let start = Sample::read().unwrap();
    let worker_cpu_ns = std::thread::spawn(|| {
        let thread_cpu_ns = || {
            let mut raw = MaybeUninit::<Timespec>::uninit();
            // SAFETY: raw points to writable timespec storage; clock_gettime
            // initializes it on the successful return checked below.
            let result = unsafe { libc::clock_gettime(CLOCK_THREAD_CPUTIME_ID, raw.as_mut_ptr()) };
            assert_eq!(result, 0);
            // SAFETY: the successful clock_gettime above initialized raw.
            let raw = unsafe { raw.assume_init() };
            i128::from(raw.tv_sec) * 1_000_000_000 + i128::from(raw.tv_nsec)
        };
        let start = thread_cpu_ns();
        let mut value = black_box(7_u64);
        loop {
            for addend in 0..8192_u64 {
                value = black_box(
                    value
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(addend),
                );
            }
            let elapsed = thread_cpu_ns() - start;
            if elapsed >= 20_000_000 {
                let _ = black_box(value);
                break elapsed;
            }
        }
    })
    .join()
    .unwrap();
    let usage = start.delta(&Sample::read().unwrap()).unwrap();
    // Four timeval counter observations (user/system at both boundaries) have
    // at most four microseconds of combined quantization uncertainty.
    assert!(usage.total * 1_000_000_000.0 + 4_000.0 >= worker_cpu_ns as f64);
}
