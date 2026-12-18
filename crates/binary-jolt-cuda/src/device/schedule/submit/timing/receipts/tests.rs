use std::error::Error;

use super::*;

const SESSION: Session<'static> = Session {
    run: "cold-cache",
    sha: [1; 20],
    device: 0,
    suite: HashSuite::Sha3_256,
    workload: "fixture",
    cut: 2,
    role: Role::Middle,
    route: "joint",
    generation: 4,
    pass: 1,
    warm: true,
    diagnostic: true,
    model_version: 1,
};

fn fixture() -> (Vec<Declaration<'static>>, Vec<Receipt<'static>>) {
    [
        ("driver", Clock::DeviceStream(0), None, 0..80),
        ("interpret", Clock::DeviceStream(0), Some(0), 10..60),
        ("grind", Clock::DeviceStream(0), Some(1), 20..40),
        ("terminal", Clock::DeviceStream(0), Some(0), 60..75),
        ("worker", Clock::DeviceStream(1), None, 50..90),
        ("wait", Clock::HostThread(0), None, 70..96),
        ("image", Clock::DeviceStream(0), None, 0..0),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (operation, clock, parent, ns))| {
        let key = Key {
            clock,
            invocation: 1,
            node: i as u64,
            part: 0,
            group: "batch",
            operation,
            occurrence: 0,
            oracle: 1,
            completion: i as u64,
        };
        let work = (!ns.is_empty()).then_some(Work {
            capacity: 8,
            count: 8,
            bytes: 64,
        });
        (
            Declaration {
                key,
                parent,
                work,
                predicted_ms: if work.is_some() { 0.00001 } else { 0.0 },
                guards: &[],
            },
            Receipt {
                key,
                session: SESSION,
                measurement: work.map(|work| Measurement {
                    ns,
                    work,
                    trials: 0,
                    cache_hits: 0,
                    fences: 0,
                    device_peaks: None,
                }),
            },
        )
    })
    .unzip()
}

// keep: (c) A discrete clock oracle counts nested driver epochs once and concurrent engines separately.
#[test]
fn exclusive_ownership() -> Result<(), Invalid> {
    let (mut plan, mut marks) = fixture();
    plan[2].predicted_ms = 9.9999e-6;
    marks.swap(4, 5);
    let report = account(SESSION, 0..100, &plan, &marks)?;
    let mut ticks = [0u64; 7];
    for t in 0..100 {
        if let Some(i) = (0..4).rev().find(|&i: &usize| {
            marks[i]
                .measurement
                .as_ref()
                .is_some_and(|m| m.ns.contains(&t))
        }) {
            ticks[i] += 1;
        }
    }
    ticks[4] = 40;
    ticks[5] = 26;
    for (i, expected) in ticks.into_iter().enumerate() {
        assert_eq!(report.by_completion[&(i as u64)].exclusive_ns, expected);
    }
    assert_eq!(report.subtotal(&[0, 1, 2, 3])?, 80);
    assert_eq!(report.subtotal(&[1, 1]), Err(Invalid::Duplicate(1)));
    assert_eq!(report.covered_ns, 96);
    assert_eq!(report.unexplained_ns, 4);
    assert_eq!(report.concurrent_ns, 50);
    assert!(!report.by_completion[&2].within_forecast());
    assert!(report.by_completion[&0].within_forecast());
    Ok(())
}

// keep: (e) Reject stale, reordered, incomplete and inconsistent records even inside a covered wall.
#[test]
fn corrupt_receipts() {
    let (plan, marks) = fixture();
    let mut orphan = plan.clone();
    orphan[6].parent = Some(8);
    assert_eq!(
        account(SESSION, 0..100, &orphan, &marks).err(),
        Some(Invalid::Order(6))
    );
    let check = |rows: &[Receipt<'_>]| account(SESSION, 0..100, &plan, rows).err();
    assert_eq!(check(&marks[..6]), Some(Invalid::Missing(6)));
    let mut rows = marks.clone();
    rows.push(marks[5].clone());
    assert_eq!(check(&rows), Some(Invalid::Duplicate(5)));
    rows.clone_from(&marks);
    rows[1].session.generation += 1;
    assert_eq!(check(&rows), Some(Invalid::Session));
    rows.clone_from(&marks);
    rows[2].measurement = None;
    assert_eq!(check(&rows), Some(Invalid::Work(2)));
    rows.clone_from(&marks);
    rows[6].measurement.clone_from(&marks[1].measurement);
    assert_eq!(check(&rows), Some(Invalid::Work(6)));
    rows.clone_from(&marks);
    rows.swap(1, 2);
    assert!(check(&rows).is_some());
    for (id, start, end, expected) in [
        (2, 21, 20, Invalid::Interval(2)),
        (3, 59, 75, Invalid::Interval(3)),
        (3, 60, 81, Invalid::Interval(3)),
        (5, 70, 95, Invalid::Gap(5)),
    ] {
        rows.clone_from(&marks);
        if let Some(mark) = &mut rows[id].measurement {
            mark.ns = start..end;
        }
        assert_eq!(check(&rows), Some(expected));
    }
}

// keep: (c) C validation and GF25 Read/Value enforce both current and historical unrounded 2x guards.
#[test]
fn dual_historical_and_current_guards() -> Result<(), Box<dyn Error>> {
    use super::guards::{
        c_validate_guards, gf25_read_guards, gf25_value_guards, ram25_middle_foreground_guards,
    };

    let (min_bytes, min_ms, _) = c_validate_guards(65_539, 0, 0, 0).ok_or("valid cap")?;
    assert_eq!(min_bytes, 38_799_088);
    assert!((min_ms - 0.069_764_522).abs() < 1e-6);
    let (bytes, cur_ms, hist) =
        c_validate_guards(65_539, 32 * 65_539, 32 * 65_539, 65_536).ok_or("worked example")?;
    assert_eq!(bytes, 43_059_120);
    assert!((cur_ms - 0.073_691_368).abs() < 1e-6);
    let (fg_ms, fg_hist) = ram25_middle_foreground_guards(cur_ms);
    assert!((fg_ms - 13.192_458).abs() < 1e-5);
    assert!((fg_hist[0].predicted_ms - 13.183_697).abs() < 1e-6);

    // An interval between historical 2x (~129,860 ns) and current 2x (~147,382 ns)
    // passes current forecast but fails the independent historical 32 MiB guard.
    let key = Key {
        clock: Clock::DeviceStream(0),
        invocation: 1,
        node: 0,
        part: 0,
        group: "c",
        operation: "cuda.c.validate",
        occurrence: 0,
        oracle: 1,
        completion: 0,
    };
    let work = Work {
        capacity: bytes,
        count: 65_539,
        bytes,
    };
    let plan = [Declaration {
        key,
        parent: None,
        work: Some(work),
        predicted_ms: cur_ms,
        guards: &hist,
    }];
    let marks = [Receipt {
        session: SESSION,
        key,
        measurement: Some(Measurement {
            ns: 0..135_000,
            work,
            trials: 0,
            cache_hits: 0,
            fences: 0,
            device_peaks: None,
        }),
    }];
    let report = account(SESSION, 0..135_000, &plan, &marks)?;
    let charge = report.by_completion[&0];
    assert!(charge.within_forecast());
    assert!(!charge.within_guards);
    assert_eq!(charge.verdict(), "fail");
    assert_eq!(report.failed_completions(), vec![0]);

    let (r1, rg1) = gf25_read_guards(1 << 26, 1 << 25, 1).ok_or("read 1")?;
    let (r8, rg8) = gf25_read_guards(1 << 26, 1 << 25, 8).ok_or("read 8")?;
    let (v1, vg) = gf25_value_guards(1 << 26, 1 << 25, 1).ok_or("value 1")?;
    let (v5, _) = gf25_value_guards(1 << 26, 1 << 25, 5).ok_or("value 5")?;
    assert!((r1 - 75.791_335).abs() < 1e-5 && (r8 - 75.805_335).abs() < 1e-5);
    assert!((v1 - 30.053_884).abs() < 1e-5 && (v5 - 30.061_884).abs() < 1e-5);
    assert!((rg1[0].predicted_ms - rg8[0].predicted_ms).abs() < 1e-12);
    assert_eq!(rg1[1].predicted_ms, 75.785);
    assert_eq!(vg[1].predicted_ms, 30.054);
    assert!(gf25_read_guards(1 << 26, 1 << 25, 0).is_none());
    assert!(gf25_read_guards(1 << 26, 1 << 25, 9).is_none());
    assert!(gf25_value_guards(1 << 26, 1 << 25, 0).is_none());
    assert!(gf25_value_guards(1 << 26, 1 << 25, 6).is_none());
    Ok(())
}
