//! The RAM producers on the device: each member's schedule run matches the run
//! of its CPU core, round by round, at its outputs and at the sponge state,
//! from a dirty scratch and again when run twice.

use super::super::super::input::{RamInitial, RamRanges, RamTrace};
use super::*;
use crate::device::schedule::{Producer, SchedulePlan, TailMode};
use crate::device::{Device, DeviceTable, GpuError, ProofContext, Shape, TableId};
use binary_jolt_transcript::schedule::EndState;

/// A case's tables on a fresh device and its schedule lowered there. The
/// tables at `checked` are left for the checked uploads at their ids.
struct Uploaded {
    plan: SchedulePlan,
    ctx: ProofContext,
    ids: Vec<TableId<F128>>,
    tables: Vec<DeviceTable<F128>>,
}

fn upload<R>(case: &Case<R>, schedule: &Schedule, checked: &[usize]) -> Uploaded {
    let mut shape = Shape::new(0, 1, Vec::new());
    let ids: Vec<_> = (case.contents.iter())
        .map(|values| shape.table::<F128>(values.len(), 0..=0).unwrap())
        .collect();
    let plan = SchedulePlan::new(&mut shape, schedule.clone()).unwrap();
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
    let tables = (ids.iter().zip(&case.contents).enumerate())
        .filter(|(k, _)| !checked.contains(k))
        .map(|(_, (&id, values))| DeviceTable::from_host(&ctx, id, values).unwrap())
        .collect();
    Uploaded {
        plan,
        ctx,
        ids,
        tables,
    }
}

/// Runs `producer` on the device per round, twice back to back, and asserts
/// each receipt equals the CPU core's host run.
fn assert_device_run<R: Reference>(
    case: Case<R>,
    schedule: &Schedule,
    uploaded: &Uploaded,
    producer: &impl Producer,
) {
    let start = EndState::capture(&tape()).unwrap();
    let values = values(schedule, case.claim);
    let prepared = uploaded.plan.prepare(&uploaded.ctx).unwrap();
    let mut cpu = case.cpu;
    let expected = run_host(schedule, &mut tape(), &mut values.clone(), &mut cpu).unwrap();
    for _ in 0..2 {
        let device = prepared.run(&start, &values, producer, TailMode::PerRound);
        assert_eq!(device.unwrap(), expected);
    }
}

/// The cycle tables of a [`cycle_case`] uploaded with `checked` at 7, 9 and 11.
fn cycle_tables<'a>(
    t: &'a [DeviceTable<F128>],
    trace: &'a RamTrace,
    initial: &'a RamInitial,
    ranges: &'a RamRanges,
) -> CycleTables<'a> {
    CycleTables {
        a: [&t[0], &t[1]],
        b: [&t[2], &t[3]],
        r_cycle: &t[4],
        eq: &t[5],
        scratch: &t[6],
        trace,
        inc: &t[7],
        initial,
        lift: &t[8],
        ranges,
        gamma: &t[9],
        table: &t[10],
        chunks: &t[11],
    }
}

// keep: (e) on the device, the output check matches RamOutputCore round by round and at its output, for edge, interior and full windows over several blocks
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_output_rounds_match_the_cpu_core() {
    for (bits, window) in [(1, 0..2), (5, 3..17), (7, 0..128), (16, 4093..40_000)] {
        let case = output_case(bits, window.clone(), bits as u64);
        let schedule = schedule(case.member, false);
        let plan = RamPlan::new(&schedule, case.member).unwrap();
        let uploaded = upload(&case, &schedule, &[]);
        let t = &uploaded.tables;
        let tables = OutputTables {
            a: [&t[0], &t[1]],
            b: [&t[2], &t[3]],
            tau: &t[4],
            eq: &t[5],
            scratch: &t[6],
            words: &t[7],
            io: &t[8],
            lift: &t[9],
            table: &t[10],
            window,
        };
        let producer = FoldedOutput::new(&plan, tables, case.windows.clone()).unwrap();
        assert_device_run(case, &schedule, &uploaded, &producer);
    }
}

// keep: (e) on the device, the cycle rounds match RamCore's after its address rounds, with protected ranges, within one chunk and across many chunks and blocks
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_cycle_rounds_match_the_cpu_core() {
    for (bits, log_t) in [(1, 1), (5, 4), (6, 13), (12, 18)] {
        let fixture = Fixture::new(bits, log_t, true, (bits * 31 + log_t) as u64);
        let case = cycle_case(&fixture);
        let schedule = schedule(case.member, false);
        let plan = RamPlan::new(&schedule, case.member).unwrap();
        let uploaded = upload(&case, &schedule, &[7, 9, 11]);
        let (ctx, ids) = (&uploaded.ctx, &uploaded.ids);
        let stores = &fixture.trace.stores;
        let trace = RamTrace::upload(ctx, ids[7], &fixture.addresses(), stores, bits, log_t);
        let initial = RamInitial::upload(ctx, ids[9], &fixture.initial, bits).unwrap();
        let ranges = RamRanges::upload(ctx, ids[11], &fixture.ranges, bits).unwrap();
        let trace = trace.unwrap();
        let tables = cycle_tables(&uploaded.tables, &trace, &initial, &ranges);
        let producer = FoldedCycle::new(&plan, tables, case.windows.clone()).unwrap();
        assert_device_run(case, &schedule, &uploaded, &producer);
    }
}

// keep: (e) on the device, a trace address past the point table traps and the run reports the failure instead of a receipt
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_cycle_rounds_trap_on_a_wide_address() {
    let (bits, log_t) = (3, 2);
    let fixture = Fixture::new(bits, log_t, true, 11);
    let case = cycle_case(&fixture);
    let schedule = schedule(case.member, false);
    let plan = RamPlan::new(&schedule, case.member).unwrap();
    let uploaded = upload(&case, &schedule, &[7, 9, 11]);
    let (ctx, ids) = (&uploaded.ctx, &uploaded.ids);
    let wide = DeviceTable::from_host(ctx, ids[7], &pack_words(&[0, 1 << bits, 2, 3])).unwrap();
    let trace = RamTrace::unchecked(wide.into_read_only(), bits, log_t);
    let initial = RamInitial::upload(ctx, ids[9], &fixture.initial, bits).unwrap();
    let ranges = RamRanges::upload(ctx, ids[11], &fixture.ranges, bits).unwrap();
    let tables = cycle_tables(&uploaded.tables, &trace, &initial, &ranges);
    let producer = FoldedCycle::new(&plan, tables, case.windows.clone()).unwrap();
    let start = EndState::capture(&tape()).unwrap();
    let prepared = uploaded.plan.prepare(&uploaded.ctx).unwrap();
    let run = prepared.run(
        &start,
        &values(&schedule, case.claim),
        &producer,
        TailMode::PerRound,
    );
    // A schedule refusal would be another variant: only the device reports
    // the trapped launch.
    assert!(
        matches!(
            &run,
            Err(ScheduleError::Gpu(GpuError::Device(fault))) if fault.code == LAUNCH_FAILURE
        ),
        "{run:?}"
    );
}

// keep: (e) on the device, the value rounds match ValEvaluationCore's RAM relation round by round and at [Ra, S, U], with and without a protection weight, over several blocks
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_value_rounds_match_the_cpu_core() {
    for (bits, log_t, protection) in [
        (1, 1, None),
        (3, 2, Some(field(9))),
        (6, 13, None),
        (12, 18, Some(field(3))),
    ] {
        let fixture = Fixture::new(bits, log_t, false, (bits * 17 + log_t) as u64);
        let case = value_case(&fixture, protection, log_t as u64);
        let schedule = schedule(case.member, false);
        let plan = RamPlan::new(&schedule, case.member).unwrap();
        let uploaded = upload(&case, &schedule, &[9]);
        let (ctx, ids) = (&uploaded.ctx, &uploaded.ids);
        let stores = &fixture.trace.stores;
        let trace = RamTrace::upload(ctx, ids[9], &fixture.addresses(), stores, bits, log_t);
        let trace = trace.unwrap();
        let t = &uploaded.tables;
        let tables = ValueTables {
            a: [&t[0], &t[1], &t[2]],
            b: [&t[3], &t[4], &t[5]],
            r_cycle: &t[6],
            suffix: &t[7],
            params: &t[8],
            trace: &trace,
            inc: &t[9],
            weights: &t[10],
            scratch: &t[11],
        };
        let producer = FoldedValue::new(&plan, tables, case.windows.clone()).unwrap();
        assert_device_run(case, &schedule, &uploaded, &producer);
    }
}
