#[cfg(not(feature = "cuda"))]
use super::WhirReadbackOracle;
use super::{lock, GpuError, OpError, Placement, RegionLease, Submission, Transfer};
#[cfg(not(feature = "cuda"))]
use std::error::Error;
use std::sync::{Arc, Mutex};

#[cfg(not(feature = "cuda"))]
use crate::device::whir::AuxiliaryWhir;
#[cfg(not(feature = "cuda"))]
use crate::device::Device;

// keep: (a) clones share one lease and only its final drop returns the region
#[test]
fn cloned_region_releases_once() -> Result<(), OpError> {
    let state = Arc::new(Mutex::new(Submission::new(1)));
    let placement = Placement {
        offset: 0,
        len: 16,
        shares: Vec::new(),
        adoption: None,
    };
    let reserve = || RegionLease::claim(&state, &mut lock(&state), 0, &placement, 256);
    let first = reserve()?;
    let second = first.clone();
    let third = second.clone();
    assert_eq!(first.address(), third.address());
    drop(first);
    drop(second);
    assert!(matches!(reserve(), Err(OpError::Taken { index: 0 })));
    drop(third);
    let reused = reserve()?;
    assert!(matches!(reserve(), Err(OpError::Taken { index: 0 })));
    drop(reused);
    assert!(reserve().is_ok());
    Ok(())
}

// keep: (c) consumers wait for their own pending DMA generation across aliases
#[test]
fn copy_wait_selects_only_relevant_transfers() {
    let mut state = Submission::new(3);
    let tables = [vec![2], Vec::new(), vec![0]].map(|shares| Placement {
        offset: 0,
        len: 16,
        shares,
        adoption: None,
    });
    state.uses[0].copy = Some(Transfer { serial: 1, slot: 0 });
    state.uses[1].copy = Some(Transfer { serial: 2, slot: 1 });
    assert_eq!(
        state
            .copy_dependency([0].into_iter(), &tables)
            .map(|copy| copy.slot),
        Some(0)
    );
    assert_eq!(
        state
            .copy_dependency([2].into_iter(), &tables)
            .map(|copy| copy.slot),
        Some(0)
    );
    assert_eq!(
        state
            .copy_dependency([0, 1].into_iter(), &tables)
            .map(|copy| copy.slot),
        Some(1)
    );
    state.compute_waited_copy = 1;
    assert!(state.copy_dependency([2].into_iter(), &tables).is_none());
    state.copy_complete = 2;
    assert!(state.copy_dependency([1].into_iter(), &tables).is_none());
}

// keep: (b) standalone continuation slots have a schedule but no named codeword region.
#[cfg(not(feature = "cuda"))]
#[test]
fn standalone_whir_stages_commands_on_compute() -> Result<(), Box<dyn Error>> {
    use crate::device::schedule::{Command, SchedulePlan};
    use crate::device::Shape;
    use binary_jolt_transcript::schedule::Schedule;

    let mut shape = Shape::new(10, 1, Vec::new());
    shape.continuation_snapshots(14, 3)?;
    let ctx = Device::emulated(&shape)?.begin()?;
    let storage = ctx.device().plan.whir_schedule.ok_or("no schedule")?;
    let schedule = Schedule::builder(0, 0, 0)
        .build(None)
        .map_err(|_| "empty schedule")?;
    let plan = SchedulePlan::with_storage(storage, schedule)?;
    let _prepared = plan.prepare(&ctx)?;
    assert_eq!(lock(&ctx.inner.state).whir_staged, size_of::<Command>());
    ctx.sync_whir_compute()?;
    assert_eq!(lock(&ctx.inner.state).whir_staged, 0);
    Ok(())
}

// keep: (b) query downloads enqueue without a fence and retain their pinned
// ranges across unrelated fences until the reply is released
#[cfg(not(feature = "cuda"))]
#[test]
fn deferred_whir_ranges_outlive_compute_fences() -> Result<(), Box<dyn Error>> {
    use binary_jolt_pcs::backend::CheckedCommitShape;
    use binary_jolt_verifier::commitment::BitsGeometry;
    use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};

    use crate::device::Shape;

    let mut shape = Shape::new(7, 1, Vec::new());
    shape.commit(&CheckedCommitShape::trace(
        BitsGeometry { log_rows: 7 },
        ParameterSet::trace(1)?,
        TraceOpening::Public,
    )?)?;
    let ctx = Device::emulated(&shape)?.begin()?;
    ctx.whir_upload(0, &[42])?;
    let trace = WhirReadbackOracle::Trace;
    let first = ctx.defer_whir_download(trace, [(0, 8), (64, 4)])?;
    assert_eq!(lock(&ctx.inner.state).whir_staged, size_of::<u64>());
    ctx.sync()?;
    let second = ctx.defer_whir_download(trace, [(0, 8), (64, 4)])?;
    assert_eq!(second.range.end, 24 * size_of::<u64>());
    drop(first);
    ctx.sync()?;
    assert_eq!(
        lock(&ctx.inner.state).whir_readbacks[trace as usize].used,
        second.range.end
    );
    drop(second);
    ctx.sync()?;
    assert_eq!(
        lock(&ctx.inner.state).whir_readbacks[trace as usize].used,
        0
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn whir_readback_device() -> Result<(Device, AuxiliaryWhir), Box<dyn Error>> {
    use binary_jolt_pcs::backend::CheckedCommitShape;
    use binary_jolt_verifier::bitz::auxiliary::AuxSource;
    use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};
    use binary_jolt_verifier::commitment::BitsGeometry;
    use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};

    use crate::device::{fits, whir, Shape};

    let levels = Levels::checked(15, &[8, 8], &BitzVersion::DEFAULT)?;
    let root = AuxRoot::at_rate(&levels, 8)?.ok_or("missing auxiliary root")?;
    let source = AuxSource::new(&levels, Some(&root))?.ok_or("missing auxiliary source")?;
    assert_eq!(source.geometry().log_rows, 6);
    let aux_bytes = whir::auxiliary_shape(&source)?
        .query_capacity()
        .output_bytes()?;
    assert_eq!(aux_bytes, 512 << 10);

    let mut shape = Shape::new(12, 1, Vec::new());
    shape.commit(&CheckedCommitShape::trace(
        BitsGeometry { log_rows: 12 },
        ParameterSet::trace(1)?,
        TraceOpening::Public,
    )?)?;
    let trace_bytes = fits(&shape)?.whir_readback_bytes();
    let auxiliary = shape.auxiliary_whir(&source)?;
    let device = Device::emulated(&shape)?;
    assert_eq!(
        device.plan().whir_readback_bytes(),
        trace_bytes + usize::try_from(aux_bytes)?
    );
    Ok((device, auxiliary))
}

// keep: (b) a T12 session admits a rate-8 64-row auxiliary reply and rejects excess without a fence
#[cfg(not(feature = "cuda"))]
#[test]
fn whir_readback_bound_includes_auxiliary() -> Result<(), Box<dyn Error>> {
    let (device, _) = whir_readback_device()?;
    let oracle = WhirReadbackOracle::Auxiliary;
    let capacity = device.plan().whir_readback_range(oracle).len();
    let ctx = device.begin()?;
    let word = size_of::<u64>();
    ctx.whir_upload(0, &[42])?;
    let full = ctx.defer_whir_download(oracle, [(0, capacity / word), (0, 0)])?;
    let refusal = Err(GpuError::Op(OpError::WhirReadbackCapacity {
        needed: capacity + word,
        capacity,
    }));
    assert_eq!(
        ctx.defer_whir_download(oracle, [(0, 1), (0, 0)])
            .map(|_| ()),
        refusal
    );
    assert_eq!(lock(&ctx.inner.state).whir_staged, word);
    drop(full);
    ctx.sync()?;
    assert_eq!(
        ctx.defer_whir_download(oracle, [(0, capacity / word + 1), (0, 0)])
            .map(|_| ()),
        refusal
    );
    Ok(())
}

// keep: (b) a second T12 auxiliary reply fits after the first opens with a live trace reply
#[cfg(not(feature = "cuda"))]
#[test]
fn interleaved_whir_readbacks_reuse_auxiliary_slot() -> Result<(), Box<dyn Error>> {
    let (device, auxiliary) = whir_readback_device()?;
    let ctx = device.begin()?;
    let aux = WhirReadbackOracle::Auxiliary;
    let trace = WhirReadbackOracle::Trace;
    let aux_words = (512 << 10) / size_of::<u64>();
    let trace_words = device.plan().whir_readback_range(trace).len() / size_of::<u64>();
    let first_rows = auxiliary.reserve(&ctx)?;
    let first = ctx.defer_whir_download(aux, [(0, aux_words), (0, 0)])?;
    let trace_read = ctx.defer_whir_download(trace, [(0, trace_words), (0, 0)])?;
    let aux_range = first.range.clone();
    assert_eq!(
        ctx.collect_whir_downloads(std::slice::from_ref(&first))?[0].len(),
        aux_words
    );
    drop(first);
    drop(first_rows);

    let _second_rows = auxiliary.reserve(&ctx)?;
    let second = ctx.defer_whir_download(aux, [(0, aux_words), (0, 0)])?;
    assert_eq!(second.range, aux_range);
    assert!(trace_read.range.end <= second.range.start);
    let replies = ctx.collect_whir_downloads(&[trace_read, second])?;
    assert_eq!(
        replies.iter().map(Vec::len).collect::<Vec<_>>(),
        [trace_words, aux_words]
    );
    Ok(())
}

// keep: (c) stage_table/stage_region order compute and copy with CUDA events without host sync, and destroy_graph defers until teardown
#[cfg(not(feature = "cuda"))]
#[test]
fn stage_bytes_orders_streams_with_events_and_defers_graph_teardown() -> Result<(), Box<dyn Error>>
{
    use crate::device::Shape;
    use jolt_field::F128;

    let mut shape = Shape::new(8, 1, Vec::new());
    let id = shape.table::<F128>(4, 0..=0)?;
    let device = Device::emulated(&shape)?;
    let ctx = device.begin()?;
    let table = ctx.reserve(id, 4)?;
    let words = [F128::from_raw(7); 4];

    ctx.launch("prior_compute", std::iter::once(&table), |_| 0)?;
    ctx.stage_table(&table, &words)?;
    {
        let state = lock(&ctx.inner.state);
        assert_eq!(state.copy_waited_compute, state.compute_tail);
        assert_eq!(state.compute_waited_copy, state.copy_tail);
        assert_eq!(state.copy_complete, 0);
        assert_eq!(state.uses[id.index].copy.map(|t| t.serial), Some(1));
    }

    ctx.launch("after_stage", std::iter::once(&table), |_| 0)?;
    ctx.stage_region(0, &[1, 2, 3, 4])?;
    {
        let state = lock(&ctx.inner.state);
        assert_eq!(state.copy_waited_compute, state.compute_tail);
        assert_eq!(state.compute_waited_copy, state.copy_tail);
        assert_eq!(state.copy_complete, 0);
    }

    ctx.sync()?;
    {
        let state = lock(&ctx.inner.state);
        assert_eq!(state.copy_complete, state.copy_tail);
    }

    ctx.destroy_graph(std::ptr::without_provenance_mut(0x1000));
    assert_eq!(lock(&ctx.inner.state).pending_graphs.len(), 1);
    drop((table, ctx));
    assert!(device.begin().is_ok());
    Ok(())
}

// keep: (b) retrying schedule prepare orders staged commands after a failed run's prefix kernel
#[cfg(not(feature = "cuda"))]
#[test]
fn schedule_retry_orders_staged_commands_after_failed_run() -> Result<(), Box<dyn Error>> {
    use binary_jolt_transcript::schedule::{
        Channel, EndState, Failure, FieldSource, Op, Schedule, ValueRange, Values,
    };
    use jolt_transcript::TAG_BYTES;

    use crate::device::schedule::{ScheduleError, SchedulePlan, TailMode};
    use crate::device::Shape;

    let mut builder = Schedule::builder(1, 0, 0);
    let label = Op::Label(&[0; TAG_BYTES]);
    for _ in 0..8_192 {
        builder.push(label).map_err(|_| "label")?;
    }
    let absorb = Op::Absorb {
        channel: Channel::Private,
        values: ValueRange { start: 0, len: 1 },
        source: FieldSource::Computed,
    };
    builder.push(absorb).map_err(|_| "absorb")?;
    let schedule = builder.build(None).map_err(|_| "schedule")?;
    let mut shape = Shape::new(23, 1, Vec::new());
    let plan = SchedulePlan::new(&mut shape, schedule)?;
    let device = Device::emulated(&shape)?;
    let ctx = device.begin()?;
    let prepared = plan.prepare(&ctx)?;
    let values = Values::new([None], Vec::new());
    assert!(matches!(
        prepared.run(&EndState::default(), &values, &(), TailMode::PerRound),
        Err(ScheduleError::Op {
            op_index: 8_192,
            kind: Failure::UnsetValue,
        })
    ));
    drop(prepared);

    let retry = plan.prepare(&ctx)?;
    {
        let state = lock(&ctx.inner.state);
        assert_eq!(state.compute_tail, 1);
        assert_eq!(state.copy_tail, 3);
        assert_eq!(state.copy_waited_compute, state.compute_tail);
    }
    drop((retry, ctx));
    assert!(device.begin().is_ok());
    Ok(())
}

// keep: (e) an unfenced async upload quarantines the device and both upload slots on teardown
#[cfg(not(feature = "cuda"))]
#[test]
fn unfenced_copy_quarantines_upload_slots_on_drop() -> Result<(), Box<dyn Error>> {
    use crate::device::Shape;

    let mut state = Submission::new(1);
    assert!(state.copy_drained());
    state.copy_tail = 1;
    assert!(!state.copy_drained());
    state.copy_complete = 1;
    assert!(state.copy_drained());
    state.copy_unfenced = true;
    assert!(!state.copy_drained());

    let shape = Shape::new(8, 1, Vec::new());
    let device = Device::emulated(&shape)?;
    let ctx = device.begin()?;
    ctx.stage_region(0, &[1, 2, 3, 4])?;
    lock(&ctx.inner.state).copy_unfenced = true;
    drop(ctx);
    assert!(matches!(device.begin(), Err(GpuError::Busy { .. })));
    Ok(())
}

// keep: (a) a real CUDA error becomes the proof's sticky sync error
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn cuda_fault_is_sticky() -> Result<(), GpuError> {
    use crate::device::ffi::cuda_set_device;
    use crate::device::{Device, Shape};
    let device = Device::new(0, &Shape::new(0, 1, Vec::new()))?;
    let ctx = device.begin()?;
    let result = ctx.selected(|_, state| {
        // SAFETY: CUDA reports an invalid ordinal as an error status.
        state.check("cudaSetDevice", unsafe { cuda_set_device(i32::MAX) })
    });
    assert!(matches!(result, Err(GpuError::Device(_))));
    assert_eq!(ctx.sync(), result);
    Ok(())
}
