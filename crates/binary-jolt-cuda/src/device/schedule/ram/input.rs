//! Host-checked RAM inputs. The cycle and value kernels weight each decoded
//! address by `eq(a_ram, address)` from a point table of `2^address_bits`
//! low and high entries, so every address they read must be below
//! `2^address_bits`. These types upload the packed trace, the initial words
//! and the protected ranges only after the host checks that bound and the
//! other preconditions of the CPU path, and seal the tables read-only so no
//! producer writes them. The kernels also check the bound and trap, so an
//! unchecked table faults the run instead of reading outside the point table.

use std::ops::Range;

use jolt_field::F128;
use rayon::prelude::*;
use thiserror::Error;

use super::cycle::STORE;
use super::output::pack_words;
use super::MAX_POINT_BITS;
use crate::device::ffi::bjg_ram_compact_initial;
use crate::device::{DeviceTable, GpuError, Handle, OpError, ProofContext, Status, TableId};

/// Why a RAM input was refused.
#[derive(Debug, Error)]
pub enum InputError {
    #[error("{0} address bits are outside 1..=32")]
    AddressBits(usize),
    #[error("{addresses} addresses and {stores} store flags for 2^{log_t} cycles")]
    Cycles {
        addresses: usize,
        stores: usize,
        log_t: usize,
    },
    #[error("address {address} at {index} is not below 2^{bits}")]
    Address {
        index: usize,
        address: u64,
        bits: usize,
    },
    #[error("initial address {address} at {index} does not exceed the previous {previous}")]
    InitialOrder {
        index: usize,
        previous: u64,
        address: u64,
    },
    #[error("protected range {index} ({start}..{end}) is empty, overlaps the previous range or ends past 2^{bits}")]
    Range {
        index: usize,
        start: u64,
        end: u64,
        bits: usize,
    },
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// `2^bits` for an address width a point launch takes.
fn bound(bits: usize) -> Result<u64, InputError> {
    (1..=MAX_POINT_BITS)
        .contains(&bits)
        .then(|| 1 << bits)
        .ok_or(InputError::AddressBits(bits))
}

/// Refuses the first address of `addresses` at or above `2^bits`.
fn wide(addresses: impl Iterator<Item = u64>, bits: usize) -> Result<(), InputError> {
    let bound = bound(bits)?;
    match addresses.enumerate().find(|&(_, address)| address >= bound) {
        Some((index, address)) => Err(InputError::Address {
            index,
            address,
            bits,
        }),
        None => Ok(()),
    }
}

/// Packs each cycle's word address, with [`STORE`] set at a store, two per
/// field, low first. Refuses anything but one address and one flag for each
/// of the `2^log_t` cycles, `log_t >= 1`, and an address of `address_bits`
/// or more bits.
pub fn pack_trace(
    addresses: &[u64],
    stores: &[bool],
    address_bits: usize,
    log_t: usize,
) -> Result<Vec<F128>, InputError> {
    let cycles = (u32::try_from(log_t).ok())
        .filter(|&bits| bits >= 1)
        .and_then(|bits| 1usize.checked_shl(bits));
    if cycles != Some(addresses.len()) || stores.len() != addresses.len() {
        return Err(InputError::Cycles {
            addresses: addresses.len(),
            stores: stores.len(),
            log_t,
        });
    }
    wide(addresses.iter().copied(), address_bits)?;
    let words: Vec<_> = (addresses.iter().zip(stores))
        .map(|(&address, &store)| address | if store { STORE } else { 0 })
        .collect();
    Ok(pack_words(&words))
}

/// Packs the initial `(address, word)` pairs one per field, address low.
/// Refuses addresses that are not strictly increasing or not below
/// `2^address_bits`, as the CPU path does.
pub fn pack_initial(initial: &[(u64, u64)], address_bits: usize) -> Result<Vec<F128>, InputError> {
    validate_initial(initial, address_bits)?;
    Ok(pack_pairs(initial.iter().copied()))
}

fn validate_initial(initial: &[(u64, u64)], address_bits: usize) -> Result<(), InputError> {
    wide(initial.iter().map(|&(address, _)| address), address_bits)?;
    if let Some(index) = (1..initial.len()).find(|&k| initial[k - 1].0 >= initial[k].0) {
        return Err(InputError::InitialOrder {
            index,
            previous: initial[index - 1].0,
            address: initial[index].0,
        });
    }
    Ok(())
}

/// Packs the protected word ranges `[start, end)` one per field, start low.
/// Refuses ranges that are empty, end past `2^address_bits`, or start before
/// the previous range ends, so the ranges are sorted and disjoint.
pub fn pack_ranges(ranges: &[Range<u64>], address_bits: usize) -> Result<Vec<F128>, InputError> {
    let bound = bound(address_bits)?;
    let mut previous = 0;
    for (index, range) in ranges.iter().enumerate() {
        if range.start < previous || range.start >= range.end || range.end > bound {
            return Err(InputError::Range {
                index,
                start: range.start,
                end: range.end,
                bits: address_bits,
            });
        }
        previous = range.end;
    }
    Ok(pack_pairs(
        ranges.iter().map(|range| (range.start, range.end)),
    ))
}

/// Packs pairs `(low, high)` one per field.
fn pack_pairs(pairs: impl IntoIterator<Item = (u64, u64)>) -> Vec<F128> {
    pairs.into_iter().map(pack_pair).collect()
}

fn pack_pair((low, high): (u64, u64)) -> F128 {
    F128::from_raw(u128::from(high) << 64 | u128::from(low))
}

/// A read-only upload of checked fields.
fn upload(
    ctx: &ProofContext,
    id: TableId<F128>,
    fields: &[F128],
) -> Result<DeviceTable<F128>, InputError> {
    Ok(DeviceTable::from_host(ctx, id, fields)?.into_read_only())
}

/// The packed trace of [`pack_trace`] on the device.
#[derive(Clone, Debug)]
pub struct RamTrace {
    table: DeviceTable<F128>,
    address_bits: usize,
    log_t: usize,
}

impl RamTrace {
    /// Seals the RAM indices and store flags decoded by trace expansion.
    pub(crate) fn from_expansion(
        table: DeviceTable<F128>,
        address_bits: usize,
        log_t: usize,
    ) -> Self {
        Self {
            table: table.into_read_only(),
            address_bits,
            log_t,
        }
    }

    /// Checks and packs the trace as [`pack_trace`] does, then uploads it to `id`.
    pub fn upload(
        ctx: &ProofContext,
        id: TableId<F128>,
        addresses: &[u64],
        stores: &[bool],
        address_bits: usize,
        log_t: usize,
    ) -> Result<Self, InputError> {
        let fields = pack_trace(addresses, stores, address_bits, log_t)?;
        Ok(Self {
            table: upload(ctx, id, &fields)?,
            address_bits,
            log_t,
        })
    }

    /// The sealed table, `2^log_t / 2` fields.
    pub fn table(&self) -> &DeviceTable<F128> {
        &self.table
    }

    /// The bound on every address: each is below `2^address_bits`.
    pub fn address_bits(&self) -> usize {
        self.address_bits
    }

    /// The cycle count is `2^log_t`.
    pub fn log_t(&self) -> usize {
        self.log_t
    }

    /// A trace whose contents nobody checked, to exercise the device's trap.
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn unchecked(table: DeviceTable<F128>, address_bits: usize, log_t: usize) -> Self {
        Self {
            table,
            address_bits,
            log_t,
        }
    }
}

#[derive(Clone, Copy)]
enum SnapshotWait {
    Idle,
    Unfenced,
    Serial(u64),
}

struct SnapshotGuard {
    ctx: ProofContext,
    rows: DeviceTable<[u64; 4]>,
    wait: SnapshotWait,
}

impl SnapshotGuard {
    fn new(ctx: ProofContext, rows: DeviceTable<[u64; 4]>) -> Self {
        Self {
            ctx,
            rows,
            wait: SnapshotWait::Idle,
        }
    }

    fn src(&self) -> *const u64 {
        self.rows.device().cast::<u64>()
    }

    fn arm_unfenced(&mut self) {
        self.wait = SnapshotWait::Unfenced;
    }

    fn record_serial(&mut self, serial: u64) {
        self.wait = SnapshotWait::Serial(serial);
    }
}

impl Drop for SnapshotGuard {
    fn drop(&mut self) {
        let synchronized = match self.wait {
            SnapshotWait::Idle => false,
            SnapshotWait::Unfenced => self.ctx.wait_compute(None),
            SnapshotWait::Serial(serial) => self.ctx.wait_compute(Some(serial)),
        };
        #[cfg(all(test, feature = "cuda"))]
        tests::observe_guard_drop(synchronized);
        #[cfg(not(all(test, feature = "cuda")))]
        let _ = synchronized;
    }
}

/// The initial words of [`pack_initial`] on the device.
pub struct RamInitial {
    // Declared first so any queued compaction reading the borrowed snapshot
    // drains before the snapshot lease and `table` are released on drop.
    _snapshot_guard: Option<SnapshotGuard>,
    table: DeviceTable<F128>,
    address_bits: usize,
}

impl RamInitial {
    /// Checks and packs the words as [`pack_initial`] does, then uploads them to `id`.
    pub fn upload(
        ctx: &ProofContext,
        id: TableId<F128>,
        initial: &[(u64, u64)],
        address_bits: usize,
    ) -> Result<Self, InputError> {
        let fields = pack_initial(initial, address_bits)?;
        Ok(Self {
            _snapshot_guard: None,
            table: upload(ctx, id, &fields)?,
            address_bits,
        })
    }

    /// Packs checked pairs directly into the pinned upload slots.
    pub(crate) fn stage(
        ctx: &ProofContext,
        id: TableId<F128>,
        initial: &[(u64, u64)],
        address_bits: usize,
    ) -> Result<Self, InputError> {
        validate_initial(initial, address_bits)?;
        let table = ctx.reserve(id, initial.len())?;
        if !initial.is_empty() {
            ctx.stage_with(
                &table,
                initial.len(),
                |first, slot: &mut [F128]| -> Result<(), InputError> {
                    let pairs = &initial[first..first + slot.len()];
                    slot.par_iter_mut()
                        .with_min_len(1 << 15)
                        .zip(pairs)
                        .for_each(|(dst, &pair)| *dst = pack_pair(pair));
                    Ok(())
                },
            )?;
        }
        Ok(Self {
            _snapshot_guard: None,
            table: table.into_read_only(),
            address_bits,
        })
    }

    /// Stream-compacts nonzero `(address, word)` pairs directly on the device
    /// from a resident incoming snapshot (`[u64; 4]` rows) into `id` in
    /// ascending address order, trapping if the nonzero count differs from
    /// `expected_len`.
    pub(crate) fn compact_from_snapshot(
        ctx: &ProofContext,
        id: TableId<F128>,
        address_bits: usize,
        snapshot_rows: DeviceTable<[u64; 4]>,
        expected_len: usize,
    ) -> Result<Self, InputError> {
        Self::compact_from_snapshot_with(
            ctx,
            id,
            address_bits,
            snapshot_rows,
            expected_len,
            |src, words, expected, dst, scratch, stream| {
                // SAFETY: `snapshot_rows` stays leased in `guard` until `ctx`'s
                // compute stream drains past this launch, `dst` holds `expected`
                // `F128`s, and `scratch` begins with `SCRATCH_PARTIALS * 16`
                // bytes (`>= 4096 * 8` bytes for block offsets).
                unsafe { bjg_ram_compact_initial(src, words, expected, dst, scratch, stream) }
            },
        )
    }

    fn compact_from_snapshot_with(
        ctx: &ProofContext,
        id: TableId<F128>,
        address_bits: usize,
        snapshot_rows: DeviceTable<[u64; 4]>,
        expected_len: usize,
        launch: impl FnOnce(*const u64, u64, u64, Handle, Handle, Handle) -> Status,
    ) -> Result<Self, InputError> {
        let limit = bound(address_bits)?;
        let word_count = (snapshot_rows.len() as u64)
            .checked_mul(4)
            .ok_or(InputError::Gpu(OpError::Address.into()))?;
        if !ctx.same_ordinal(&snapshot_rows.ctx)
            || word_count == 0
            || word_count > limit
            || (expected_len as u64) > word_count
        {
            return Err(InputError::Gpu(OpError::ForeignTable.into()));
        }
        let table = ctx.reserve(id, expected_len)?;
        if expected_len == 0 {
            return Ok(Self {
                _snapshot_guard: None,
                table: table.into_read_only(),
                address_bits,
            });
        }
        let scratch = ctx.scratch();
        let mut guard = SnapshotGuard::new(ctx.clone(), snapshot_rows);
        let src = guard.src();
        ctx.launch(
            "bjg_ram_compact_initial",
            std::iter::once(&table),
            |stream| {
                guard.arm_unfenced();
                launch(
                    src,
                    word_count,
                    expected_len as u64,
                    table.device_mut(),
                    scratch,
                    stream,
                )
            },
        )?;
        guard.record_serial(ctx.compute_tail());
        Ok(Self {
            _snapshot_guard: Some(guard),
            table: table.into_read_only(),
            address_bits,
        })
    }

    /// Reuses a validated read-only initial RAM table cached on this context.
    pub(crate) fn from_cached(table: DeviceTable<F128>, address_bits: usize) -> Self {
        Self {
            _snapshot_guard: None,
            table,
            address_bits,
        }
    }

    /// The sealed table, one field per word.
    pub fn table(&self) -> &DeviceTable<F128> {
        &self.table
    }

    /// The bound on every address: each is below `2^address_bits`.
    pub fn address_bits(&self) -> usize {
        self.address_bits
    }
}

/// The protected ranges of [`pack_ranges`] on the device.
pub struct RamRanges {
    table: DeviceTable<F128>,
    address_bits: usize,
}

impl RamRanges {
    /// Checks and packs the ranges as [`pack_ranges`] does, then uploads them to `id`.
    pub fn upload(
        ctx: &ProofContext,
        id: TableId<F128>,
        ranges: &[Range<u64>],
        address_bits: usize,
    ) -> Result<Self, InputError> {
        let fields = pack_ranges(ranges, address_bits)?;
        Ok(Self {
            table: upload(ctx, id, &fields)?,
            address_bits,
        })
    }

    /// The sealed table, one field per range.
    pub fn table(&self) -> &DeviceTable<F128> {
        &self.table
    }

    /// Every range ends at or below `2^address_bits`.
    pub fn address_bits(&self) -> usize {
        self.address_bits
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::error::Error;
    use std::rc::Rc;

    use jolt_field::F128;

    use super::{InputError, RamInitial};
    use crate::device::ffi::{bjg_ram_compact_initial, SUCCESS};
    use crate::device::{
        Device, DeviceTable, DeviceTelemetry, GpuError, OpError, ProofContext, Shape, TableId,
    };

    const FIXTURE_ROWS: usize = 4;

    type GuardObserver = Box<dyn FnOnce(bool)>;
    type DrainLog = Rc<Cell<Option<(bool, u64, bool)>>>;

    thread_local! {
        static ON_GUARD_DROP: RefCell<Option<GuardObserver>> = const { RefCell::new(None) };
    }

    pub(super) fn observe_guard_drop(synchronized: bool) {
        if let Some(observer) = ON_GUARD_DROP.with(|cell| cell.borrow_mut().take()) {
            observer(synchronized);
        }
    }

    struct GuardHook;

    impl Drop for GuardHook {
        fn drop(&mut self) {
            let _ = ON_GUARD_DROP.with(|cell| cell.borrow_mut().take());
        }
    }

    struct CompactFixture {
        snap_ctx: ProofContext,
        snap_id: TableId<[u64; 4]>,
        work_ctx: ProofContext,
        card_id: TableId<F128>,
    }

    type FixtureParts = (CompactFixture, DeviceTable<[u64; 4]>);

    fn compact_fixture() -> Result<FixtureParts, Box<dyn Error>> {
        let rows = vec![[1_u64, 0, 2, 0]; FIXTURE_ROWS];
        let mut snap_shape = Shape::new(8, 1, Vec::new());
        let snap_id = snap_shape.table::<[u64; 4]>(FIXTURE_ROWS, 0..=u32::MAX)?;
        let snap_ctx = Device::new(0, &snap_shape)?.begin()?;
        let snap_table = DeviceTable::from_host(&snap_ctx, snap_id, &rows)?.into_read_only();

        let mut work_shape = Shape::new(8, 1, Vec::new());
        let card_id = work_shape.table::<F128>(16, 0..=u32::MAX)?;
        let work_ctx = Device::new(0, &work_shape)?.begin()?;
        let fixture = CompactFixture {
            snap_ctx,
            snap_id,
            work_ctx,
            card_id,
        };
        Ok((fixture, snap_table))
    }

    fn watch_guard_drop(fixture: &CompactFixture) -> (GuardHook, DrainLog) {
        let waits_before = DeviceTelemetry::local_waits();
        let observed = Rc::new(Cell::new(None));
        let slot = Rc::clone(&observed);
        let snap_ctx = fixture.snap_ctx.clone();
        let snap_id = fixture.snap_id;
        let _ = ON_GUARD_DROP.with(|cell| {
            cell.borrow_mut().replace(Box::new(move |synchronized| {
                let waits_delta = DeviceTelemetry::local_waits() - waits_before;
                let still_leased = matches!(
                    snap_ctx.reserve(snap_id, FIXTURE_ROWS),
                    Err(GpuError::Op(OpError::Taken { .. }))
                );
                slot.set(Some((synchronized, waits_delta, still_leased)));
            }))
        });
        (GuardHook, observed)
    }

    fn assert_drained_before_release(fixture: &CompactFixture, observed: &DrainLog) {
        assert_eq!(observed.get(), Some((true, 1, true)));
        assert!(fixture
            .snap_ctx
            .reserve(fixture.snap_id, FIXTURE_ROWS)
            .is_ok());
        assert!(matches!(fixture.work_ctx.sync(), Err(GpuError::Device(_))));
    }

    // keep: (c) on-card snapshot compaction matches host-staged RamInitial bit-for-bit
    // across sparse, dense, and empty blocks.
    #[test]
    #[ignore = "requires CUDA"]
    fn ram_initial_compact_from_snapshot_matches_host_stage() -> Result<(), Box<dyn Error>> {
        let cases: [(usize, Vec<u64>); 3] = [
            (8, {
                let mut words = vec![0_u64; 100];
                words[0] = 0x1111_2222_3333_4444;
                words[37] = 1;
                words[99] = u64::MAX;
                words
            }),
            (16, {
                let mut words = vec![0_u64; 1 << 16];
                // Block 0: boundary words; blocks 1..3: zeros; block 4: dense; block 7: tail.
                words[0] = 0xdead_beef_0000_0001;
                words[8191] = 0x0000_0000_cafe_babe;
                for (i, slot) in words[4 * 8192..5 * 8192].iter_mut().enumerate() {
                    *slot = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                }
                words[6 * 8192 + 513] = 42;
                words[(1 << 16) - 1] = 0x8000_0000_0000_0000;
                words
            }),
            (14, (1_u64..=16_384).collect()),
        ];

        for (ram_bits, mut dense) in cases {
            let padded_rows = dense.len().div_ceil(4);
            dense.resize(padded_rows * 4, 0);
            let sparse: Vec<(u64, u64)> = dense
                .iter()
                .enumerate()
                .filter_map(|(addr, &word)| (word != 0).then_some((addr as u64, word)))
                .collect();
            let rows = dense.as_chunks::<4>().0.to_vec();

            let mut snap_shape = Shape::new(8, 1, Vec::new());
            let snap_id = snap_shape.table::<[u64; 4]>(rows.len(), 0..=u32::MAX)?;
            let snap_dev = Device::new(0, &snap_shape)?;
            let snap_ctx = snap_dev.begin()?;
            let snap_table = DeviceTable::from_host(&snap_ctx, snap_id, &rows)?.into_read_only();

            let mut work_shape = Shape::new(8, 1, Vec::new());
            let host_id = work_shape.table::<F128>(sparse.len().max(1), 0..=u32::MAX)?;
            let card_id = work_shape.table::<F128>(sparse.len().max(1), 0..=u32::MAX)?;
            let work_dev = Device::new(0, &work_shape)?;
            let work_ctx = work_dev.begin()?;

            let host_initial = RamInitial::stage(&work_ctx, host_id, &sparse, ram_bits)?;
            let card_initial = RamInitial::compact_from_snapshot(
                &work_ctx,
                card_id,
                ram_bits,
                snap_table.clone(),
                sparse.len(),
            )?;
            let host_fields = host_initial.table().to_host()?;
            let card_fields = card_initial.table().to_host()?;
            assert_eq!(card_fields, host_fields);
            drop((host_initial, card_initial, work_ctx, snap_table, snap_ctx));
        }
        Ok(())
    }

    // keep: (e) snapshot compaction traps on mismatched expected_len instead of
    // writing unchecked entries.
    #[test]
    #[ignore = "requires CUDA"]
    fn ram_initial_compact_traps_on_count_mismatch() -> Result<(), Box<dyn Error>> {
        let rows = vec![[1_u64, 0, 2, 0]; 4];
        let mut snap_shape = Shape::new(8, 1, Vec::new());
        let snap_id = snap_shape.table::<[u64; 4]>(rows.len(), 0..=u32::MAX)?;
        let snap_dev = Device::new(0, &snap_shape)?;
        let snap_ctx = snap_dev.begin()?;
        let snap_table = DeviceTable::from_host(&snap_ctx, snap_id, &rows)?.into_read_only();

        let mut work_shape = Shape::new(8, 1, Vec::new());
        let card_id = work_shape.table::<F128>(16, 0..=u32::MAX)?;
        let work_dev = Device::new(0, &work_shape)?;
        let work_ctx = work_dev.begin()?;
        let wrong = RamInitial::compact_from_snapshot(&work_ctx, card_id, 8, snap_table, 7)?;
        let sync_err = work_ctx.sync();
        assert!(matches!(sync_err, Err(GpuError::Device(_))));
        drop(wrong);
        Ok(())
    }

    // keep: (b) partial compaction launch failure drains compute before releasing snapshot.
    #[test]
    #[ignore = "requires CUDA"]
    fn ram_initial_compact_drains_on_partial_launch_failure() -> Result<(), Box<dyn Error>> {
        let (fixture, snap_table) = compact_fixture()?;
        let (_hook, observed) = watch_guard_drop(&fixture);
        let result = RamInitial::compact_from_snapshot_with(
            &fixture.work_ctx,
            fixture.card_id,
            8,
            snap_table,
            8,
            |src, words, expected, dst, scratch, stream| {
                // SAFETY: `src`, `dst`, and `scratch` come from `compact_from_snapshot_with`,
                // which keeps `snap_table` and `table` leased on `stream` until drop drains.
                let first =
                    unsafe { bjg_ram_compact_initial(src, words, expected, dst, scratch, stream) };
                if first != SUCCESS {
                    return first;
                }
                // SAFETY: null `src` and zero `word_count` return `cudaErrorInvalidValue`
                // before touching device memory, modeling a failed later pass.
                unsafe {
                    bjg_ram_compact_initial(std::ptr::null(), 0, expected, dst, scratch, stream)
                }
            },
        );
        assert!(matches!(result, Err(InputError::Gpu(GpuError::Device(_)))));
        assert_drained_before_release(&fixture, &observed);
        Ok(())
    }

    // keep: (b) dropping RamInitial with a latched fault drains compute before releasing
    // the borrowed snapshot.
    #[test]
    #[ignore = "requires CUDA"]
    fn ram_initial_compact_drains_on_drop_with_latched_fault() -> Result<(), Box<dyn Error>> {
        let (fixture, snap_table) = compact_fixture()?;
        let initial = RamInitial::compact_from_snapshot(
            &fixture.work_ctx,
            fixture.card_id,
            8,
            snap_table,
            8,
        )?;
        let empty = std::iter::empty();
        let fault = fixture.work_ctx.launch("forced_fault", empty, |stream| {
            // SAFETY: null pointers and zero count return `cudaErrorInvalidValue`
            // without touching device memory, latching a fault before drop.
            unsafe {
                bjg_ram_compact_initial(
                    std::ptr::null(),
                    0,
                    1,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    stream,
                )
            }
        });
        assert!(matches!(fault, Err(GpuError::Device(_))));
        let (_hook, observed) = watch_guard_drop(&fixture);
        drop(initial);
        assert_drained_before_release(&fixture, &observed);
        Ok(())
    }
}
