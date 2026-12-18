//! 21-word X event ingress matching the RAM replay's raw wide record layout and the 138 MiB
//! lease, prebound per-class count validation on device (zero host count fence,
//! zero separate X status return bytes), and compact word-major gather into
//! [`BigintPayloadLayout`] plus 48-byte port side data.

#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::mem::size_of;

use binary_jolt_isa::BigintOperation;
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::bitz::plan::IntegerClass;
use jolt_field::F128;

use super::{check_disjoint_device_ranges, ReplayError};
use crate::bitz::compact::BigintPayloadLayout;
use crate::device::budget::{WARM_CONTROL_CAP_BYTES, X_WARM_CONTROL_SHARE_BYTES};
#[cfg(feature = "cuda")]
use crate::device::ffi::{binary_jolt_x_ingress_launch, binary_jolt_x_pack_replay_launch, SUCCESS};
use crate::device::{DeviceTable, ProofContext};

pub const X_EVENT_WORDS: usize = 21;
pub const X_PORT_SIDE_WORDS: usize = 6;
pub const X_PORT_SIDE_BYTES: usize = X_PORT_SIDE_WORDS * size_of::<u64>();
pub const X_MAX_LOGICAL_WORDS: usize = 21;
pub const X_TILE: usize = 256;
pub const X_FAILURE_BIT: u32 = 1 << 12;

/// One 21-word raw X event matching the replay's `headers[4*u32] + old[8..12] + deltas[4]`
/// representation and the 21-word budget in `budget/mixed/declaration/records.rs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XEventRecord {
    pub words: [u64; X_EVENT_WORDS],
}

const _: () = assert!(size_of::<XEventRecord>() == 168);

impl XEventRecord {
    /// Encodes a 21-word raw X event from replay header fields (`cycle`, `class_ordinal`,
    /// `bases`), `deltas` (`C_old ^ C_new`), and pre-call `old` words
    /// (`[A(4), B(4), C_old(4)]` for MulMod or `[B(4), C_old(4)]` for InvMod).
    /// Sets the cycle pointer to `cycle`, so that it names the call itself.
    pub fn encode(
        cycle: u32,
        class_ordinal: u8,
        bases: [u32; 3],
        deltas: [u64; 4],
        old: &[u64],
    ) -> Result<Self, ReplayError> {
        let class = IntegerClass::bigint_arithmetic(usize::from(class_ordinal))
            .ok_or(ReplayError::LaunchGeometry)?;
        let expected_old = match class.flavour().operation() {
            BigintOperation::MulMod => 12,
            BigintOperation::InvMod => 8,
        };
        if cycle >= (1 << 26) || old.len() != expected_old {
            return Err(ReplayError::LaunchGeometry);
        }
        let mut words = [0u64; X_EVENT_WORDS];
        let header0 = cycle | (u32::from(class_ordinal) << 26);
        words[0] = u64::from(header0) | (u64::from(bases[0]) << 32);
        words[1] = u64::from(bases[1]) | (u64::from(bases[2]) << 32);
        words[2] = u64::from(cycle);
        words[3..7].copy_from_slice(&deltas);
        words[7..7 + old.len()].copy_from_slice(old);
        Ok(Self { words })
    }

    pub fn port_side(&self) -> [u64; X_PORT_SIDE_WORDS] {
        let base0 = (self.words[0] >> 32) as u32;
        let base1 = self.words[1] as u32;
        let base2 = (self.words[1] >> 32) as u32;
        [
            u64::from(base0) | (u64::from(base1) << 32),
            u64::from(base2),
            self.words[3],
            self.words[4],
            self.words[5],
            self.words[6],
        ]
    }
}

/// Checked device ABI matching `x_ingress::Launch` in `cuda/device/replay/x_ingress.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XIngressLaunch {
    pub events: u64,
    pub wide_slab: u64,
    pub port_side: u64,
    pub tile_counts: u64,
    pub failure_latch: u64,
    pub live: u64,
    pub events_words: u64,
    pub tile_count_words: u64,
    pub active_rows: u64,
    pub wide_bytes: u64,
    pub prebound_counts: [u32; BIGINT_CLASSES],
    pub class_logical_offset: [u32; BIGINT_CLASSES],
    pub class_pointer_offset: [u32; BIGINT_CLASSES],
    pub class_words: [u32; BIGINT_CLASSES],
    pub class_excess_mask: [u64; BIGINT_CLASSES],
    pub class_moduli: [[u64; 4]; BIGINT_CLASSES],
    pub class_is_inv: [u8; BIGINT_CLASSES],
    pub class_slack_shift: [u8; BIGINT_CLASSES],
    pub failure_bit: u32,
}

const _: () = {
    assert!(size_of::<XIngressLaunch>() == 664);
    assert!(size_of::<XIngressLaunch>() as u64 <= X_WARM_CONTROL_SHARE_BYTES);
    assert!(X_WARM_CONTROL_SHARE_BYTES <= WARM_CONTROL_CAP_BYTES);
};

/// One RAM replay `FamilyHistory::Bigint` stream descriptor matching `x_ingress::ReplayBigintStream`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayBigintStream {
    pub headers: u64,
    pub old_words: u64,
    pub deltas: u64,
    pub offset: u64,
    pub count: u32,
    pub cls: u32,
    pub old_stride: u32,
    pub pad: u32,
}

/// Checked device ABI matching `x_ingress::PackReplayArgs` in `cuda/device/replay/x_ingress.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackReplayArgs {
    pub streams: [ReplayBigintStream; BIGINT_CLASSES],
    pub events: u64,
    pub events_words: u64,
    pub active_rows: u64,
    pub failure_latch: u64,
    pub stream_count: u32,
    pub failure_bit: u32,
}

const _: () = {
    assert!(size_of::<ReplayBigintStream>() == 48);
    assert!(size_of::<PackReplayArgs>() == 520);
};

/// Checked X event ingress plan backed by [`BigintPayloadLayout`]. All derived
/// fields are private so validated sizes cannot be tampered with after planning.
#[derive(Clone, Debug)]
pub struct XIngressPlan {
    trace_rows: u64,
    active_rows: u64,
    live: u64,
    counts: [u32; BIGINT_CLASSES],
    wide_bytes: usize,
    port_side_bytes: usize,
    tile_count_words: usize,
    logical_offsets: [u32; BIGINT_CLASSES],
    pointer_offsets: [u32; BIGINT_CLASSES],
    class_words: [u32; BIGINT_CLASSES],
    excess_masks: [u64; BIGINT_CLASSES],
    class_moduli: [[u64; 4]; BIGINT_CLASSES],
    class_is_inv: [u8; BIGINT_CLASSES],
    class_slack_shift: [u8; BIGINT_CLASSES],
}

impl XIngressPlan {
    pub const fn trace_rows(&self) -> u64 {
        self.trace_rows
    }

    pub const fn active_rows(&self) -> u64 {
        self.active_rows
    }

    pub const fn counts(&self) -> &[u32; BIGINT_CLASSES] {
        &self.counts
    }

    pub const fn wide_bytes(&self) -> usize {
        self.wide_bytes
    }

    pub const fn tile_count_words(&self) -> usize {
        self.tile_count_words
    }

    pub const fn live(&self) -> u64 {
        self.live
    }

    pub const fn port_side_bytes(&self) -> usize {
        self.port_side_bytes
    }

    /// Separate X status return bytes are strictly zero; failures latch into the
    /// shared proof failure word.
    pub const STATUS_RETURN_BYTES: usize = 0;

    pub fn new(trace_rows: u64, counts: BigintCounts) -> Result<Self, ReplayError> {
        Self::for_cut(trace_rows, trace_rows, counts)
    }

    pub fn for_cut(
        trace_rows: u64,
        active_rows: u64,
        counts: BigintCounts,
    ) -> Result<Self, ReplayError> {
        if !trace_rows.is_power_of_two() || trace_rows > (1 << 26) || active_rows > trace_rows {
            return Err(ReplayError::LaunchGeometry);
        }
        let layout = BigintPayloadLayout::new(&counts).map_err(|_| ReplayError::LaunchGeometry)?;
        let mut narrow = [0u32; BIGINT_CLASSES];
        let mut logical_offsets = [0u32; BIGINT_CLASSES];
        let mut pointer_offsets = [0u32; BIGINT_CLASSES];
        let mut class_words = [0u32; BIGINT_CLASSES];
        let mut excess_masks = [0u64; BIGINT_CLASSES];
        let mut class_moduli = [[0u64; 4]; BIGINT_CLASSES];
        let mut class_is_inv = [0u8; BIGINT_CLASSES];
        let mut class_slack_shift = [0u8; BIGINT_CLASSES];
        let mut live = 0u64;
        for (ordinal, &count) in counts.iter().enumerate() {
            let class =
                IntegerClass::bigint_arithmetic(ordinal).ok_or(ReplayError::LaunchGeometry)?;
            let bits = class.logical_bits();
            let words = bits.div_ceil(u64::BITS);
            if words == 0 || words as usize > X_MAX_LOGICAL_WORDS {
                return Err(ReplayError::LaunchGeometry);
            }
            class_words[ordinal] = words;
            let rem = bits % u64::BITS;
            excess_masks[ordinal] = if rem == 0 { 0 } else { !((1u64 << rem) - 1) };
            class_moduli[ordinal] = class.flavour().modulus();
            class_is_inv[ordinal] =
                u8::from(class.flavour().operation() == BigintOperation::InvMod);
            // `BigintClass::views` places `[ports..., Slack, Quotient]`.
            let views = class.views();
            let slack_bits = views
                .len()
                .checked_sub(2)
                .and_then(|idx| views.get(idx))
                .map(|v| v.width)
                .ok_or(ReplayError::LaunchGeometry)?;
            class_slack_shift[ordinal] = u8::try_from(256u32.saturating_sub(slack_bits))
                .map_err(|_| ReplayError::LaunchGeometry)?;
            narrow[ordinal] = u32::try_from(count).map_err(|_| ReplayError::LaunchGeometry)?;
            live = live.checked_add(count).ok_or(ReplayError::LaunchGeometry)?;
            if let Some((logical, pointers, span_words, _)) = layout.span_info(ordinal) {
                if span_words != words as usize {
                    return Err(ReplayError::LaunchGeometry);
                }
                logical_offsets[ordinal] =
                    u32::try_from(logical).map_err(|_| ReplayError::LaunchGeometry)?;
                pointer_offsets[ordinal] =
                    u32::try_from(pointers).map_err(|_| ReplayError::LaunchGeometry)?;
            }
        }
        if live > active_rows {
            return Err(ReplayError::LaunchGeometry);
        }
        let port_side_bytes = usize::try_from(live)
            .ok()
            .and_then(|n| n.checked_mul(X_PORT_SIDE_BYTES))
            .ok_or(ReplayError::LaunchGeometry)?;
        let tile_count_words = Self::required_tile_words(live)?;
        Ok(Self {
            trace_rows,
            active_rows,
            live,
            counts: narrow,
            wide_bytes: layout.bytes(),
            port_side_bytes,
            tile_count_words,
            logical_offsets,
            pointer_offsets,
            class_words,
            excess_masks,
            class_moduli,
            class_is_inv,
            class_slack_shift,
        })
    }

    pub const fn warm_control_bytes(&self) -> u64 {
        size_of::<XIngressLaunch>() as u64
    }

    /// Required `u32` scratch entries in `tile_counts` for `actual_live` events
    /// (aligning host scratch sizing with CUDA's `ceil(actual_live / 256) * 10`
    /// writes, even when `actual_live > self.live`).
    pub fn required_tile_words(actual_live: u64) -> Result<usize, ReplayError> {
        let tiles = usize::try_from(actual_live.div_ceil(X_TILE as u64))
            .map_err(|_| ReplayError::LaunchGeometry)?;
        tiles
            .checked_mul(BIGINT_CLASSES)
            .ok_or(ReplayError::LaunchGeometry)
    }

    /// Builds a device launch passing the **actual** device event count
    /// `actual_live` and validated `events_words` / `tile_count_words` extents
    /// so count and bounds mismatches latch [`X_FAILURE_BIT`] directly on device.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the flat XIngressLaunch pointer and extent table"
    )]
    pub fn build_launch(
        &self,
        actual_live: u64,
        events_addr: u64,
        events_words: u64,
        wide_slab_addr: u64,
        port_side_addr: u64,
        tile_counts_addr: u64,
        tile_count_words: u64,
        failure_latch_addr: u64,
    ) -> Result<XIngressLaunch, ReplayError> {
        if self.warm_control_bytes() > X_WARM_CONTROL_SHARE_BYTES || failure_latch_addr == 0 {
            return Err(ReplayError::LaunchGeometry);
        }
        let needed_events = actual_live
            .checked_mul(X_EVENT_WORDS as u64)
            .ok_or(ReplayError::LaunchGeometry)?;
        let needed_tiles = Self::required_tile_words(actual_live)? as u64;
        if events_words < needed_events
            || tile_count_words < needed_tiles
            || (actual_live != 0 && (events_addr == 0 || tile_counts_addr == 0))
        {
            return Err(ReplayError::LaunchGeometry);
        }
        Ok(XIngressLaunch {
            events: events_addr,
            wide_slab: wide_slab_addr,
            port_side: port_side_addr,
            tile_counts: tile_counts_addr,
            failure_latch: failure_latch_addr,
            live: actual_live,
            events_words,
            tile_count_words,
            active_rows: self.active_rows,
            wide_bytes: self.wide_bytes as u64,
            prebound_counts: self.counts,
            class_logical_offset: self.logical_offsets,
            class_pointer_offset: self.pointer_offsets,
            class_words: self.class_words,
            class_excess_mask: self.excess_masks,
            class_moduli: self.class_moduli,
            class_is_inv: self.class_is_inv,
            class_slack_shift: self.class_slack_shift,
            failure_bit: X_FAILURE_BIT,
        })
    }

    /// Runs the host-model C++ ingress from `cuda/device/replay/x_ingress.cuh`
    /// under the telemetry span `cuda.x.ingress` with zero separate status bytes.
    #[cfg(feature = "test-utils")]
    pub fn run_host(&self, events: &[XEventRecord]) -> Result<XIngressOutput, ReplayError> {
        unsafe extern "C" {
            fn binary_jolt_x_ingress_host(args: *const XIngressLaunch);
        }
        let _span = tracing::info_span!("cuda.x.ingress").entered();
        let actual_live = events.len() as u64;
        let needed_tiles = Self::required_tile_words(actual_live)?;
        let mut wide_slab = vec![0u8; self.wide_bytes.max(1)];
        let mut port_side = vec![0u64; (events.len() * X_PORT_SIDE_WORDS).max(1)];
        let mut tile_counts = vec![0u32; needed_tiles.max(1)];
        let mut failure_latch = 0u32;
        let launch = self.build_launch(
            actual_live,
            events.as_ptr() as u64,
            actual_live * X_EVENT_WORDS as u64,
            wide_slab.as_mut_ptr() as u64,
            port_side.as_mut_ptr() as u64,
            tile_counts.as_mut_ptr() as u64,
            tile_counts.len() as u64,
            (&raw mut failure_latch) as u64,
        )?;
        // SAFETY: all slices outlive the synchronous host-model call.
        unsafe { binary_jolt_x_ingress_host(&raw const launch) };
        if failure_latch != 0 {
            return Err(ReplayError::KernelFlags {
                flags: failure_latch,
            });
        }
        wide_slab.truncate(self.wide_bytes);
        port_side.truncate(events.len() * X_PORT_SIDE_WORDS);
        Ok(XIngressOutput {
            wide_slab,
            port_side,
        })
    }

    /// Packs replay `FamilyHistory::Bigint` streams into canonical 21-word X
    /// events on host using the C++ reference model, enforcing `cycle < active_rows`
    /// and validating every borrowed slice extent before crossing FFI.
    #[cfg(feature = "test-utils")]
    pub fn pack_replay_host(
        &self,
        streams: &[HostReplayBigintStream<'_>],
    ) -> Result<Vec<XEventRecord>, ReplayError> {
        unsafe extern "C" {
            fn binary_jolt_x_pack_replay_host(args: *const PackReplayArgs);
        }
        if streams.len() > BIGINT_CLASSES {
            return Err(ReplayError::LaunchGeometry);
        }
        let mut raw_streams = [ReplayBigintStream::default(); BIGINT_CLASSES];
        let mut total = 0usize;
        for (slot, s) in streams.iter().enumerate() {
            if s.cls as usize >= BIGINT_CLASSES
                || !matches!(s.old_stride, 8 | 12)
                || s.headers.len() % 4 != 0
            {
                return Err(ReplayError::LaunchGeometry);
            }
            let count = s.headers.len() / 4;
            let expected_deltas = count.checked_mul(4).ok_or(ReplayError::LaunchGeometry)?;
            let expected_old = count
                .checked_mul(s.old_stride as usize)
                .ok_or(ReplayError::LaunchGeometry)?;
            if s.deltas.len() != expected_deltas || s.old_words.len() != expected_old {
                return Err(ReplayError::LaunchGeometry);
            }
            let count_u32 = u32::try_from(count).map_err(|_| ReplayError::LaunchGeometry)?;
            let offset_u64 = u64::try_from(total).map_err(|_| ReplayError::LaunchGeometry)?;
            raw_streams[slot] = ReplayBigintStream {
                headers: s.headers.as_ptr() as u64,
                old_words: s.old_words.as_ptr() as u64,
                deltas: s.deltas.as_ptr() as u64,
                offset: offset_u64,
                count: count_u32,
                cls: s.cls,
                old_stride: s.old_stride,
                pad: 0,
            };
            total = total
                .checked_add(count)
                .ok_or(ReplayError::LaunchGeometry)?;
        }
        let total_words = total
            .checked_mul(X_EVENT_WORDS)
            .ok_or(ReplayError::LaunchGeometry)?;
        let mut events = vec![XEventRecord::default(); total.max(1)];
        let mut failure_latch = 0u32;
        let args = PackReplayArgs {
            streams: raw_streams,
            events: events.as_mut_ptr() as u64,
            events_words: total_words as u64,
            active_rows: self.active_rows,
            failure_latch: (&raw mut failure_latch) as u64,
            stream_count: streams.len() as u32,
            failure_bit: X_FAILURE_BIT,
        };
        // SAFETY: every `raw_streams` pointer was derived from a borrowed slice
        // whose exact element count (`4*count`, `old_stride*count`, `4*count`)
        // was validated above, and `events` holds at least `total` records.
        unsafe { binary_jolt_x_pack_replay_host(&raw const args) };
        if failure_latch != 0 {
            return Err(ReplayError::KernelFlags {
                flags: failure_latch,
            });
        }
        events.truncate(total);
        Ok(events)
    }

    /// Packs replayed device-resident Bigint port views into `wide_slab` (`DeviceTable<F128>`)
    /// strictly on device (`pack_replay` -> `x_ingress`) with zero host witness upload.
    /// Enforces disjoint device ranges across all inputs and outputs and checks the
    /// shared `fault` latch before returning.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident device input/scratch/output tables for pack_replay + x_ingress"
    )]
    pub fn launch_on_device(
        &self,
        ctx: &ProofContext,
        streams_in: &[DeviceBigintStream<'_>],
        events: &DeviceTable<u64>,
        wide_slab: &DeviceTable<F128>,
        port_side: &DeviceTable<u64>,
        tile_counts: &DeviceTable<u32>,
        fault: &DeviceTable<F128>,
    ) -> Result<(), ReplayError> {
        if streams_in.len() > BIGINT_CLASSES {
            return Err(ReplayError::LaunchGeometry);
        }
        let mut streams = [ReplayBigintStream::default(); BIGINT_CLASSES];
        let mut actual_live = 0u64;
        let mut seen_counts = [0u32; BIGINT_CLASSES];
        let mut readonly_ranges = Vec::with_capacity(streams_in.len() * 3);
        for (slot, s) in streams_in.iter().enumerate() {
            if s.cls as usize >= BIGINT_CLASSES
                || !matches!(s.old_stride, 8 | 12)
                || !s.headers.len().is_multiple_of(4)
            {
                return Err(ReplayError::LaunchGeometry);
            }
            let count = s.headers.len() / 4;
            let expected_deltas = count.checked_mul(4).ok_or(ReplayError::LaunchGeometry)?;
            let expected_old = count
                .checked_mul(s.old_stride as usize)
                .ok_or(ReplayError::LaunchGeometry)?;
            if s.deltas.len() != expected_deltas || s.old_words.len() != expected_old {
                return Err(ReplayError::LaunchGeometry);
            }
            let count_u32 = u32::try_from(count).map_err(|_| ReplayError::LaunchGeometry)?;
            seen_counts[s.cls as usize] = seen_counts[s.cls as usize]
                .checked_add(count_u32)
                .ok_or(ReplayError::LaunchGeometry)?;
            streams[slot] = ReplayBigintStream {
                headers: s.headers.device().addr() as u64,
                old_words: s.old_words.device().addr() as u64,
                deltas: s.deltas.device().addr() as u64,
                offset: actual_live,
                count: count_u32,
                cls: s.cls,
                old_stride: s.old_stride,
                pad: 0,
            };
            readonly_ranges.push((
                s.headers.device().addr() as u64,
                s.headers.len().saturating_mul(size_of::<u32>()),
                &s.headers.ctx,
            ));
            readonly_ranges.push((
                s.old_words.device().addr() as u64,
                s.old_words.len().saturating_mul(size_of::<u64>()),
                &s.old_words.ctx,
            ));
            readonly_ranges.push((
                s.deltas.device().addr() as u64,
                s.deltas.len().saturating_mul(size_of::<u64>()),
                &s.deltas.ctx,
            ));
            actual_live = actual_live
                .checked_add(u64::from(count_u32))
                .ok_or(ReplayError::LaunchGeometry)?;
        }
        if seen_counts != self.counts || actual_live != self.live {
            return Err(ReplayError::LaunchGeometry);
        }
        let needed_events = actual_live
            .checked_mul(X_EVENT_WORDS as u64)
            .ok_or(ReplayError::LaunchGeometry)?;
        let needed_tiles = Self::required_tile_words(actual_live)?;
        let needed_ports = usize::try_from(actual_live)
            .ok()
            .and_then(|n| n.checked_mul(X_PORT_SIDE_WORDS))
            .ok_or(ReplayError::LaunchGeometry)?;
        if (events.len() as u64) < needed_events
            || wide_slab.len().saturating_mul(size_of::<F128>()) < self.wide_bytes
            || port_side.len() < needed_ports
            || tile_counts.len() < needed_tiles
            || fault.is_empty()
        {
            return Err(ReplayError::LaunchGeometry);
        }
        check_disjoint_device_ranges(
            ctx,
            &readonly_ranges,
            &[
                (
                    events.device_mut().addr() as u64,
                    events.len().saturating_mul(size_of::<u64>()),
                    events.is_read_only(),
                    &events.ctx,
                ),
                (
                    wide_slab.device_mut().addr() as u64,
                    wide_slab.len().saturating_mul(size_of::<F128>()),
                    wide_slab.is_read_only(),
                    &wide_slab.ctx,
                ),
                (
                    port_side.device_mut().addr() as u64,
                    port_side.len().saturating_mul(size_of::<u64>()),
                    port_side.is_read_only(),
                    &port_side.ctx,
                ),
                (
                    tile_counts.device_mut().addr() as u64,
                    tile_counts.len().saturating_mul(size_of::<u32>()),
                    tile_counts.is_read_only(),
                    &tile_counts.ctx,
                ),
                (
                    fault.device_mut().addr() as u64,
                    fault.len().saturating_mul(size_of::<F128>()),
                    fault.is_read_only(),
                    &fault.ctx,
                ),
            ],
        )?;
        ctx.zero_table(wide_slab)
            .map_err(|_| ReplayError::LaunchGeometry)?;
        let pack_args = PackReplayArgs {
            streams,
            events: events.device_mut().addr() as u64,
            events_words: events.len() as u64,
            active_rows: self.active_rows,
            failure_latch: fault.device_mut().addr() as u64,
            stream_count: streams_in.len() as u32,
            failure_bit: X_FAILURE_BIT,
        };
        let launch = self.build_launch(
            actual_live,
            events.device().addr() as u64,
            events.len() as u64,
            wide_slab.device_mut().addr() as u64,
            port_side.device_mut().addr() as u64,
            tile_counts.device_mut().addr() as u64,
            tile_counts.len() as u64,
            fault.device_mut().addr() as u64,
        )?;
        #[cfg(feature = "cuda")]
        {
            let mut tables = vec![
                events.ordered_fields(),
                wide_slab.ordered_fields(),
                port_side.ordered_fields(),
                tile_counts.ordered_fields(),
                fault.ordered_fields(),
            ];
            for s in streams_in {
                tables.push(s.headers.ordered_fields());
                tables.push(s.old_words.ordered_fields());
                tables.push(s.deltas.ordered_fields());
            }
            ctx.launch("cuda.x.ingress", tables.iter(), |stream| {
                // SAFETY: all input/scratch/output tables belong to `ctx`, are verified disjoint,
                // and are ordered on `stream` via `tables`.
                let code = unsafe {
                    binary_jolt_x_pack_replay_launch(
                        (&raw const pack_args).cast::<c_void>(),
                        stream,
                    )
                };
                if code != SUCCESS {
                    return code;
                }
                // SAFETY: `events` was populated on `stream` by `pack_replay_launch`.
                unsafe {
                    binary_jolt_x_ingress_launch((&raw const launch).cast::<c_void>(), stream)
                }
            })
            .map_err(|_| ReplayError::LaunchGeometry)?;
            let fault_host = fault.to_host().map_err(|_| ReplayError::LaunchGeometry)?;
            let fault_bits = fault_host[0].to_raw() as u32;
            if fault_bits != 0 {
                return Err(ReplayError::KernelFlags { flags: fault_bits });
            }
            Ok(())
        }
        #[cfg(all(not(feature = "cuda"), feature = "test-utils"))]
        {
            let _ = ctx;
            unsafe extern "C" {
                fn binary_jolt_x_pack_replay_host(args: *const PackReplayArgs);
                fn binary_jolt_x_ingress_host(args: *const XIngressLaunch);
            }
            // SAFETY: emulated arena tables back every verified-disjoint pointer in `pack_args` and `launch`.
            unsafe {
                binary_jolt_x_pack_replay_host(&raw const pack_args);
                binary_jolt_x_ingress_host(&raw const launch);
            }
            let fault_host = fault.to_host().map_err(|_| ReplayError::LaunchGeometry)?;
            let fault_bits = fault_host[0].to_raw() as u32;
            if fault_bits != 0 {
                return Err(ReplayError::KernelFlags { flags: fault_bits });
            }
            Ok(())
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "test-utils")))]
        {
            let _ = (ctx, pack_args, launch);
            Err(ReplayError::LaunchGeometry)
        }
    }
}

/// Borrowed device-resident Bigint stream passed to [`XIngressPlan::launch_on_device`].
#[derive(Clone, Copy)]
pub struct DeviceBigintStream<'a> {
    pub cls: u32,
    pub old_stride: u32,
    pub headers: &'a DeviceTable<u32>,
    pub old_words: &'a DeviceTable<u64>,
    pub deltas: &'a DeviceTable<u64>,
}

/// Borrowed host replay Bigint stream passed to [`XIngressPlan::pack_replay_host`].
#[cfg(feature = "test-utils")]
#[derive(Clone, Copy, Debug)]
pub struct HostReplayBigintStream<'a> {
    pub cls: u32,
    pub old_stride: u32,
    pub headers: &'a [u32],
    pub old_words: &'a [u64],
    pub deltas: &'a [u64],
}

/// Compact word-major wide slab and 48-byte port side data produced by X ingress.
#[cfg(feature = "test-utils")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XIngressOutput {
    pub wide_slab: Vec<u8>,
    pub port_side: Vec<u64>,
}
