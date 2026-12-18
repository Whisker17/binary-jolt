//! One-sheet arena reservations. The cut variants share offsets, never a
//! foreground lifetime. Worker and cache allocations span every variant.
use std::ops::Range;

use thiserror::Error;

use super::{
    declaration::{MixedPlan, T},
    graph::Control,
    DEVICE_BYTES,
};
use crate::device::budget::{
    check_rule49_fit, Refusal, Rule49Bounds, Rule49Fit, ARENA_RESERVE_BYTES,
};
use crate::device::plan::{align_up, ALIGN};

pub(crate) const MIB: u64 = 1 << 20;
const SLOT: u64 = 1_428_959_232;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Event {
    Setup,
    Replay,
    Scatter,
    Commit,
    Query,
    Forest,
    Register,
    Outer,
    Slots,
    Cycles,
    Address,
    Read,
    Value,
    Bytecode,
    Reduce,
    Open,
    Drain,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub(crate) enum Error {
    #[error("invalid range or reader interval for {0}")]
    Range(&'static str),
    #[error("{0} aliases live {1}")]
    Overlap(&'static str, &'static str),
    #[error("{owner} needs {bytes} bytes, capacity {capacity}")]
    Capacity {
        owner: &'static str,
        bytes: u64,
        capacity: u64,
    },
    #[error("measured VRAM reached the hard limit at {0} bytes")]
    Peak(u64),
    #[error("different binding, nonadjacent cuts or invalid stream endpoints")]
    Stream,
    #[error("byte count overflow")]
    Overflow,
}

fn check(owner: &'static str, bytes: u64, capacity: u64) -> Result<(), Error> {
    if bytes > capacity {
        return Err(Error::Capacity {
            owner,
            bytes,
            capacity,
        });
    }
    Ok(())
}

/// Packed end includes gaps. Overhead must come from paired samples outside
/// this arena. Free space is the available space before allocating it.
pub(crate) fn fit(packed: u64, overhead: u64, free: u64, measured: u64) -> Result<u64, Error> {
    let ceiling = DEVICE_BYTES - ARENA_RESERVE_BYTES;
    check_rule49_fit(
        packed,
        Rule49Bounds {
            overhead,
            free,
            measured,
        },
    )
    .map(|fit| fit.headroom)
    .map_err(|refusal| match refusal {
        Refusal::MeasuredPeak { measured, .. } => Error::Peak(measured),
        Refusal::Exceeds { peak, capacity } => Error::Capacity {
            owner: if overhead > ceiling {
                "external"
            } else {
                "arena"
            },
            bytes: peak,
            capacity,
        },
        _ => Error::Overflow,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Lease {
    pub owner: &'static str,
    pub bytes: Range<u64>,
    pub first: Event,
    pub last: Event,
}

#[derive(Debug, Default)]
pub(crate) struct Arena {
    pub leases: Vec<Lease>,
    pub persistent: u64,
    pub active: u64,
}

impl Arena {
    pub fn peak(&self) -> u64 {
        self.leases
            .iter()
            .map(|l| l.bytes.end)
            .max()
            .unwrap_or_default()
    }

    pub fn check_fit(&self, bounds: Rule49Bounds) -> Result<Rule49Fit, Refusal> {
        check_rule49_fit(self.peak(), bounds)
    }

    pub fn lease(&self, owner: &'static str) -> Result<&Lease, Error> {
        self.leases
            .iter()
            .find(|l| l.owner == owner)
            .ok_or(Error::Range(owner))
    }

    fn reserve(
        &mut self,
        owner: &'static str,
        base: u64,
        bytes: u64,
        first: Event,
        last: Event,
    ) -> Result<u64, Error> {
        let end = base
            .checked_add(align_up(bytes).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        if bytes == 0 || !base.is_multiple_of(ALIGN) || first > last {
            return Err(Error::Range(owner));
        }
        for prior in &self.leases {
            if prior.owner == owner {
                return Err(Error::Range(owner));
            }
            if base < prior.bytes.end
                && prior.bytes.start < end
                && first <= prior.last
                && prior.first <= last
            {
                return Err(Error::Overlap(owner, prior.owner));
            }
        }
        self.leases.push(Lease {
            owner,
            bytes: base..end,
            first,
            last,
        });
        Ok(end)
    }

    /// Check ordered addresses and both lifetime endpoints, including the final reader.
    pub fn verify(&self, actual: &[Lease]) -> Result<(), Error> {
        if actual.len() != self.leases.len() {
            return Err(Error::Range("lease count"));
        }
        for (wanted, got) in self.leases.iter().zip(actual) {
            if wanted != got {
                return Err(Error::Range(wanted.owner));
            }
        }
        Ok(())
    }

    /// One foreground variant at a time. Shared worker slots are already
    /// resident in each prefix, irrespective of the foreground role.
    pub fn stream(cuts: &[MixedPlan]) -> Result<u64, Error> {
        let first = cuts.first().ok_or(Error::Stream)?;
        let mut end = 0;
        let mut peak = 0;
        for (index, cut) in cuts.iter().enumerate() {
            if cut.suite != first.suite
                || cut.key != first.key
                || cut.program != first.program
                || cut.input.role.has_input() != (index != 0)
                || cut.input.role.has_output() != (index + 1 < cuts.len())
                || cut.input.interval.start != end
            {
                return Err(Error::Stream);
            }
            end = cut.input.interval.end;
            peak = peak.max(Self::census(cut)?.peak());
        }
        Ok(peak)
    }

    /// Children of the registration reservation, in source order. Backing
    /// sizes include only distinct objects without a longer-lived lease.
    pub fn registration(
        &self,
        terms: u64,
        gathers: u64,
        backing: &[u64],
        staging: u64,
    ) -> Result<Vec<Lease>, Error> {
        let slab = self.lease("registration")?;
        let proof = &self.lease("proof")?.bytes;
        check(
            "proof",
            align_up(staging).ok_or(Error::Overflow)?,
            proof.end - proof.start,
        )?;
        if terms == 0 || gathers == 0 || gathers > terms {
            return Err(Error::Range("registration"));
        }
        let mut cursor = slab.bytes.start;
        let mut leases = Vec::new();
        let sizes = [
            ("terms", terms, 64, Event::Reduce),
            (
                "directory",
                gathers.checked_add(1).ok_or(Error::Overflow)?,
                8,
                Event::Reduce,
            ),
            ("scales", gathers, 16, Event::Reduce),
            ("cursors", gathers, 8, Event::Register),
        ];
        for (owner, count, stride, last) in sizes
            .into_iter()
            .chain(backing.iter().map(|&n| ("backing", n, 1, Event::Reduce)))
        {
            let bytes = align_up(count.checked_mul(stride).ok_or(Error::Overflow)?)
                .ok_or(Error::Overflow)?;
            if bytes == 0 {
                return Err(Error::Range(owner));
            }
            let end = cursor.checked_add(bytes).ok_or(Error::Overflow)?;
            check(
                "registration",
                end - slab.bytes.start,
                slab.bytes.end - slab.bytes.start,
            )?;
            leases.push(Lease {
                owner,
                bytes: cursor..end,
                first: Event::Register,
                last,
            });
            cursor = end;
        }
        Ok(leases)
    }

    pub fn census(plan: &MixedPlan) -> Result<Self, Error> {
        let arena = Self::layout(None, plan.records[0] > 0)?;
        let payload = plan
            .input
            .history_parts()
            .into_iter()
            .try_fold(0u64, |end, bytes| end.checked_add(align_up(bytes)?))
            .ok_or(Error::Overflow)?;
        let p = &plan.ports;
        let g = p.groups;
        let u = g.checked_sub(plan.input.loads).ok_or(Error::Overflow)?;
        let o = p.occurrences;
        let w = p.writes;
        // Composite dictionary and rank screens include the same live data as
        // the indexed views. They do not allocate an additional table.
        for (owner, bytes) in [
            ("compact", plan.compact_bytes),
            ("raw", 40 * plan.records[0]),
            ("wide", plan.wide_bytes),
            ("wide ingress", plan.ingress_bytes),
            ("keccak", plan.keccak_bytes),
            ("history", payload),
            ("history ordinals", g),
            ("history tile bases", 4 * (T.div_ceil(256) + 1)),
            ("records", 8 * g),
            ("directory", 16 * (6 * g + 2 + 2 * 128)),
            (
                "dictionary",
                24 * o + 20 * w + 100 * g + 20 * u + 32 + 8 * 129 + 400,
            ),
            ("writer", 20 * w + 112 * u + 8 * (u + 1)),
            (
                "address",
                24 * p.entries + 16384 * (p.entries.div_ceil(4096) + 32768),
            ),
        ] {
            let range = &arena.lease(owner)?.bytes;
            check(
                owner,
                align_up(bytes).ok_or(Error::Overflow)?,
                range.end - range.start,
            )?;
        }
        check(
            "rank extension",
            24 * (o + w) + 16384 * (o + w).div_ceil(4096),
            480 * MIB,
        )?;
        Ok(arena)
    }

    pub fn control(control: Control) -> Result<Self, Error> {
        Self::layout(
            Some(control),
            !matches!(control, Control::Sha2 | Control::Counting),
        )
    }

    fn layout(control: Option<Control>, live_m: bool) -> Result<Self, Error> {
        let full = control.is_none();
        // One-sheet capacities in MiB, in order of their first reservation.
        let [statics, images, m, raw, forests, sparse, h, hosted, reduce]: [u64; 9] = match control
        {
            None => [640, 512, 528, 216, 5376, 16, 3328, 4096, 6411],
            Some(Control::Eth) => [320, 16, 416, 120, 2568, 80, 2720, 800, 6133],
            Some(Control::Sha2) => [5, 1, 0, 0, 0, 0, 0, 0, 1739],
            Some(Control::DenseM) => [1, 1, 397, 100, 2260, 96, 2440, 800, 1714],
            Some(Control::MixedM) => [320, 1, 286, 4, 132, 24, 1102, 48, 1403],
            Some(Control::Counting) => [320, 1, 0, 0, 0, 0, 0, 0, 971],
        };
        let mut arena = Self::default();
        let mut cursor = 0;
        for (owner, end, last) in [
            ("program", 128, Event::Drain),
            ("ticks", 129, Event::Drain),
            ("jobs", 133, Event::Drain),
            ("schedule", 256, Event::Drain),
            ("worker", 288, Event::Drain),
            ("diagnostics", 292, Event::Drain),
            ("header", 296, Event::Drain),
            ("planner", 304, Event::Drain),
            ("split", 312, Event::Outer),
            ("genesis", 344, Event::Replay),
            ("registration", 408, Event::Reduce),
            ("proof", 491, Event::Drain),
            ("replay descriptors", 512, Event::Replay),
        ] {
            let bytes = end * MIB - cursor;
            if owner != "registration" || live_m {
                let _ = arena.reserve(owner, cursor, bytes, Event::Setup, last)?;
            }
            cursor = end * MIB;
        }
        if full {
            for name in ["snapshot 0", "snapshot 1", "snapshot 2"] {
                cursor = arena.reserve(name, cursor, SLOT, Event::Setup, Event::Drain)?;
            }
            cursor = arena.reserve("advice", cursor, 512 * MIB, Event::Setup, Event::Drain)?;
        }
        let aux = if full {
            2240
        } else if m > 0 {
            1120
        } else {
            0
        };
        for (name, size) in [
            ("static", statics),
            ("program tables", 64),
            ("X control", if m > 0 { 16 } else { 0 }),
            ("auxiliary", aux),
            ("images", images),
        ] {
            if size > 0 {
                cursor = arena.reserve(name, cursor, size * MIB, Event::Setup, Event::Drain)?;
            }
        }
        arena.persistent = cursor;
        for (name, size, last) in [
            ("expansion", if full { 4352 } else { 3328 }, Event::Reduce),
            ("memory trace", 512, Event::Value),
            ("rows", 2048, Event::Open),
            ("tree", 512, Event::Open),
            (
                "retained codeword",
                if full { 0 } else { 4096 },
                Event::Open,
            ),
            ("compact", m, Event::Reduce),
        ] {
            if size > 0 {
                cursor = arena.reserve(name, cursor, size * MIB, Event::Replay, last)?;
            }
        }
        if full {
            for (name, size, last) in [
                ("wide", 184, Event::Reduce),
                ("wide ingress", 138, Event::Read),
                ("keccak", 100, Event::Drain),
                ("history", 162, Event::Reduce),
                ("history ordinals", 4, Event::Address),
                ("history tile bases", 2, Event::Address),
                ("Z control", 65, Event::Drain),
            ] {
                cursor = arena.reserve(name, cursor, size * MIB, Event::Replay, last)?;
            }
        }
        arena.active = cursor;
        let mut put = |owner, offset: u64, size: u64, first, last| -> Result<(), Error> {
            if size != 0 {
                let _ = arena.reserve(owner, cursor + offset * MIB, size * MIB, first, last)?;
            }
            Ok(())
        };
        let input = if full { 528 } else { 144 };
        let base = input + raw;
        put("input", 0, input, Event::Replay, Event::Outer)?;
        let descriptors = if full { 224 } else { 0 };
        let checkpoint = base + 2048 + descriptors;
        let rank = checkpoint + 17;
        if full {
            put("overflow", input, raw, Event::Replay, Event::Replay)?;
            put("raw", input, raw, Event::Scatter, Event::Outer)?;
        } else {
            put("raw", input, raw, Event::Replay, Event::Outer)?;
        }
        put("original", base, 2048, Event::Replay, Event::Scatter)?;
        put(
            "descriptors",
            base + 2048,
            descriptors,
            Event::Replay,
            Event::Replay,
        )?;
        put(
            "checkpoint allowance",
            checkpoint,
            17,
            Event::Replay,
            Event::Replay,
        )?;
        put(
            "rank",
            rank,
            if full { 4096 } else { 1024 },
            Event::Replay,
            Event::Replay,
        )?;
        if full {
            put(
                "validation",
                rank + 4096,
                1792,
                Event::Replay,
                Event::Replay,
            )?;
        }
        put("samples", base + 2048, 64, Event::Scatter, Event::Commit)?;
        if full {
            put("codeword", base + 2112, 4096, Event::Commit, Event::Commit)?;
        }
        if m > 0 {
            put("query", base, 256, Event::Query, Event::Query)?;
            put("forests", base, forests, Event::Forest, Event::Forest)?;
            put("outer lift", base + 4672, 144, Event::Outer, Event::Outer)?;
            put("sparse", base + 4816, sparse, Event::Outer, Event::Outer)?;
        }
        put("outer", base, 4672, Event::Outer, Event::Outer)?;
        put("scatter", 0, 256, Event::Slots, Event::Reduce)?;
        let p = if full { 1088 } else { 256 };
        if full {
            put("X projections", 256, 176, Event::Slots, Event::Reduce)?;
            put("Z projections", 432, 592, Event::Slots, Event::Reduce)?;
            put("records", 1024, 32, Event::Address, Event::Reduce)?;
            put("prefix", 1056, 32, Event::Address, Event::Reduce)?;
        }
        put("native slots", p, 1344, Event::Slots, Event::Slots)?;
        if h > 0 {
            // Prefix keys start at H+320 and stay at that address through Cycles.
            put(
                "prefix and keys",
                p + 1344,
                256,
                Event::Slots,
                Event::Cycles,
            )?;
            put("frontiers", p + 1024, 320, Event::Cycles, Event::Cycles)?;
            put("support", p + 1600, h - 576, Event::Cycles, Event::Cycles)?;
        }
        put("inc", p, 1024, Event::Cycles, Event::Value)?;
        put(
            "native cycles",
            p + 1024 + h,
            5504,
            Event::Cycles,
            Event::Cycles,
        )?;
        if full {
            put("operands", p + 6528 + h, 1024, Event::Cycles, Event::Cycles)?;
            put("sources", 2112, 320, Event::Address, Event::Value)?;
            put("packed addresses", 2432, 320, Event::Address, Event::Value)?;
            put("directory", 2752, 384, Event::Address, Event::Value)?;
            put("writer", 3136, 512, Event::Address, Event::Value)?;
            put("dictionary", 3648, 768, Event::Address, Event::Read)?;
            put("tiles", 4416, 288, Event::Address, Event::Read)?;
        } else {
            put("sources", p + 1024, 1024, Event::Address, Event::Value)?;
        }
        let address = if full { 4704 } else { p + 2048 };
        let peers = if full { 8000 } else { p + 4864 };
        put(
            "address",
            address,
            peers - address,
            Event::Address,
            Event::Address,
        )?;
        put("cycle banks", address, 1536, Event::Read, Event::Read)?;
        put("native peers", peers, 3584, Event::Address, Event::Read)?;
        let value = if full { 3648 } else { p + 2048 };
        // RegisterValue (1,152 MiB) + RamValue (2,304 MiB) banks match `indexed/overlay.rs`.
        put("value", value, 3456, Event::Value, Event::Value)?;
        put("image", value + 3456, 288, Event::Value, Event::Value)?;
        if full {
            put(
                "advice reduction",
                value + 3744,
                193,
                Event::Value,
                Event::Value,
            )?;
        }
        put("bytecode", p, 1344, Event::Bytecode, Event::Bytecode)?;
        put("hosted", p + 1344, hosted, Event::Bytecode, Event::Bytecode)?;
        if full {
            put(
                "late",
                p + 1344 + hosted,
                2048,
                Event::Bytecode,
                Event::Bytecode,
            )?;
        }
        put("reduce", p, reduce, Event::Reduce, Event::Reduce)?;
        put(
            "open",
            0,
            4160 + if full { 1760 } else { 0 } + 256 + 128 + 64,
            Event::Open,
            Event::Open,
        )?;
        Ok(arena)
    }
}
