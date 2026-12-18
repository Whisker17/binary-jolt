//! Prospective one-sheet declarations for the T26 census. No session or device authority.
use std::ops::Range;

use binary_jolt_arith::{keccak::KeccakNative, Addon, Chunk, Configuration, FamilyKind, Layout};
use binary_jolt_kernels::{router::inner_recipe::InnerFoldRecipe, source::layout::TraceLayout};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, JointAdmission},
        DescriptorPolicy,
    },
    bitz::piop::IntegerLayout,
    chains::{Chains, Tick},
    key::FamilyEntry,
    statement::FamilyDescriptor,
};
use thiserror::Error;

mod records;
use super::graph::joint::{Joint, Keccak};
use crate::device::replay::GeometryRefusal;
use crate::device::{plan::align_up, schedule::bytecode::NATIVE_COLUMNS};
use records::{wide_storage, MRecordCapacity};

use binary_jolt_verifier::{
    bitz::bigint::BigintHeader, continuation::Role, preprocessing::VerifierPreprocessing,
    whir::WhirBits, HashSuite,
};

pub(super) const FULL: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);
const LOG_T: usize = 26;
pub(super) const T: u64 = 1 << LOG_T;

#[derive(Debug, Error, PartialEq, Eq)]
pub(crate) enum Error {
    #[error("expected the committed mask-63 release row and static geometry")]
    Context,
    #[error("unsupported cut interval or inconsistent live populations")]
    Counts,
    #[error("verifier refused the joint layout: {0}")]
    Layout(String),
    #[error("unsupported device geometry")]
    Geometry,
    #[error("mixed sizing arithmetic overflow")]
    Overflow,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub role: Role,
    pub interval: Range<u64>,
    pub records: BigintHeader,
    pub loads: u64,
    pub stores: u64,
    pub short: u64,
    pub carryless: u64,
    pub gf: u64,
    pub sponge: u64,
    pub xor: u64,
}

#[derive(Debug)]
pub(crate) struct Digit {
    pub column: u16,
    pub bits: u8,
    pub shift: u8,
}

fn digits(chunks: &[Chunk], log: usize) -> Result<Vec<Digit>, Error> {
    let mut shift = 0u8;
    let mut result = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let bits = chunk.bits();
        result.push(Digit {
            column: chunk.start(),
            bits,
            shift,
        });
        shift = shift.checked_add(bits).ok_or(Error::Overflow)?;
    }
    if usize::from(shift) != log {
        return Err(Error::Geometry);
    }
    Ok(result)
}

#[derive(Debug)]
pub(crate) struct Ports {
    pub groups: u64,
    pub occurrences: u64,
    pub writes: u64,
    pub entries: u64,
}

pub(crate) struct MixedPlan {
    pub suite: HashSuite,
    pub program: [u8; 32],
    pub key: [u8; 32],
    pub(super) input: Cut,
    pub joint: JointAdmission,
    pub arithmetic: Option<IntegerLayout>,
    pub ticks: Vec<Tick>,
    pub bytecode: Vec<Digit>,
    pub ram: Vec<Digit>,
    pub records: [u64; 2],
    pub wire: [u8; 3],
    pub logical_bits: u64,
    pub compact_bytes: u64,
    pub wide_bytes: u64,
    pub ingress_bytes: u64,
    pub keccak_bytes: u64,
    pub history_bytes: u64,
    pub ports: Ports,
}

fn total(values: &[u64]) -> Result<u64, Error> {
    values
        .iter()
        .copied()
        .try_fold(0u64, u64::checked_add)
        .ok_or(Error::Overflow)
}

impl Cut {
    fn populations(&self) -> Result<[u64; 2], Error> {
        if self.short != 0 || self.carryless != 0 || self.gf != 0 {
            return Err(Error::Geometry);
        }
        let rows = self
            .interval
            .end
            .checked_sub(self.interval.start)
            .ok_or(Error::Counts)?;
        let m = total(&self.records.integer_counts)?;
        let x = total(&self.records.counts)?;
        if !(1..=T).contains(&rows)
            || self.role.has_input() != (self.interval.start != 0)
            || self.xor > self.sponge
            || total(&[m, x, self.sponge, self.loads, self.stores])? > rows
        {
            return Err(Error::Counts);
        }
        Ok([m, x])
    }

    pub(super) fn history_parts(&self) -> [u64; 3] {
        [24 * self.loads, 40 * self.stores, 536 * self.sponge]
    }

    fn wire(&self) -> [u8; 3] {
        let exponent = |n: u64| {
            n.checked_sub(1)
                .map_or(0, |last| last.bit_width() as u8 + 1)
        };
        [
            exponent(self.loads),
            exponent(self.stores),
            KeccakNative::from_slots([0, exponent(self.sponge)]).map_or(0, |batch| batch.n() + 1),
        ]
    }
}

impl MixedPlan {
    pub fn joint_jobs(&self, read: u16, value: u16, slices: u16) -> Joint {
        Joint {
            role: self.input.role,
            read,
            value,
            slices,
            extra_sheets: 0,
            binary: None,
            m: self.records[0] != 0,
            x: self.records[1] != 0,
            k: (self.input.sponge != 0).then(|| {
                if self
                    .ticks
                    .iter()
                    .any(|tick| tick.keccak.is_some() && tick.bitz.is_some())
                {
                    Keccak::Shared
                } else {
                    Keccak::Standalone
                }
            }),
            ports: self.ports.groups != 0,
        }
    }

    pub(crate) fn declare(pp: &VerifierPreprocessing<WhirBits>, cut: &Cut) -> Result<Self, Error> {
        let [m, x] = cut.populations()?;
        let suite = pp.hash_suite();
        let key = pp.key().ok_or(Error::Context)?;
        let metadata = key.metadata();
        let row = pp
            .registration()
            .map_err(|_| Error::Context)?
            .ok_or(Error::Context)?;
        if *pp.admission().policy() != DescriptorPolicy::release()
            || row != &rows::scoped_eth_block_for(FULL, suite).map_err(|_| Error::Context)?
            || key.descriptor_digest() != row.digest()
            || metadata.geometry.log_K_bytecode() != 19
            || metadata.geometry.log_rows() != 21
            || !metadata.pc_base.is_multiple_of(4)
        {
            return Err(Error::Context);
        }
        let wire = cut.wire();
        let exponents = FamilyEntry::exponent_slots(&metadata.families)
            .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad) => wire[0],
                Some(FamilyKind::StraddleStore) => wire[1],
                Some(FamilyKind::Keccak) if slot == 1 => wire[2],
                _ => 0,
            })
            .collect::<Vec<_>>();
        let base = Layout::new_with_configuration(19, 25, metadata.lowest_address, FULL)
            .map_err(|_| Error::Geometry)?;
        let native = FamilyDescriptor::new(&base, LOG_T, &metadata.families, &exponents)
            .map_err(|e| Error::Layout(e.to_string()))?;
        let joint = row
            .check_joint_budget(pp, &native, cut.role, &cut.records)
            .map_err(|e| Error::Layout(e.to_string()))?;
        let families = &joint.families;
        let layout = families.layout();
        let trace = TraceLayout::new(layout);
        GeometryRefusal::check(layout, metadata.extent).map_err(|_| Error::Geometry)?;
        if layout.log_sheets() != 0
            || families.placement().log_rows() != LOG_T
            || layout.bytecode_ra().len() > NATIVE_COLUMNS
            || trace.fields().variant().bits() != 6
            || trace.bits(trace.access_kind()) != Some(4)
            || !InnerFoldRecipe::supports_configuration(FULL)
        {
            return Err(Error::Geometry);
        }
        let bytecode = digits(layout.bytecode_ra(), layout.log_K_bytecode())?;
        let ram = digits(layout.ram_ra(), layout.log_K_ram())?;
        let ticks = Chains::of_families(
            joint.arithmetic.as_ref().map(|p| &p.schedule.levels),
            families,
        )
        .map_err(|_| Error::Geometry)?
        .ticks()
        .collect();
        let arithmetic = joint
            .arithmetic
            .as_ref()
            .map(|plan| {
                IntegerLayout::from_bigint_plan(
                    &cut.records.integer_counts,
                    &cut.records.counts,
                    &plan.layout,
                )
                .map_err(|e| Error::Layout(e.to_string()))
            })
            .transpose()?;
        if arithmetic.is_some() != (m + x != 0) {
            return Err(Error::Geometry);
        }
        let logical_bits = match &arithmetic {
            Some(layout) => 1u64
                .checked_shl(u32::try_from(layout.log_bits()).map_err(|_| Error::Overflow)?)
                .ok_or(Error::Overflow)?,
            None => 0,
        };
        let compact_bytes = if m == 0 {
            0
        } else {
            MRecordCapacity {
                classes: cut.records.integer_counts,
                total: m,
            }
            .reservation_bytes(T, T, 0)?
        };
        let (wide_bytes, ingress_bytes) = wide_storage(&cut.records.counts, x)?;
        // All live counts are bounded by T. Odd wire ordinals use eight old words instead of twelve.
        let inverses = cut.records.counts.iter().skip(1).step_by(2).sum::<u64>();
        let crossings = cut.loads + cut.stores;
        let k = cut.sponge;
        let occurrences = 2 * crossings + 25 * k + 17 * cut.xor + 12 * x - 4 * inverses;
        let writes = 2 * cut.stores + 25 * k + 4 * x;
        let ports = Ports {
            groups: crossings + k + x,
            occurrences,
            writes,
            entries: T + occurrences + writes,
        };
        let keccak_bytes = if let Some(n) = wire[2].checked_sub(1) {
            let instances = 1u64.checked_shl(n.into()).ok_or(Error::Overflow)?;
            align_up(1401 * instances / 2 + 914_688 + 32 * u64::from(n)).ok_or(Error::Overflow)?
                + align_up(16 * k).ok_or(Error::Overflow)?
                + (8 << 20)
        } else {
            0
        };
        Ok(Self {
            suite,
            program: *key.program_digest(),
            key: *key.digest(),
            input: cut.clone(),
            joint,
            arithmetic,
            ticks,
            bytecode,
            ram,
            records: [m, x],
            wire,
            logical_bits,
            compact_bytes,
            wide_bytes,
            ingress_bytes,
            keccak_bytes,
            history_bytes: total(&cut.history_parts())?,
            ports,
        })
    }
}
