#[cfg(test)]
use super::identity::FetchCounts;
use super::{BinaryJoltWitness, PrecompileCycles, SharedWords, WitnessBits};
use crate::error::BinaryJoltProverError;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::{BitsRow, Bytecode, Layout, Variant};
use binary_jolt_kernels::memory::RamPortEvents;
use jolt_field::F128;
use jolt_kernels::KernelError;
use std::{iter::Chain, slice::Iter, sync::Arc};

/// Borrowed initial memory; device trace shares the immutable image and checked input
/// words instead of cloning them into a per-proof sparse mirror.
#[derive(Clone, Copy)]
pub enum InitialRam<'a> {
    /// A host witness's words, which a proof state binds by identity.
    Shared(&'a SharedWords),
    Host(&'a [(u64, u64)]),
    Split {
        input: &'a [(u64, u64)],
        image: &'a [(u64, u64)],
    },
}
type InitialRamIter<'a> = Chain<Iter<'a, (u64, u64)>, Iter<'a, (u64, u64)>>;

impl<'a> InitialRam<'a> {
    pub fn len(self) -> usize {
        let [a, b] = self.parts();
        a.len() + b.len()
    }
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
    pub(crate) fn parts(self) -> [&'a [(u64, u64)]; 2] {
        match self {
            Self::Shared(words) => [words, &[]],
            Self::Host(words) => [words, &[]],
            Self::Split { input, image } => [input, image],
        }
    }
    pub fn iter(self) -> InitialRamIter<'a> {
        let [a, b] = self.parts();
        a.iter().chain(b.iter())
    }
    pub(crate) fn host(self) -> Result<&'a [(u64, u64)], KernelError<F128>> {
        match self {
            Self::Shared(words) => Ok(words),
            Self::Host(words) => Ok(words),
            Self::Split { .. } => Err(KernelError::InvariantViolation {
                reason: "device initial memory requested a host sparse mirror",
            }),
        }
    }
    pub(crate) fn shared(self) -> Result<&'a SharedWords, KernelError<F128>> {
        match self {
            Self::Shared(words) => Ok(words),
            Self::Host(_) | Self::Split { .. } => Err(KernelError::InvariantViolation {
                reason: "scoped RAM requires a host witness's initial memory",
            }),
        }
    }
}
impl<'a> IntoIterator for InitialRam<'a> {
    type Item = &'a (u64, u64);
    type IntoIter = InitialRamIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The width-independent part of a witness that kernel preparers borrow.
#[derive(Clone, Copy)]
pub struct BinaryWitnessView<'a> {
    pub(crate) binary_witness: Option<&'a BinaryJoltWitness>,
    #[cfg(test)]
    pub(crate) fetch_counts: &'a FetchCounts,
    pub(crate) layout: &'a Layout,
    pub(crate) bytecode: &'a Arc<Bytecode>,
    pub(crate) bits: WitnessBits<'a>,
    pub(crate) canonical_rows: bool,
    pub(crate) has_family_columns: bool,
    pub(crate) cycle_count: usize,
    pub(crate) replay_constant_tail: Option<usize>,
    pub(crate) variant_cycles: Option<&'a [u64; Variant::SELECTOR_ROWS]>,
    pub(crate) precompile_cycles: Option<&'a PrecompileCycles>,
    #[cfg(feature = "test-utils")]
    pub(crate) precompile_records: Option<&'a Arc<ExecutionRecords>>,
    pub(crate) initial_ram: InitialRam<'a>,
    pub(crate) ram_ports: &'a RamPortEvents,
    pub(crate) initial_registers: &'a [u64],
    pub(crate) final_ram: &'a Arc<Vec<u64>>,
    pub(crate) final_pc: u64,
}
impl<'a> BinaryWitnessView<'a> {
    pub(crate) fn host_bits(self) -> Result<&'a [BitsRow], BinaryJoltProverError> {
        self.bits
            .host_rows()
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))
    }
    /// Number of execution cycles, independent of the committed table height.
    pub fn cycle_count(self) -> usize {
        self.cycle_count
    }

    /// The checked port events used to replay this witness.
    pub fn ram_port_events(self) -> &'a RamPortEvents {
        self.ram_ports
    }

    /// Committed-column and address geometry.
    pub fn layout(self) -> &'a Layout {
        self.layout
    }

    /// Public fetched table shared with preprocessing.
    pub fn bytecode(self) -> &'a Arc<Bytecode> {
        self.bytecode
    }

    /// Native sheet-major committed rows, excluding family growth sheets.
    pub fn bits(self) -> Result<&'a [BitsRow], KernelError<F128>> {
        self.bits.host_rows()
    }

    /// Increasing nonzero initial RAM words; all omitted words start at zero.
    pub fn initial_ram(self) -> InitialRam<'a> {
        self.initial_ram
    }

    /// Dense RAM after the final XOR update, with exactly `2^log_K_ram` words.
    pub fn final_ram(self) -> &'a [u64] {
        self.final_ram
    }

    /// Successor after the final cycle; it names a valid bytecode row.
    pub fn final_pc(self) -> u64 {
        self.final_pc
    }
}
