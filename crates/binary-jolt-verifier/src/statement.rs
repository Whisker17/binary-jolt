//! Ordered statement checks exclude unsupported dimensions, noncanonical memory,
//! excessive RAM or segments, misplaced image words, invalid final PCs and proof
//! shapes. The checked initial RAM contains only nonzero public input words.

use std::sync::{Arc, OnceLock};

mod bigint;
mod code_end;
pub(crate) use bigint::BigintSchedule;
pub(crate) use bigint::{BigintNativePlacement, CutPorts, CutRefresh, JointGeometry, ShapePlans};
pub use code_end::code_ram_end;
mod descriptor;
mod integer;
mod keccak;
pub(crate) mod records;
pub use keccak::KeccakPortFamily;
use records::{Flags, NativeRecords};
mod opening;
mod ports;
pub(crate) mod registration;
pub(crate) mod straddle;
use registration::IntegerRegistration;
pub use registration::{
    GeneratedIntegerEntry, GeneratedSingleRoute, PinnedContinuationGeometry, PinnedIntegerGeometry,
    PinnedIntegerRecipe, PinnedIntegerShape,
};
pub(crate) use registration::{IntegerHeader, RegisteredRecords};

use crate::admission::descriptor::RegistrationDescriptor;

use crate::bitz::bigint::{reads::AdvicePlan, BigintPlacement};
use crate::bitz::plan::Levels;
use crate::bitz::prepared::ArithmeticShape;
use crate::bitz::prepared::{IntegerPreparation, PreparedInteger};
use crate::chains::Chains;
use crate::error::ProofDecodeError;
use crate::format::FormatError;
use crate::hash_suite::HashSuite;
#[cfg(test)]
use crate::hash_suite::SuiteHasher;
use crate::stages::memory::read::RamPortPlan;
use crate::stages::reduce::cycles::family::FamilyTerminalPlan;
use crate::stages::reduce::ports::{PortFamilies, PortGeometry};
use crate::stages::router::cycles::ports::PortLinks;
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_arith::family::segments::{
    has_growth, Placement, Rect, SegmentError, MAX_LOG_ROWS,
};
use binary_jolt_arith::integer::placement::RecordPlacement;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::PortBytecode;
pub use binary_jolt_arith::TraceExponent;
use binary_jolt_arith::{
    Configuration, FamilyKind, FamilySpec, Grid, Layout, LayoutError, LOG_T_MAX as ARITH_LOG_T_MAX,
};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_program::preprocess::{compute_max_ram_k, PublicIoMemory};

use crate::{
    commitment::{BitsCommitmentScheme, StaticGeometry},
    continuation::{Continuation, Role},
    error::BinaryJoltVerifierError,
    grinding::{PhaseTable, PlannedPhase},
    hosting::Hosting,
    key::FamilyEntry,
    preprocessing::VerifierPreprocessing,
    program::ProgramShape,
    stages::link::{binary::descriptor as binary_descriptor, pointer::PointerLayout},
};

/// Maximum admitted trace exponent; checked before any trace-dependent dimension is used.
pub const LOG_T_MAX: u8 = 31;
const _: () = assert!(LOG_T_MAX == ARITH_LOG_T_MAX);

#[derive(Clone, Debug, PartialEq)]
/// Public execution statement, admitted by `CheckedInputs` before transcript absorption.
pub struct Statement {
    /// Canonical memory layout, public segments and panic flag; advice must be empty.
    pub device: JoltDevice,
    /// Absent for a single proof; all chunk endpoints are bound before challenges.
    pub continuation: Option<Continuation>,
}

impl Statement {
    pub(crate) fn role(&self) -> Role {
        self.continuation
            .as_ref()
            .map_or(Role::Single, Continuation::role)
    }

    /// A proof needs at least two cycles, and a chunk's real cycle count must fit
    /// its padded domain. Checked before registration, placement or public I/O.
    pub(crate) fn check_cycles(&self, log_T: TraceExponent) -> Result<(), BinaryJoltVerifierError> {
        if log_T.get() == 0 {
            return Err(BinaryJoltVerifierError::TraceExponentZero);
        }
        self.continuation
            .as_ref()
            .map_or(Ok(()), |block| block.check_cycles(log_T))
    }
}

/// Validated public geometry, I/O and canonical initial RAM, borrowing the statement and preprocessing.
/// `of_statement` establishes the statement checks; `new` additionally checks the proof's canonical shape.
pub struct CheckedInputs<'a, S: BitsCommitmentScheme> {
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &'a Statement,
    layout: Layout,
    io: Arc<PublicIoMemory>,
    input_words: Option<SparseInputWords>,
    final_pc: u64,
    families: FamilyDescriptor,
    structural_hosting: OnceLock<Result<Hosting, ProofDecodeError>>,
    admitted_registration: Option<RegistrationDescriptor>,
    integer: Option<Box<PreparedInteger>>,
    ports: Arc<RamPortPlan>,
    /// The geometry of each occupied port family; admitted keys leave it empty.
    port_families: PortFamilies,
    /// `m_P = e_P − 1` of each occupied family of the port plan, in key order.
    port_records: Arc<[usize]>,
    /// The trace-side links of a key plan's families; a fixture plan has none.
    port_links: Arc<PortLinks>,
    records: OnceLock<Result<RecordEntries, ProofDecodeError>>,
    pub(crate) bigint_advice: Option<Arc<AdvicePlan>>,
    pub(crate) family_terminal: Option<Arc<FamilyTerminalPlan>>,
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    pub(crate) fn bigint_arithmetic(&self) -> Option<&ArithmeticShape> {
        self.families.bigint_arithmetic.as_deref()
    }

    pub(crate) fn exponent_levels(&self) -> Option<&Levels> {
        self.families
            .record_arithmetic(self.integer.as_deref())
            .map(|shape| &shape.plan.schedule.levels)
    }

    /// The exponent and Keccak layers of this admitted proof.
    pub fn chains(&self) -> Result<Chains<'_>, ProofDecodeError> {
        Chains::of_families(self.exponent_levels(), &self.families)
    }
}

/// [`CheckedInputs`] admitted from a header, before its port families are built.
/// Its exits build them, so a caller that replans the ports for a bigint header
/// does not build them twice.
pub(crate) struct UnportedInputs<'a, S: BitsCommitmentScheme>(CheckedInputs<'a, S>);

impl<'a, S: BitsCommitmentScheme> UnportedInputs<'a, S> {
    pub(crate) fn with_key_port_families(
        self,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltVerifierError> {
        self.0.with_key_port_families()
    }

    fn set_admitted_registration(&mut self, row: Option<RegistrationDescriptor>) {
        self.0.admitted_registration = row;
    }
}

struct SparseInputWords {
    start: u64,
    words: OnceLock<Vec<(u64, u64)>>,
}

/// Domain of the descriptor digest; its version is the descriptor format's.
const DESCRIPTOR_DOMAIN: &[u8] = b"binary-jolt/family-descriptor/v1";

/// Per-proof dimensions and validated placement for committed record families.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyDescriptor {
    declarations: Option<Arc<RecordEntries>>,
    // Placement precedes binding live counts, including on a cache miss.
    partial_flags: Option<Flags>,

    families: Vec<(FamilyEntry, u8)>,
    log_T: TraceExponent,
    integer: Option<RecordPlacement>,
    bigint: Option<BigintPlacement>,
    pub(crate) bigint_arithmetic: Option<Arc<ArithmeticShape>>,
    registration: Option<IntegerRegistration>,
    placement: Placement,
    binary: Vec<BinaryFamily>,
    binary_pointer: Option<PointerLayout>,
    keccak: Vec<KeccakPortFamily>,
    layout: Layout,
}

/// One separately placed binary family, with rectangles in its group order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryFamily {
    pub kind: u16,
    pub n: u32,
    pub rects: Vec<Rect>,
}

impl FamilyDescriptor {
    /// Checks one size byte per key family:
    /// `FamilyExponentCount`, then the first invalid `e_P` as `FamilyExponent`.
    pub fn check_exponents(
        families: &[FamilyEntry],
        exponents: &[u8],
    ) -> Result<(), BinaryJoltVerifierError> {
        let entries = FamilyEntry::exponent_entries(families);
        let slots = entries.clone().count();
        if slots != exponents.len() {
            return Err(BinaryJoltVerifierError::FamilyExponentCount {
                families: slots,
                exponents: exponents.len(),
            });
        }
        match entries
            .zip(exponents)
            .position(|(entry, &exponent)| !entry.admits(exponent))
        {
            Some(family) => Err(BinaryJoltVerifierError::FamilyExponent {
                family,
                exponent: exponents.get(family).copied().unwrap_or_default(),
            }),
            None => Ok(()),
        }
    }

    /// [`Self::check_exponents`] with the trace bounds for Keccak and straddle families.
    #[expect(non_snake_case, reason = "trace exponent follows protocol notation")]
    pub fn check_exponents_at(
        families: &[FamilyEntry],
        exponents: &[u8],
        log_T: u8,
    ) -> Result<(), BinaryJoltVerifierError> {
        Self::check_exponents(families, exponents)?;
        match (FamilyEntry::exponent_entries(families).zip(exponents))
            .position(|(entry, &exponent)| !entry.within_trace_exponent(exponent, log_T))
        {
            Some(family) => Err(BinaryJoltVerifierError::FamilyExponent {
                family,
                exponent: exponents.get(family).copied().unwrap_or_default(),
            }),
            None => Ok(()),
        }
    }

    /// Checks the exponents, then places the present families' segments at
    /// `log T = log_T`. Binary families jointly select
    /// read-address and pointer chunks for the complete committed table.
    pub fn new(
        layout: &Layout,
        log_T: usize,
        families: &[FamilyEntry],
        exponents: &[u8],
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::segment_geometry(layout, log_T, families, exponents)
    }

    /// Allocates every present family's segments from one physical geometry.
    pub fn segment_geometry(
        layout: &Layout,
        log_T: usize,
        families: &[FamilyEntry],
        exponents: &[u8],
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::with_retained_layout(layout, log_T, families, exponents.into(), false)
    }

    fn with_retained_layout(
        layout: &Layout,
        log_T: usize,
        families: &[FamilyEntry],
        native: NativeRecords<'_>,
        scoped_straddles: bool,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let exponents = native.exponents;
        let trace = TraceExponent::try_from(log_T as u64)?;
        if native.entries.is_none() {
            Self::check_exponents_at(families, exponents, trace.get())?;
        }
        Self::check_retained_families(families, native, scoped_straddles)?;
        if FamilyEntry::exponent_entries(families)
            .zip(exponents)
            .any(|(entry, &e)| {
                e != 0
                    && entry.spec().is_some_and(|spec| {
                        spec.retained_binary || spec.straddle || spec.kind == FamilyKind::Keccak
                    })
            })
        {
            return Self::with_binary(layout, trace, families, native);
        }
        let segment = |SegmentError::RowExponentTooLarge { log_rows }| {
            BinaryJoltVerifierError::RowExponentTooLarge { log_rows }
        };
        let layout = layout.clone();
        let placement = Placement::new(&layout, log_T, &[]).map_err(segment)?;
        Ok(Self {
            declarations: None,
            partial_flags: None,
            families: FamilyEntry::exponent_entries(families)
                .zip(exponents.iter().copied())
                .collect(),
            log_T: trace,
            integer: None,
            bigint: None,
            bigint_arithmetic: None,
            registration: None,
            placement,
            binary: Vec::new(),
            binary_pointer: None,
            keccak: Vec::new(),
            layout,
        })
    }

    fn check_retained_families(
        families: &[FamilyEntry],
        native: NativeRecords<'_>,
        scoped_straddles: bool,
    ) -> Result<(), BinaryJoltVerifierError> {
        let exponents = native.exponents;
        if FamilyEntry::exponent_entries(families)
            .zip(exponents)
            .any(|(entry, &exponent)| {
                exponent != 0 && entry.spec().is_some_and(FamilySpec::is_integer_m)
            })
        {
            return Err(ProofDecodeError::from(FormatError::UnsupportedPolicy).into());
        }
        if native.entries.is_none() {
            Self::check_exponents(families, exponents)?;
        }
        if let Some(family) = FamilyEntry::exponent_entries(families)
            .zip(exponents)
            .position(|(entry, &e)| {
                e != 0
                    && entry.spec().is_none_or(|spec| {
                        !(spec.retained_binary
                            || spec.kind == FamilyKind::Keccak
                            || ((cfg!(not(target_os = "zkvm")) || scoped_straddles)
                                && spec.straddle))
                    })
            })
        {
            return Err(BinaryJoltVerifierError::UnprovedFamily { family });
        }
        Ok(())
    }

    fn with_binary(
        base: &Layout,
        log_T: TraceExponent,
        families: &[FamilyEntry],
        native: NativeRecords<'_>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let NativeRecords { exponents, entries } = native;
        let selected = binary_descriptor::choose(
            base,
            usize::from(log_T.get()),
            families,
            exponents,
            entries,
        )?;
        Ok(Self {
            declarations: None,
            partial_flags: entries.map(Flags::from_records).filter(Flags::is_partial),
            families: FamilyEntry::exponent_entries(families)
                .zip(exponents.iter().copied())
                .collect(),
            log_T,
            integer: None,
            bigint: None,
            bigint_arithmetic: None,
            registration: None,
            placement: selected.placement,
            binary: selected.binary,
            binary_pointer: Some(selected.pointer),
            keccak: selected.keccak,
            layout: selected.layout,
        })
    }

    /// Whether family placement requires the `open.columns` continuation.
    pub fn grows(&self) -> bool {
        has_growth(
            self.placement.log_committed_sheets(),
            self.layout.log_sheets(),
        )
    }

    pub fn binary(&self) -> &[BinaryFamily] {
        &self.binary
    }

    pub fn binary_pointer(&self) -> Option<&PointerLayout> {
        self.binary_pointer.as_ref()
    }

    /// The selected trace geometry; absent binary and Keccak families retain the native layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Whether the key has no family; then `commit` absorbs no descriptor.
    pub fn is_empty(&self) -> bool {
        self.families.is_empty()
    }

    /// The `log T` the families were placed at.
    pub fn log_T(&self) -> usize {
        usize::from(self.log_T.get())
    }

    /// The validated `e_P`, in key order.
    pub fn exponents(&self) -> Vec<u8> {
        self.families
            .iter()
            .map(|&(_, exponent)| exponent)
            .collect()
    }

    pub fn bigint_placement(&self) -> Option<&BigintPlacement> {
        self.bigint.as_ref()
    }

    /// Selects the admitted Xbigint schedule or the standalone M schedule.
    pub fn record_arithmetic<'a>(
        &'a self,
        integer: Option<&'a PreparedInteger>,
    ) -> Option<&'a ArithmeticShape> {
        self.bigint_arithmetic
            .as_deref()
            .or_else(|| integer.and_then(PreparedInteger::arithmetic))
    }

    /// Reserved classes require bridge and opening checks even with no live calls.
    pub fn has_bigint_records(&self) -> bool {
        self.has_bigint_classes()
    }

    pub fn has_live_records(&self) -> bool {
        self.has_bigint_records()
            || self.first_present().is_some()
            || self
                .integer_placement()
                .is_some_and(|p| p.pointer().is_some())
    }

    /// The first present family, in key order.
    pub fn first_present(&self) -> Option<usize> {
        self.families
            .iter()
            .position(|&(_, exponent)| exponent != 0)
    }

    /// `P_C` and one rectangle per owner block.
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
}

pub fn check_final_pc(
    grid: &Grid,
    log_K_bytecode: usize,
    final_pc: u64,
) -> Result<usize, BinaryJoltVerifierError> {
    let pc_base = grid.pc_base();
    let extent = grid.extent();
    if !grid.is_text_pc(final_pc) {
        return Err(BinaryJoltVerifierError::FinalPcMisaligned { final_pc });
    }
    let index = grid
        .index_of(final_pc)
        .ok_or(BinaryJoltVerifierError::FinalPcBelowBase { final_pc, pc_base })?;
    if grid.in_odd_tail(index) {
        return Err(BinaryJoltVerifierError::FinalPcPastExtent {
            final_pc,
            pc_base,
            extent,
        });
    }
    if index >= 1_u64 << log_K_bytecode {
        return Err(BinaryJoltVerifierError::FinalPcPastRange {
            final_pc,
            pc_base,
            log_K_bytecode,
        });
    }
    usize::try_from(index).map_err(|_| BinaryJoltVerifierError::FinalPcPastRange {
        final_pc,
        pc_base,
        log_K_bytecode,
    })
}

fn check_layout(
    log_K_bytecode: usize,
    log_K_ram: u8,
    lowest_address: u64,
    configuration: Configuration,
) -> Result<Layout, BinaryJoltVerifierError> {
    if usize::from(log_K_ram) < configuration.min_log_ram() {
        return Err(BinaryJoltVerifierError::RamExponentTooSmall { log_K_ram });
    }
    Layout::new_with_configuration(
        log_K_bytecode,
        usize::from(log_K_ram),
        lowest_address,
        configuration,
    )
    .map_err(|error| match error {
        LayoutError::RamRangeOverflow { .. } => BinaryJoltVerifierError::RamRangeOverflow,
        LayoutError::LogSizeOutOfRange { .. }
        | LayoutError::LowestAddressNotAligned { .. }
        | LayoutError::BitsRowOverflow { .. }
        | LayoutError::IndexOutOfRange { .. }
        | LayoutError::RamExponentTooLarge { .. }
        | LayoutError::NoChunkLayout { .. } => BinaryJoltVerifierError::Layout(error),
    })
}

pub(crate) fn check_row_exponent(
    log_T: usize,
    layout: &Layout,
) -> Result<usize, BinaryJoltVerifierError> {
    let log_rows = log_T + layout.log_sheets();
    if log_rows > MAX_LOG_ROWS {
        return Err(BinaryJoltVerifierError::RowExponentTooLarge { log_rows });
    }
    Ok(log_rows)
}

impl<'a, S: BitsCommitmentScheme> CheckedInputs<'a, S> {
    /// [`Self::of_header`] with every key family empty (`e_P = 0`).
    pub fn of_statement(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        final_pc: u64,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let configuration = preprocessing.program().metadata().profile.configuration();
        let empty = vec![0; configuration.family_slots().count()];
        Self::of_header(preprocessing, statement, log_T, log_K_ram, &empty, final_pc)
    }

    pub(crate) fn check_public_memory_bounds(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_K_ram: u8,
    ) -> Result<(), BinaryJoltVerifierError> {
        let metadata = preprocessing.program().metadata();
        let device = &statement.device;
        if !device.trusted_advice.is_empty() || !device.untrusted_advice.is_empty() {
            return Err(BinaryJoltVerifierError::AdviceNotEmpty);
        }
        let m = &device.memory_layout;
        let canonical = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: m.max_input_size,
            max_trusted_advice_size: m.max_trusted_advice_size,
            max_untrusted_advice_size: m.max_untrusted_advice_size,
            max_output_size: m.max_output_size,
            stack_size: m.stack_size,
            heap_size: m.heap_size,
            program_size: Some(m.program_size),
        })
        .map_err(BinaryJoltVerifierError::MemoryLayout)?;
        if canonical != *m {
            return Err(BinaryJoltVerifierError::NonCanonicalMemoryLayout);
        }
        if metadata.lowest_address != m.get_lowest_address() {
            return Err(BinaryJoltVerifierError::LowestAddressMismatch);
        }
        let max_ram_K = compute_max_ram_k(m).map_err(BinaryJoltVerifierError::RamBound)?;
        if u32::from(log_K_ram) > max_ram_K.ilog2() {
            return Err(BinaryJoltVerifierError::RamTooLarge);
        }
        if u64::try_from(device.inputs.len()).map_err(|_| BinaryJoltVerifierError::InputsTooLong)?
            > m.max_input_size
        {
            return Err(BinaryJoltVerifierError::InputsTooLong);
        }
        if u64::try_from(device.outputs.len())
            .map_err(|_| BinaryJoltVerifierError::OutputsTooLong)?
            > m.max_output_size
        {
            return Err(BinaryJoltVerifierError::OutputsTooLong);
        }
        Ok(())
    }

    pub(crate) fn check_header(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        final_pc: u64,
    ) -> Result<(), BinaryJoltVerifierError> {
        statement.check_cycles(log_T)?;
        Self::check_finish(preprocessing, statement, log_T, log_K_ram, final_pc)
    }

    fn check_header_geometry(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        native: NativeRecords<'_>,
        final_pc: u64,
    ) -> Result<FamilyDescriptor, BinaryJoltVerifierError> {
        let metadata = preprocessing.program().metadata();
        if native.entries.is_none() {
            FamilyDescriptor::check_exponents_at(
                &metadata.families,
                native.exponents,
                log_T.get(),
            )?;
        }
        let configuration = metadata.profile.configuration();
        let layout = check_layout(
            metadata.geometry.log_K_bytecode(),
            log_K_ram,
            metadata.lowest_address,
            configuration,
        )?;
        let allow_straddles = preprocessing
            .registration()
            .ok()
            .flatten()
            .is_some_and(RegistrationDescriptor::uses_joint_continuation_budget);
        let families = FamilyDescriptor::with_retained_layout(
            &layout,
            usize::from(log_T.get()),
            &metadata.families,
            native,
            allow_straddles,
        )?;
        Self::check_finish(preprocessing, statement, log_T, log_K_ram, final_pc)?;
        Ok(families)
    }

    fn finish_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_K_ram: u8,
        final_pc: u64,
        families: FamilyDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::finish_unported_header(preprocessing, statement, log_K_ram, final_pc, families)?
            .with_key_port_families()
    }

    fn finish_unported_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        log_K_ram: u8,
        final_pc: u64,
        families: FamilyDescriptor,
    ) -> Result<UnportedInputs<'a, S>, BinaryJoltVerifierError> {
        Self::check_finish(
            preprocessing,
            statement,
            families.log_T,
            log_K_ram,
            final_pc,
        )?;
        Self::pack_header(preprocessing, statement, final_pc, families).map(UnportedInputs)
    }

    /// Public-memory, image, continuation and PC checks. The I/O bounds come from the
    /// memory layout, so the public words are packed only for verification.
    fn check_finish(
        preprocessing: &VerifierPreprocessing<S>,
        statement: &Statement,
        log_T: TraceExponent,
        log_K_ram: u8,
        final_pc: u64,
    ) -> Result<(), BinaryJoltVerifierError> {
        let metadata = preprocessing.program().metadata();
        Self::check_public_memory_bounds(preprocessing, statement, log_K_ram)?;
        let device = &statement.device;
        let ram_K = 1_u64 << log_K_ram;
        let image_floor = device
            .memory_layout
            .remapped_word_address(RAM_START_ADDRESS)
            .map_err(BinaryJoltVerifierError::PublicIo)?;
        let memory = &device.memory_layout;
        memory
            .validate_io_segments()
            .map_err(BinaryJoltVerifierError::PublicIo)?;
        let io_end = memory
            .remapped_word_address(memory.input_start)
            .and_then(|_| memory.remapped_word_address(memory.output_end))
            .map_err(BinaryJoltVerifierError::PublicIo)?;
        if io_end > ram_K {
            return Err(BinaryJoltVerifierError::IoRangeTooLarge);
        }
        let start = metadata.image_start;
        if start < image_floor {
            return Err(BinaryJoltVerifierError::ImageInsideIo { index: start });
        }
        if u128::from(start) + (1_u128 << metadata.geometry.log_image_words()) > u128::from(ram_K) {
            return Err(BinaryJoltVerifierError::ImageOutsideRam { index: start });
        }
        // RAM protection covers only words inside the domain, so code outside it would be writable.
        let grid = metadata.grid();
        let code_end = code_ram_end(memory.get_lowest_address(), &grid);
        if code_end.is_none_or(|end| end > ram_K) {
            return Err(BinaryJoltVerifierError::CodeOutsideRam {
                pc_base: metadata.pc_base,
                extent: metadata.extent,
            });
        }
        if let Some(block) = &statement.continuation {
            block.check_boundaries(log_T, log_K_ram, metadata.entry_pc, &grid)?;
        }

        let _ = check_final_pc(
            &grid,
            metadata.geometry.log_K_bytecode(),
            statement
                .continuation
                .as_ref()
                .and_then(Continuation::pc_out)
                .unwrap_or(final_pc),
        )
        .map_err(|error| {
            if statement.continuation.is_some() {
                BinaryJoltVerifierError::ContinuationStatement { check: 4 }
            } else {
                error
            }
        })?;
        if let Some(block) = &statement.continuation {
            block.check_final_state(final_pc, log_T.get(), grid.pad_pc())?;
        }
        Ok(())
    }

    fn pack_header(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        final_pc: u64,
        families: FamilyDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Self::pack_io(preprocessing, statement, final_pc, families)?.with_key_port_plan(None)
    }

    /// Packs the statement's public I/O over `families`, with an empty port plan.
    fn pack_io(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        final_pc: u64,
        families: FamilyDescriptor,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let device = &statement.device;
        let io = PublicIoMemory::new(device).map_err(BinaryJoltVerifierError::PublicIo)?;
        // PublicIoMemory emits the input segment first, and omits it for empty input.
        let input_words =
            if let Some(segment) = io.segments.first().filter(|_| !device.inputs.is_empty()) {
                let start = u64::try_from(segment.start_index)
                    .map_err(|_| BinaryJoltVerifierError::IoRangeTooLarge)?;
                Some(SparseInputWords {
                    start,
                    words: OnceLock::new(),
                })
            } else {
                None
            };
        Ok(Self {
            preprocessing,
            statement,
            layout: families.layout().clone(),
            io: Arc::new(io),
            input_words,
            final_pc,
            families,
            structural_hosting: OnceLock::new(),
            admitted_registration: None,
            integer: None,
            ports: Arc::new(RamPortPlan::default()),
            port_families: PortFamilies::default(),
            port_records: Arc::from([]),
            port_links: Arc::new(PortLinks::default()),
            records: OnceLock::new(),
            bigint_advice: None,
            family_terminal: None,
        })
    }

    /// Admits the private port fixture's occupied RAM port families, from its
    /// checked bytecode and `e_P` per family index (`RamPortPlan::family`).
    /// Keys with port calls admit their plan from the key instead.
    pub fn with_port_plan(
        mut self,
        bytecode: &PortBytecode,
        exponents: &[(usize, u8)],
    ) -> Result<Self, BinaryJoltVerifierError> {
        let plan =
            RamPortPlan::of_bytecode(bytecode, exponents).ok_or(ProofDecodeError::ProofShape)?;
        self.set_port_plan(plan, exponents)?;
        Ok(self)
    }

    /// Appends the occupied straddle families `(family, m_P)` to the port plan.
    #[cfg(feature = "test-utils")]
    pub fn with_straddle_plan(
        mut self,
        families: &[(Family, usize)],
    ) -> Result<Self, BinaryJoltVerifierError> {
        let shape = BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape);
        self.ports = Arc::new((*self.ports).clone().with_straddle(families).ok_or(shape)?);
        let mut records = self.port_records.to_vec();
        records.extend(families.iter().map(|&(_, records)| records));
        self.port_records = Arc::from(records);
        let _ = self.structural_hosting.take();
        self.port_families = PortFamilies::default();
        Ok(self)
    }

    /// Admits each family's geometry and its schedule under the read
    /// batch's protection choice and the key's admitted links.
    pub fn with_port_families(
        mut self,
        families: Vec<PortGeometry>,
        protected: bool,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let _ = self.structural_hosting.take();
        let exponents = (self.log_T(), self.log_K_ram());
        self.port_families = PortFamilies::with_links(
            families,
            (&self.ports, &self.port_records),
            protected,
            exponents,
            &self.port_links,
        )?;
        Ok(self)
    }

    /// The occupied RAM port families, in key order.
    pub fn port_plan(&self) -> &RamPortPlan {
        &self.ports
    }
    pub fn port_families(&self) -> &PortFamilies {
        &self.port_families
    }

    /// The `router.cycles` port links of the key's occupied families;
    /// empty for a fixture plan.
    pub fn port_links(&self) -> &PortLinks {
        &self.port_links
    }

    /// Whether batch `reduce.ports` runs.
    pub fn ports_present(&self) -> bool {
        !self.port_families.is_empty()
    }

    pub fn continuation(&self) -> Option<&Continuation> {
        self.statement.continuation.as_ref()
    }

    pub fn role(&self) -> Role {
        self.statement.role()
    }

    pub fn entry_pc(&self) -> u64 {
        self.continuation().map_or(
            self.preprocessing.program().metadata().entry_pc,
            Continuation::pc_in,
        )
    }

    pub fn trace_exponent(&self) -> TraceExponent {
        self.families.log_T
    }

    /// The admitted statement; its execution claims are still obligations of the protocol relations.
    pub fn statement(&self) -> &'a Statement {
        self.statement
    }

    /// The program view, scheme setup and shared route cache for this statement.
    pub fn preprocessing(&self) -> &VerifierPreprocessing<S> {
        self.preprocessing
    }

    pub(crate) fn admitted_registration(&self) -> Option<&RegistrationDescriptor> {
        self.admitted_registration.as_ref()
    }

    pub(crate) fn set_admitted_registration(&mut self, row: Option<RegistrationDescriptor>) {
        let _ = self.records.take();
        self.admitted_registration = row;
    }

    /// The validated bit-column and RAM geometry shared by the family relations.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The public inputs and outputs and their checked I/O mask.
    pub fn io(&self) -> &PublicIoMemory {
        &self.io
    }

    /// Shared public I/O handle; stage construction clones the handle without copying its words.
    pub fn shared_io(&self) -> &Arc<PublicIoMemory> {
        &self.io
    }

    /// Canonical increasing nonzero input words; image and output words are absent.
    pub fn input_words(&self) -> &[(u64, u64)] {
        let (Some(input), Some(segment)) = (&self.input_words, self.io.segments.first()) else {
            return &[];
        };
        input.words.get_or_init(|| {
            let mut words = Vec::new();
            for (offset, &value) in (0_u64..).zip(&segment.words) {
                if value != 0 {
                    words.push((input.start + offset, value));
                }
            }
            words
        })
    }

    /// The admitted cycle exponent in `1..=LOG_T_MAX`.
    pub fn log_T(&self) -> usize {
        self.families.log_T()
    }

    /// The padded bytecode exponent in the configuration's admitted range.
    pub fn log_K_bytecode(&self) -> usize {
        self.layout.log_K_bytecode()
    }

    /// The proof sections admitted by the selected program.
    pub fn program_shape(&self) -> ProgramShape {
        self.preprocessing.program().shape()
    }

    /// The admitted RAM-word exponent, bounded by the configuration and the statement's memory layout.
    pub fn log_K_ram(&self) -> usize {
        self.layout.log_K_ram()
    }

    /// The aligned, in-range successor PC after the last cycle. Batch `memory.bytecode` checks
    /// that it names a valid bytecode row.
    pub fn final_pc(&self) -> u64 {
        self.final_pc
    }

    /// The family descriptor `commit` binds, with the validated exponents.
    pub fn families(&self) -> &FamilyDescriptor {
        &self.families
    }

    /// The statement's phase cursor entries in transcript order.
    pub fn phase_plan(&self) -> Result<Vec<PlannedPhase>, BinaryJoltVerifierError> {
        let hosting = self.hosting()?;
        let shared = self.chains()?.has_shared_ticks();
        PhaseTable::for_statement(
            self.log_T(),
            &self.layout,
            self.program_shape().log_image_words(),
            self.static_geometry().is_some(),
            self.role(),
            &hosting,
        )
        .map(|plan| plan.with_shared_ticks(shared).planned_phases())
        .map_err(BinaryJoltVerifierError::ProofShape)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect literal valid fixtures and their malformed variants"
)]
pub(crate) mod tests;
