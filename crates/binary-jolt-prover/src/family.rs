//! Family records and their committed placement (`docs/book/src/05-layout.md`).

mod counts;
mod keccak_port;
pub(crate) mod records;
pub(crate) mod scatter;
use crate::plane::BinaryJoltWitness;
pub use counts::exponents;
#[cfg(feature = "test-utils")]
pub use counts::{exponents_from_counts, FamilyCallCounts};
#[cfg(not(feature = "test-utils"))]
pub(crate) use counts::{exponents_from_counts, FamilyCallCounts};

use crate::error::{BinaryJoltProverError, PrecompileReplayError, PrecompileStream};
use crate::integer::{IntegerRecords, IntegerWitnessError};
use crate::plane::{clear_spare_columns, CycleReader, DigitWord, TraceRef, WitnessTrace};
use crate::stages::link::binary::BinaryRecordTable;
use binary_jolt_arith::bytecode::Mode;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::family::Call;
use binary_jolt_arith::family::{capacity::RecordType, FamilyError};
use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::records::{ExecutionRecords, KeccakRecord};
use binary_jolt_arith::{BitsRow, BytecodeRow, MemoryFamily};
use binary_jolt_isa::{KeccakCall, PortCall, PortCycle};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::key::FamilyEntry;

use crate::bitz::piop::BigintRows;
use crate::prover::bigint::ResidentBigintBridge;
use crate::stages::link::ports::{straddle::StraddleRead, write_straddle_records, PortRecord};
use binary_jolt_pcs::advise_large_buffer;
use binary_jolt_tracer::segment::copy_zeroed_bits;
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::stages::link::binary::{self as binary_records, BinaryRecordShape};
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortRecord;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_verifier::VerifierError;
use rayon::prelude::*;
use scatter::{execute_band_jobs, BandJob};
use std::fmt::Display;
use std::sync::Arc;

/// Allocates a demand-zeroed `Arc<[BitsRow]>` advised for 2 MiB transparent
/// huge pages before copying `bits` into its prefix in 2 MiB-aligned chunks,
/// leaving trailing growth sheets untouched.
pub(crate) fn copy_zeroed_bits_advised(bits: &[BitsRow], rows_needed: usize) -> Arc<[BitsRow]> {
    const COPY_CHUNK: usize = 65_536;
    let mut rows = copy_zeroed_bits(&[], rows_needed);
    let dst = Arc::make_mut(&mut rows);
    advise_large_buffer(dst);
    let copy_len = bits.len().min(rows_needed);
    if copy_len < COPY_CHUNK * 2 {
        dst[..copy_len].copy_from_slice(&bits[..copy_len]);
    } else {
        dst[..copy_len]
            .par_chunks_mut(COPY_CHUNK)
            .zip(bits[..copy_len].par_chunks(COPY_CHUNK))
            .for_each(|(out, src)| out.copy_from_slice(src));
    }
    rows
}

/// Preallocated committed-table base rows and whether every family rectangle cell is known zero.
pub(crate) struct PreparedBaseRows {
    pub(crate) rows: Arc<[BitsRow]>,
    pub(crate) rectangles_clear: bool,
}

/// Allocates and populates the native prefix of a fresh committed `BitsRow`
/// table without requiring any `FamilyWitness` records yet, so owned admission
/// can overlap base-row allocation and recoding with family record construction.
pub(crate) fn prepare_base_rows<D: DigitWord>(
    trace: TraceRef<'_, D>,
    descriptor: &FamilyDescriptor,
) -> Result<PreparedBaseRows, BinaryJoltProverError> {
    let rows_needed =
        (1_usize << descriptor.log_T()) << descriptor.placement().log_committed_sheets();
    let view = trace.plane_view();
    let native_rows = view.cycle_count() << view.layout().log_sheets();
    if view.layout() == descriptor.layout() {
        let bits = view.host_bits()?;
        if bits.len() < native_rows {
            return Err(BinaryJoltProverError::RowCount {
                expected: native_rows,
                bits: bits.len(),
                words: view.cycle_count(),
            });
        }
        if native_rows > rows_needed {
            return Err(BinaryJoltProverError::RowCount {
                expected: rows_needed,
                bits: native_rows,
                words: view.cycle_count(),
            });
        }
        let _allocation =
            tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
        let mut rows = copy_zeroed_bits_advised(&bits[..native_rows], rows_needed);
        if view.has_family_columns {
            clear_spare_columns(Arc::make_mut(&mut rows), view.layout(), view.cycle_count());
        }
        return Ok(PreparedBaseRows {
            rows,
            rectangles_clear: view.canonical_rows,
        });
    }
    let _allocation =
        tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
    let rows = trace.native_rows(descriptor.layout(), rows_needed)?;
    Ok(PreparedBaseRows {
        rows,
        rectangles_clear: true,
    })
}

pub(crate) fn failure(reason: impl Display) -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(VerifierError::StageClaimSumcheckFailed {
        stage: "family".to_owned(),
        reason: reason.to_string(),
    })
    .into()
}

impl From<FamilyError> for BinaryJoltProverError {
    fn from(error: FamilyError) -> Self {
        failure(error)
    }
}

/// The RV64M calls of a replayed trace in cycle order: every cycle whose
/// fetched row carries a direct or general multiply mode, with its source
/// words. This diagnostic is separate from BitZ admission.
#[cfg(feature = "test-utils")]
pub fn calls<D: DigitWord>(
    reader: &CycleReader<'_, D>,
) -> Result<Vec<Call>, BinaryJoltProverError> {
    let mut calls = Vec::new();
    if reader.common().layout().configuration().m() {
        for cycle in 0..reader.cycles() {
            let Some(mode @ Mode::Mul(_)) = family_row(reader, cycle).and_then(|row| row.mode)
            else {
                continue;
            };
            let base = reader.parts(cycle)?.base;
            calls.push(Call {
                cycle: cycle as u64,
                mode,
                rs1_value: base.rs1_value,
                rs2_value: base.rs2_value,
            });
        }
    }
    Ok(calls)
}

pub struct TraceCalls {
    records: Arc<ExecutionRecords>,
    carryless: [usize; RecordType::BINARY_CLASSES],
    gf: [usize; RecordType::BINARY_CLASSES],
    bigint_calls: usize,
    pub(crate) bigint_counts: BigintCounts,
    keccak_calls: Vec<(usize, KeccakCall)>,
}

impl TraceCalls {
    pub(crate) fn empty() -> Self {
        Self {
            records: Arc::default(),
            carryless: [0; RecordType::BINARY_CLASSES],
            gf: [0; RecordType::BINARY_CLASSES],
            bigint_calls: 0,
            bigint_counts: [0; BIGINT_CLASSES],
            keccak_calls: Vec::new(),
        }
    }

    pub(crate) fn with_records<D: DigitWord>(
        mut self,
        reader: &CycleReader<'_, D>,
        records: &Arc<ExecutionRecords>,
    ) -> Result<Self, BinaryJoltProverError> {
        if let Some(positions) = reader.common().precompile_cycles() {
            check_record_positions(
                PrecompileStream::Gf,
                positions.gf().par_iter().copied(),
                records
                    .gf
                    .par_iter()
                    .map(|record| (record.cycle, record.class())),
                |flavour| Some(usize::from(flavour)),
            )?;
            check_record_positions(
                PrecompileStream::Carryless,
                positions.carryless().par_iter().copied(),
                records
                    .carryless
                    .par_iter()
                    .map(|record| (record.cycle, record.class())),
                |flavour| Some(usize::from(flavour)),
            )?;
        }
        self.records = Arc::clone(records);
        Ok(self)
    }

    pub(crate) fn check_keccak_records(
        &self,
        records: &[KeccakRecord],
    ) -> Result<(), PrecompileReplayError> {
        check_record_positions(
            PrecompileStream::KeccakCall,
            self.keccak_calls
                .par_iter()
                .map(|&(cycle, call)| (cycle, call as u8)),
            records
                .par_iter()
                .map(|record| (record.cycle as u64, record.flags)),
            |flavour| std::array::from_fn(|index| index == usize::from(flavour)),
        )
    }

    /// Counts Xbigint classes while matching the key's Keccak calls to their trace rows.
    pub(crate) fn with_ports<D: DigitWord>(
        mut self,
        reader: &CycleReader<'_, D>,
        ports: &[PortCycle],
    ) -> Result<Self, BinaryJoltProverError> {
        let mut calls = Vec::new();
        for port in ports {
            match port.call {
                PortCall::Keccak(flavour) => calls.push((port.cycle, flavour)),
                PortCall::Bigint(flavour) => self.bigint_counts[usize::from(flavour.index())] += 1,
            }
        }
        let rows = reader
            .common()
            .precompile_cycles()
            .map_or(&[][..], |rows| rows.keccak_calls());
        let mismatch = calls
            .iter()
            .zip(rows)
            .position(|(&(port, _), &row)| port != row)
            .or_else(|| (calls.len() != rows.len()).then_some(calls.len().min(rows.len())));
        if let Some(at) = mismatch {
            let cycle = rows
                .get(at)
                .copied()
                .or_else(|| calls.get(at).map(|&(cycle, _)| cycle))
                .unwrap_or_default();
            return Err(PrecompileReplayError::Row {
                stream: PrecompileStream::KeccakCall,
                cycle,
            }
            .into());
        }
        self.keccak_calls = calls;
        Ok(self)
    }
}

/// Read the precompile cycle records for test and benchmark diagnostics.
#[cfg(feature = "test-utils")]
pub fn scan<D: DigitWord>(
    reader: &CycleReader<'_, D>,
) -> Result<TraceCalls, BinaryJoltProverError> {
    let calls = scan_cycles(reader)?;
    match reader.common().precompile_records {
        Some(records) => calls.with_records(reader, records),
        None => Ok(calls),
    }
}

fn family_row<'a, D: DigitWord>(
    reader: &CycleReader<'a, D>,
    cycle: usize,
) -> Option<&'a BytecodeRow> {
    reader
        .branch_fetch(cycle)
        .and_then(|(index, _)| usize::try_from(index).ok())
        .and_then(|index| reader.common().bytecode().rows().get(index))
}

fn check_record_positions<T: Send + Eq>(
    stream: PrecompileStream,
    positions: impl IndexedParallelIterator<Item = (usize, u8)>,
    records: impl IndexedParallelIterator<Item = (u64, T)>,
    expected: impl Fn(u8) -> T + Send + Sync,
) -> Result<(), PrecompileReplayError> {
    if positions.len() != records.len() {
        return Err(PrecompileReplayError::Coverage {
            stream,
            expected: positions.len(),
            found: records.len(),
        });
    }
    match positions
        .zip(records)
        .find_first(|((cycle, flavour), (actual, class))| {
            *actual != *cycle as u64 || *class != expected(*flavour)
        }) {
        Some(((cycle, _), _)) => Err(PrecompileReplayError::Row { stream, cycle }),
        None => Ok(()),
    }
}

fn check_order<T: Sync>(
    stream: PrecompileStream,
    records: &[T],
    cycle: impl Fn(&T) -> usize + Sync,
) -> Result<(), PrecompileReplayError> {
    match records
        .par_windows(2)
        .find_first(|pair| matches!(pair, [previous, next] if cycle(next) <= cycle(previous)))
    {
        Some([previous, next]) => Err(PrecompileReplayError::Order {
            stream,
            previous: cycle(previous),
            cycle: cycle(next),
        }),
        _ => Ok(()),
    }
}

/// `check` over `items` in parallel; the error of the first failing item in order.
fn first_failure<T: Sync, E: Send>(
    items: &[T],
    check: impl Fn(&T) -> Result<(), E> + Sync + Send,
) -> Result<(), E> {
    items
        .par_iter()
        .map(check)
        .find_map_first(Result::err)
        .map_or(Ok(()), Err)
}

fn check_carryless_rows<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    positions: &[(usize, u8)],
) -> Result<(), PrecompileReplayError> {
    first_failure(positions, |&(cycle, flavour)| {
        if family_row(reader, cycle).and_then(|row| row.mode) != Some(Mode::Cl(flavour)) {
            return Err(PrecompileReplayError::Row {
                stream: PrecompileStream::Carryless,
                cycle,
            });
        }
        Ok(())
    })
}

fn check_port_order(
    call_stream: PrecompileStream,
    lane_stream: PrecompileStream,
    positions: &[usize],
    lanes: &[(usize, u16)],
) -> Result<(), PrecompileReplayError> {
    check_order(call_stream, positions, |&cycle| cycle)?;
    check_order(lane_stream, lanes, |&(cycle, _)| cycle)
}

fn check_port_rows<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    family: MemoryFamily,
    call_stream: PrecompileStream,
    lane_stream: PrecompileStream,
    positions: &[usize],
    lanes: &[(usize, u16)],
) -> Result<(), PrecompileReplayError> {
    first_failure(positions, |&cycle| {
        let found = family_row(reader, cycle).and_then(|row| row.call);
        if found.is_some_and(|call| call.kind() == family) {
            Ok(())
        } else {
            Err(PrecompileReplayError::Row {
                stream: call_stream,
                cycle,
            })
        }
    })?;
    first_failure(lanes, |&(cycle, tag)| {
        let found = family_row(reader, cycle).and_then(|row| row.tag);
        if found.is_some_and(|found| found.family == family.kind() && found.tag == tag) {
            Ok(())
        } else {
            Err(PrecompileReplayError::Row {
                stream: lane_stream,
                cycle,
            })
        }
    })
}

/// Checks the retained positions and counts against the fetched rows.
pub(crate) fn scan_cycles<D: DigitWord>(
    reader: &CycleReader<'_, D>,
) -> Result<TraceCalls, BinaryJoltProverError> {
    let mut calls = TraceCalls::empty();
    let common = reader.common();
    let config = common.layout().configuration();
    if !(config.zbc() || config.xgf128()) {
        return Ok(calls);
    }
    let records = common
        .precompile_cycles()
        .ok_or(PrecompileReplayError::Missing)?;
    let gf = PrecompileStream::Gf;
    let carryless = PrecompileStream::Carryless;
    let keccak_call = PrecompileStream::KeccakCall;
    let keccak_lane = PrecompileStream::KeccakLane;
    let bigint_call = PrecompileStream::BigintCall;
    let bigint_lane = PrecompileStream::BigintLane;
    check_order(PrecompileStream::Advice, records.advice(), |&cycle| cycle)?;
    check_order(gf, records.gf(), |&(cycle, _)| cycle)?;
    check_order(carryless, records.carryless(), |&(cycle, _)| cycle)?;
    check_port_order(
        keccak_call,
        keccak_lane,
        records.keccak_calls(),
        records.keccak_lanes(),
    )?;
    check_port_order(
        bigint_call,
        bigint_lane,
        records.bigint_calls(),
        records.bigint_lanes(),
    )?;

    first_failure(records.gf(), |&(cycle, flavour)| {
        if family_row(reader, cycle).and_then(|row| row.mode) != Some(Mode::Gf(flavour)) {
            return Err(PrecompileReplayError::Row { stream: gf, cycle });
        }
        Ok(())
    })?;
    records.check_coverage()?;
    check_carryless_rows(reader, records.carryless())?;
    calls.gf = counts::binary_counts(records.gf());
    calls.carryless = counts::binary_counts(records.carryless());
    for (family, call_stream, lane_stream, positions, lanes) in [
        (
            MemoryFamily::Keccak,
            keccak_call,
            keccak_lane,
            records.keccak_calls(),
            records.keccak_lanes(),
        ),
        (
            MemoryFamily::Bigint,
            bigint_call,
            bigint_lane,
            records.bigint_calls(),
            records.bigint_lanes(),
        ),
    ] {
        check_port_rows(reader, family, call_stream, lane_stream, positions, lanes)?;
    }
    calls.bigint_calls = records.bigint_calls().len();
    Ok(calls)
}

/// Binary and Keccak records plus the retained integer advice used by placement.
#[derive(Clone, Debug)]
pub struct FamilyWitness {
    binary: Vec<BinaryRecordTable>,
    /// The `2^{m_K}` Keccak port records of a port key, padded.
    keccak_port: [Option<Arc<[KeccakPortRecord]>>; 2],
    pub(crate) straddles: [Arc<Vec<PortRecord>>; 2],
    pub(crate) straddle_reads: [Arc<Vec<StraddleRead>>; 2],
    pub(crate) straddle_witness: Option<Arc<BinaryJoltWitness>>,
    integer: Option<Arc<IntegerRecords>>,
    bigint: Option<BigintRecordSource>,
}

impl PartialEq for FamilyWitness {
    fn eq(&self, other: &Self) -> bool {
        self.binary == other.binary
            && self.keccak_port == other.keccak_port
            && self.straddles == other.straddles
            && self.straddle_reads == other.straddle_reads
            && self.integer == other.integer
            && self.bigint == other.bigint
            && match (&self.straddle_witness, &other.straddle_witness) {
                (Some(a), Some(b)) => a.id.same(&b.id),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for FamilyWitness {}

#[derive(Clone, Debug)]
pub struct ResidentBigintSource {
    counts: BigintCounts,
    bridge: Arc<dyn ResidentBigintBridge>,
}

impl ResidentBigintSource {
    pub fn new(counts: BigintCounts, bridge: Arc<dyn ResidentBigintBridge>) -> Self {
        Self { counts, bridge }
    }

    pub fn counts(&self) -> BigintCounts {
        self.counts
    }

    pub fn bridge(&self) -> &Arc<dyn ResidentBigintBridge> {
        &self.bridge
    }
}

impl PartialEq for ResidentBigintSource {
    fn eq(&self, other: &Self) -> bool {
        self.counts == other.counts && Arc::ptr_eq(&self.bridge, &other.bridge)
    }
}

impl Eq for ResidentBigintSource {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BigintRecordSource {
    Host(Box<BigintRecords>),
    Resident(ResidentBigintSource),
}

#[derive(Clone, Debug)]
pub(crate) struct BigintRecords {
    pub rows: [BigintRows; BIGINT_CLASSES],
    pub pointers: [Vec<usize>; BIGINT_CLASSES],
    pub witness: Arc<BinaryJoltWitness>,
}

impl BigintRecords {
    pub fn counts(&self) -> BigintCounts {
        self.rows.each_ref().map(|rows| rows.len() as u64)
    }
}

impl PartialEq for BigintRecords {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.pointers == other.pointers
            && Arc::ptr_eq(&self.witness, &other.witness)
    }
}

impl Eq for BigintRecords {}

/// Borrowed host-staged Xbigint class rows, cycle pointers, and trace witness.
pub struct HostBigintView<'a> {
    pub rows: &'a [BigintRows; BIGINT_CLASSES],
    pub pointers: &'a [Vec<usize>; BIGINT_CLASSES],
    pub witness: &'a BinaryJoltWitness,
}

impl FamilyWitness {
    pub(crate) fn with_bigint_source(
        family: Option<Self>,
        bigint: Option<BigintRecordSource>,
        integer: Option<Arc<IntegerRecords>>,
    ) -> Option<Self> {
        if family.is_none() && bigint.is_none() && integer.is_none() {
            return None;
        }
        let mut family = family.unwrap_or_else(|| Self {
            binary: Vec::new(),
            keccak_port: [None, None],
            straddles: Default::default(),
            straddle_reads: Default::default(),
            straddle_witness: None,
            integer: None,
            bigint: None,
        });
        family.bigint = bigint;
        family.integer = integer;
        Some(family)
    }

    pub fn with_resident_bigint(
        family: Option<Self>,
        resident: ResidentBigintSource,
        integer: Option<Arc<IntegerRecords>>,
    ) -> Self {
        let mut family = family.unwrap_or_else(|| Self {
            binary: Vec::new(),
            keccak_port: [None, None],
            straddles: Default::default(),
            straddle_reads: Default::default(),
            straddle_witness: None,
            integer: None,
            bigint: None,
        });
        family.bigint = Some(BigintRecordSource::Resident(resident));
        if integer.is_some() {
            family.integer = integer;
        }
        family
    }

    pub(crate) fn bigint_records(&self) -> Option<&BigintRecords> {
        match self.bigint_source()? {
            BigintRecordSource::Host(records) => Some(records),
            BigintRecordSource::Resident(_) => None,
        }
    }

    /// Host Xbigint class rows and cycle pointers when the family carries a
    /// host-staged Xbigint record source.
    pub fn host_bigint_rows_and_pointers(&self) -> Option<HostBigintView<'_>> {
        let records = self.bigint_records()?;
        Some(HostBigintView {
            rows: &records.rows,
            pointers: &records.pointers,
            witness: records.witness.as_ref(),
        })
    }

    /// Host integer (`M`) record buckets carried by this family witness, if any.
    pub fn host_integer_records(&self) -> Option<&IntegerRecords> {
        self.integer.as_deref()
    }

    /// Gathers canonical `M` catalog records for `op` directly from the witness
    /// paired with host-staged Xbigint records.
    pub fn gather_host_integer_records(
        &self,
        op: MOpcode,
        out: &mut [Record],
    ) -> Result<(), IntegerWitnessError> {
        let m_records = self
            .integer
            .as_deref()
            .ok_or(IntegerWitnessError::MissingRecords)?;
        let witness = self
            .bigint_records()
            .map(|r| r.witness.as_ref())
            .ok_or(IntegerWitnessError::MissingRecords)?;
        match &witness.trace {
            WitnessTrace::Narrow(narrow) => {
                let reader = CycleReader::new(witness.view(), &narrow.trace);
                m_records.gather_records(op, 0, &reader, out)
            }
            WitnessTrace::Wide(wide) => {
                let reader = CycleReader::new(witness.view(), &wide.trace);
                m_records.gather_records(op, 0, &reader, out)
            }
        }
    }

    /// A port key's padded Keccak port records.
    pub(crate) fn keccak_port_records(
        &self,
        partition: KeccakPartition,
    ) -> Option<&[KeccakPortRecord]> {
        self.keccak_port[partition.index()].as_deref()
    }

    pub(crate) fn bigint_source(&self) -> Option<&BigintRecordSource> {
        self.bigint.as_ref()
    }

    pub(crate) fn detach_bigint_bits(&mut self) {
        if let Some(BigintRecordSource::Host(records)) = &mut self.bigint {
            let retained = Arc::make_mut(&mut records.witness);
            let _ = retained.bits.take_backing();
        }
        if let Some(straddle_witness) = &mut self.straddle_witness {
            let retained = Arc::make_mut(straddle_witness);
            let _ = retained.bits.take_backing();
        }
    }

    pub(crate) fn bind_bigint_witness(&mut self, witness: &BinaryJoltWitness) {
        let rebind = |retained: &mut BinaryJoltWitness| {
            retained.layout = witness.layout.clone();
            retained.bits = witness.bits.clone();
            retained.trace = witness.trace.clone();
            retained.id = witness.id.clone();
        };
        if let Some(BigintRecordSource::Host(records)) = &mut self.bigint {
            rebind(Arc::make_mut(&mut records.witness));
        }
        if let Some(straddle_witness) = &mut self.straddle_witness {
            rebind(Arc::make_mut(straddle_witness));
        }
    }

    pub(crate) fn integer_records(&self) -> Option<&Arc<IntegerRecords>> {
        self.integer.as_ref()
    }

    pub(crate) fn with_integer_records(mut self, records: Arc<IntegerRecords>) -> Self {
        self.integer = Some(records);
        self
    }

    pub fn binary_tables(&self) -> &[BinaryRecordTable] {
        &self.binary
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn binary_tables_mut(&mut self) -> &mut [BinaryRecordTable] {
        &mut self.binary
    }

    pub(crate) fn is_noop_for(&self, descriptor: &FamilyDescriptor) -> bool {
        let no_integer = match descriptor.integer_placement() {
            Some(placement) => {
                placement.pointer().is_none()
                    && self
                        .integer
                        .as_ref()
                        .is_some_and(|records| records.is_empty())
            }
            None => true,
        };
        no_integer
            && self.bigint_records().is_none()
            && descriptor.binary().is_empty()
            && descriptor.keccak_ports().is_empty()
            && self.straddles.iter().all(|records| records.is_empty())
    }

    /// The committed table: the trace sheet `bits`, grown with zero rows to
    /// the placement's `P_C` sheets, with both families' records written by
    /// the owner at the placement's rectangles.
    pub fn committed_rows(
        &self,
        bits: &[BitsRow],
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        let placement = descriptor.placement();
        let rows_needed = (1usize << descriptor.log_T()) << placement.log_committed_sheets();
        if bits.len() > rows_needed {
            return Err(failure(
                "the trace sheet is taller than the committed table",
            ));
        }
        let allocation =
            tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
        let rows = copy_zeroed_bits_advised(bits, rows_needed);
        drop(allocation);
        self.write_committed_rows(rows, descriptor, false)
    }

    /// Builds native trace rows (plus any retained M advice) for a resident
    /// bigint admission without scattering host bigint records.
    pub(crate) fn resident_native_trace<D: DigitWord>(
        &self,
        trace: TraceRef<'_, D>,
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let rows_needed =
            (1usize << descriptor.log_T()) << descriptor.placement().log_committed_sheets();
        let view = trace.plane_view();
        let rectangles_clear = view.layout() != descriptor.layout() || view.canonical_rows;
        let mut rows = trace.native_rows(descriptor.layout(), rows_needed)?;
        self.write_integer_records(Arc::make_mut(&mut rows), descriptor, rectangles_clear)?;
        Ok(rows)
    }

    pub(crate) fn committed_trace<D: DigitWord>(
        &self,
        trace: TraceRef<'_, D>,
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        let rows_needed =
            (1usize << descriptor.log_T()) << descriptor.placement().log_committed_sheets();
        let view = trace.plane_view();
        if view.layout() == descriptor.layout() {
            if !view.has_family_columns && self.is_noop_for(descriptor) {
                if let Ok(backing) = view.bits.host() {
                    if backing.len() == rows_needed {
                        return Ok(Arc::clone(backing));
                    }
                }
            }
            let bits = view.host_bits()?;
            if bits.len() > rows_needed {
                return Err(BinaryJoltProverError::RowCount {
                    expected: rows_needed,
                    bits: bits.len(),
                    words: view.cycle_count(),
                });
            }
            let allocation =
                tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
            let mut rows = copy_zeroed_bits_advised(bits, rows_needed);
            if view.has_family_columns {
                clear_spare_columns(Arc::make_mut(&mut rows), view.layout(), view.cycle_count());
            }
            drop(allocation);
            return self.write_committed_rows(rows, descriptor, view.canonical_rows);
        }
        let allocation =
            tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
        let rows = trace.native_rows(descriptor.layout(), rows_needed)?;
        drop(allocation);
        self.write_committed_rows(rows, descriptor, true)
    }

    /// Reuses a uniquely owned witness `BitsRow` slab in place when its row
    /// count already matches the committed table, falling back to allocating
    /// only on sheet growth or shared `Arc` backing.
    pub(crate) fn committed_trace_owned<D: DigitWord>(
        &self,
        trace: TraceRef<'_, D>,
        mut owned: Arc<[BitsRow]>,
        canonical_rows: bool,
        has_family_columns: bool,
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        let rows_needed =
            (1usize << descriptor.log_T()) << descriptor.placement().log_committed_sheets();
        let view = trace.plane_view();
        let native_rows = view.cycle_count() << view.layout().log_sheets();
        if owned.len() < native_rows {
            return Err(BinaryJoltProverError::RowCount {
                expected: native_rows,
                bits: owned.len(),
                words: view.cycle_count(),
            });
        }
        let same_layout = view.layout() == descriptor.layout();
        let rectangles_clear = !same_layout || canonical_rows;
        if same_layout {
            if native_rows > rows_needed {
                return Err(BinaryJoltProverError::RowCount {
                    expected: rows_needed,
                    bits: native_rows,
                    words: view.cycle_count(),
                });
            }
            if !has_family_columns && self.is_noop_for(descriptor) && owned.len() == rows_needed {
                return Ok(owned);
            }
        }
        if owned.len() == rows_needed {
            if let Some(slice) = Arc::get_mut(&mut owned) {
                if same_layout {
                    if has_family_columns {
                        clear_spare_columns(slice, view.layout(), view.cycle_count());
                    }
                } else {
                    trace.recode_in_place(descriptor.layout(), slice, canonical_rows)?;
                }
                return self.write_committed_rows(owned, descriptor, rectangles_clear);
            }
        }
        let rows = if same_layout {
            let bits = &owned[..native_rows];
            let allocation =
                tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
            let mut rows = copy_zeroed_bits_advised(bits, rows_needed);
            if has_family_columns {
                clear_spare_columns(Arc::make_mut(&mut rows), view.layout(), view.cycle_count());
            }
            drop(allocation);
            rows
        } else {
            let borrowed = trace.with_borrowed_bits(
                &owned,
                native_rows,
                canonical_rows,
                has_family_columns,
            )?;
            let allocation =
                tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
            let rows = borrowed.native_rows(descriptor.layout(), rows_needed)?;
            drop(allocation);
            rows
        };
        drop(owned);
        self.write_committed_rows(rows, descriptor, rectangles_clear)
    }

    fn write_integer_records(
        &self,
        values: &mut [BitsRow],
        descriptor: &FamilyDescriptor,
        rectangles_clear: bool,
    ) -> Result<(), BinaryJoltProverError> {
        let Some(placement) = descriptor.integer_placement() else {
            return Ok(());
        };
        let records = self
            .integer
            .as_ref()
            .ok_or_else(|| failure("missing BitZ records"))?;
        if placement.pointer().is_some() {
            if rectangles_clear {
                crate::bitz::placement::write_retained_cleared(values, placement, records)
            } else {
                crate::bitz::placement::write_retained(values, placement, records)
            }
            .map_err(failure)?;
        } else if !records.is_empty() {
            return Err(failure("undeclared BitZ records"));
        }
        Ok(())
    }

    fn prepare_bitz_jobs<'a>(
        &'a self,
        total_rows: usize,
        descriptor: &'a FamilyDescriptor,
    ) -> Result<Vec<BandJob<'a>>, BinaryJoltProverError> {
        let mut jobs = Vec::new();
        if let Some(placement) = descriptor.integer_placement() {
            let records = self
                .integer
                .as_ref()
                .ok_or_else(|| failure("missing BitZ records"))?;
            if placement.pointer().is_some() {
                crate::bitz::placement::collect_retained_cleared_jobs(
                    total_rows, placement, records, &mut jobs,
                )
                .map_err(failure)?;
            } else if !records.is_empty() {
                return Err(failure("undeclared BitZ records"));
            }
        }
        Ok(jobs)
    }

    fn prepare_bigint_jobs<'a>(
        &'a self,
        total_rows: usize,
        descriptor: &'a FamilyDescriptor,
    ) -> Result<Vec<BandJob<'a>>, BinaryJoltProverError> {
        let mut jobs = Vec::new();
        match self.bigint_source() {
            Some(BigintRecordSource::Host(records)) => {
                let placement = descriptor
                    .bigint_placement()
                    .ok_or_else(|| failure("missing bigint placement"))?;
                crate::prover::bigint::collect_jobs(total_rows, placement, records, &mut jobs)?;
            }
            Some(BigintRecordSource::Resident(_)) => {
                return Err(failure(
                    "resident bigint records cannot scatter through host witness",
                ));
            }
            None => {}
        }
        Ok(jobs)
    }

    fn prepare_binary_jobs<'a>(
        &'a self,
        total_rows: usize,
        descriptor: &'a FamilyDescriptor,
        shapes: &[BinaryRecordShape],
        rectangles_clear: bool,
    ) -> Result<(Vec<BandJob<'a>>, Vec<usize>), BinaryJoltProverError> {
        let mut jobs = Vec::new();
        let mut fallback = Vec::new();
        for (idx, ((family, table), shape)) in descriptor
            .binary()
            .iter()
            .zip(&self.binary)
            .zip(shapes)
            .enumerate()
        {
            if !table
                .collect_jobs(
                    total_rows,
                    shape,
                    &family.rects,
                    rectangles_clear,
                    &mut jobs,
                )
                .map_err(failure)?
            {
                fallback.push(idx);
            }
        }
        Ok((jobs, fallback))
    }

    fn prepare_keccak_jobs<'a>(
        &'a self,
        total_rows: usize,
        descriptor: &'a FamilyDescriptor,
    ) -> Result<Vec<BandJob<'a>>, BinaryJoltProverError> {
        let mut jobs = Vec::new();
        for family in descriptor.keccak_ports() {
            let records = self
                .keccak_port_records(family.shape.partition())
                .ok_or_else(|| failure("missing Keccak partition records"))?;
            keccak_port::collect_jobs(total_rows, &family.shape, &family.rects, records, &mut jobs)
                .map_err(failure)?;
        }
        Ok(jobs)
    }

    fn prepare_straddle_jobs<'a>(
        &'a self,
        total_rows: usize,
        descriptor: &FamilyDescriptor,
    ) -> Result<Vec<BandJob<'a>>, BinaryJoltProverError> {
        let mut jobs = Vec::new();
        if self.straddles.iter().any(|records| !records.is_empty()) {
            write_straddle_records(total_rows, descriptor, &self.straddles, &mut jobs)?;
        }
        Ok(jobs)
    }

    /// Scatters family records into a preallocated base `BitsRow` table produced by
    /// [`prepare_base_rows`].
    pub(crate) fn write_committed_rows_traced(
        &self,
        rows: Arc<[BitsRow]>,
        descriptor: &FamilyDescriptor,
        rectangles_clear: bool,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        self.write_committed_rows(rows, descriptor, rectangles_clear)
    }

    fn write_committed_rows(
        &self,
        mut rows: Arc<[BitsRow]>,
        descriptor: &FamilyDescriptor,
        rectangles_clear: bool,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let values = Arc::make_mut(&mut rows);
        let total_rows = values.len();
        if !rectangles_clear {
            self.write_integer_records(values, descriptor, false)?;
        }
        let prepare = tracing::info_span!("mext.witness.committed_rows.prepare").entered();
        let shapes = binary_records::shapes(descriptor).map_err(BinaryJoltVerifierError::from)?;
        let mut bitz_res = Ok(Vec::new());
        let mut bigint_res = Ok(Vec::new());
        let mut keccak_res = Ok(Vec::new());
        let mut straddle_res = Ok(Vec::new());
        // Keep binary job prep on the calling thread so mext.binary.write keeps its parent span.
        let binary_res = rayon::in_place_scope(|scope| {
            if rectangles_clear {
                scope.spawn(|_| bitz_res = self.prepare_bitz_jobs(total_rows, descriptor));
            }
            scope.spawn(|_| bigint_res = self.prepare_bigint_jobs(total_rows, descriptor));
            scope.spawn(|_| keccak_res = self.prepare_keccak_jobs(total_rows, descriptor));
            scope.spawn(|_| straddle_res = self.prepare_straddle_jobs(total_rows, descriptor));
            self.prepare_binary_jobs(total_rows, descriptor, &shapes, rectangles_clear)
        });
        let mut jobs = bitz_res?;
        jobs.extend(bigint_res?);
        let (binary_jobs, binary_fallback) = binary_res?;
        jobs.extend(binary_jobs);
        jobs.extend(keccak_res?);
        jobs.extend(straddle_res?);
        drop(prepare);

        execute_band_jobs(values, &jobs)?;
        for idx in binary_fallback {
            if let (Some(family), Some(table), Some(shape)) = (
                descriptor.binary().get(idx),
                self.binary.get(idx),
                shapes.get(idx),
            ) {
                table.write(values, shape, &family.rects).map_err(failure)?;
            }
        }
        let _share = tracing::info_span!("mext.witness.committed_rows.share").entered();
        Ok(rows)
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "fixture construction must succeed")]
mod tests {
    use super::*;
    use crate::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_verifier::{program::ProgramMode, whir::WhirBits};

    // keep: (b) detaching family bits releases straddle_witness so owned admission reuses the BitsRow slab in place
    #[test]
    fn detach_and_rebind_releases_straddle_witness_bits() {
        let configuration = Configuration::RV64I.with(Addon::Zicclsm);
        let words = vec![0x0010_0093, 0x0000_006f];
        let (_, _, mut witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::CountingLoop,
            8,
            words,
            1,
            ProgramMode::Public,
            configuration,
        );
        let fresh: Arc<[BitsRow]> = witness.bits().to_vec().into();
        witness.bits.restore(fresh, true, false);
        assert_eq!(Arc::strong_count(witness.bits()), 1);

        let mut family = FamilyWitness {
            binary: Vec::new(),
            keccak_port: [None, None],
            straddles: Default::default(),
            straddle_reads: Default::default(),
            straddle_witness: Some(Arc::new(witness.clone())),
            integer: None,
            bigint: None,
        };
        assert_eq!(Arc::strong_count(witness.bits()), 2);

        family.detach_bigint_bits();
        assert_eq!(Arc::strong_count(witness.bits()), 1);

        let replacement: Arc<[BitsRow]> = witness.bits().to_vec().into();
        witness.bits.restore(Arc::clone(&replacement), true, true);
        witness.id = witness.id.renewed();
        family.bind_bigint_witness(&witness);
        let rebound = family.straddle_witness.as_deref().unwrap();
        assert!(Arc::ptr_eq(rebound.bits(), &replacement));
        assert!(rebound.id.same(&witness.id));
    }
}
