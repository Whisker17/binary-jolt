//! Staged integer front, with the native G1/G2 closing batches.

mod arithmetic;
mod outer;
use binary_jolt_transcript::schedule::Output;

#[cfg(not(target_os = "zkvm"))]
use crate::stages::link::keccak::framework::KeccakChain;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::grinding::VectorProver;

#[cfg(not(target_os = "zkvm"))]
pub(crate) type ChainInput<'a, 'p> = Option<(&'a mut KeccakChain<'p>, &'a mut VectorProver)>;

use super::auxiliary::reduce::{evaluate_terms, ReductionPlan};
use super::auxiliary::{self, AuxProverCommitted, AuxProverPending};
use super::exponent::{self, BitzProof, BitzWitness};
use super::piop;
use super::sparse;
use super::witness::source::{NativeRecords, RecordSource};
use super::witness::{
    build_prepared, splits, BuiltRecords, BuiltWitness, PackedArithmeticView, PackedLogical,
    WitnessError,
};
use crate::bitz::piop::BigintRows;
#[cfg(feature = "test-utils")]
use crate::bitz::piop::Witness;
use crate::error::BinaryJoltProverError;
use crate::integer::IntegerRecords;
use crate::plane::{BinaryJoltWitness, CycleReader, DigitWord, WitnessTrace};
#[cfg(all(test, feature = "test-utils", not(target_os = "zkvm")))]
use crate::prover::backend::CpuBackend;
use crate::prover::backend::ProvingBackend;
use crate::stages::hosted::{HostedOutcome, HostedProver};
use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::bitz::bridge::weights::TableBits;
use binary_jolt_verifier::bitz::exponent::claims::TensorTerm;
use binary_jolt_verifier::bitz::exponent::PublicInput;
use binary_jolt_verifier::bitz::leaves::{
    combine, query_tensor, AuxiliaryEndpoint, BoundLeaves, BoundPiece, CompiledLeaves,
    NormalizedLeaves, PieceClass, PieceWeight,
};
use binary_jolt_verifier::bitz::piop::{IntegerLayout, PiopProof, BIGINT_CLASSES};
use binary_jolt_verifier::bitz::plan::{BitzPlan, BitzVersion};
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::bitz::prime;
use binary_jolt_verifier::bitz::proof::{ArithmeticProof, AuxiliaryProof};
use binary_jolt_verifier::bitz::sparse::{SparseGeometry, SparsePrologue};
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use binary_jolt_verifier::{commitment::BitsCommitmentScheme, statement::CheckedInputs};
use jolt_field::F128;
use std::any::Any;
use std::cell::RefCell;
use std::error::Error;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::{Arc, OnceLock};

#[cfg(feature = "test-utils")]
pub use crate::prover::execution::bridged::{prove_with_integer, prove_with_integer_transcript};

/// The arithmetic front's auxiliary root and its state for reduction and opening.
pub enum AuxiliaryCommitted {
    /// The encoded commitment and its CPU prover state.
    #[non_exhaustive]
    Cpu(Vec<u8>, Box<AuxProverCommitted>),
    /// The outer reduction and the opening borrow the same committed device rows.
    Resident {
        commitment: Vec<u8>,
        state: BitzAuxiliaryState,
        member: ResidentMember,
    },
    /// The encoded root, rows for the hosted reduction and backend opening state.
    Device {
        commitment: Vec<u8>,
        state: BitzAuxiliaryState,
        rows: Arc<[[u64; 4]]>,
    },
}

/// Builds a hosted member after the prover has drawn the ordered claim weights.
pub type ResidentMember = Box<
    dyn Fn(
            &AuxSource,
            &[AuxiliaryEndpoint],
            &[F128],
            F128,
        ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError>
        + Send
        + Sync,
>;

/// Owned device state carried between BitZ stages in a single proof.
pub type BitzAuxiliaryState = Box<dyn Any + Send + Sync>;

enum AuxiliaryPending {
    Cpu(Box<AuxProverPending>),
    Device(BitzAuxiliaryState, Box<ColumnsClaim>),
}

/// Pre-q witness input and the completed arithmetic messages of one execution.
pub struct IntegerSlot {
    pub(crate) witness: Option<BinaryJoltWitness>,
    pub(crate) built: RefCell<Option<BuiltWitness>>,
}

impl IntegerSlot {
    /// The execution witness, when the input was built from native records.
    pub fn witness(&self) -> Option<&BinaryJoltWitness> {
        self.witness.as_ref()
    }

    /// Whether the prepared token can supply native records to a device.
    pub fn has_native_arithmetic(&self) -> bool {
        self.witness()
            .and_then(BinaryJoltWitness::integer_records)
            .is_some()
            && self
                .built
                .borrow()
                .as_ref()
                .is_none_or(|built| matches!(built.records, BuiltRecords::Native))
    }

    /// Checks the raw input before a device packs its own logical witness.
    pub fn native_witness(
        &self,
        prepared: &PreparedInteger,
    ) -> Result<&BinaryJoltWitness, BinaryJoltProverError> {
        let witness = self.witness().ok_or_else(shape)?;
        let layout = prepared.layout().ok_or_else(shape)?;
        if !self.has_native_arithmetic() {
            return Err(shape());
        }
        super::witness::check_prepared_counts(layout, &witness.counts()).map_err(error)?;
        if self
            .built
            .take()
            .is_some_and(|built| built.logical.layout() != layout)
        {
            return Err(shape());
        }
        Ok(witness)
    }

    /// Reads live records without deriving their logical bit views on the host.
    pub fn read_native_records(
        witness: &BinaryJoltWitness,
        opcode: MOpcode,
        start: usize,
        out: &mut [Record],
    ) -> Result<(), WitnessError> {
        witness.fill_records(opcode, start, out)
    }

    /// Takes the prepared logical witness for a backend that has admitted the
    /// native integer layout. The view cannot outlive this call.
    pub fn with_native_arithmetic<R>(
        &self,
        prepared: &PreparedInteger,
        prove: impl FnOnce(PreparedArithmeticView<'_>) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let witness = self.witness().ok_or_else(shape)?;
        let records = witness.integer_records().ok_or_else(shape)?;
        let layout = prepared.layout().ok_or_else(shape)?;
        let built = self.built.take();
        fn with_reader<D: DigitWord, R>(
            reader: &CycleReader<'_, D>,
            records: &IntegerRecords,
            layout: &IntegerLayout,
            built: Option<BuiltWitness>,
            prove: impl FnOnce(PreparedArithmeticView<'_>) -> Result<R, BinaryJoltProverError>,
        ) -> Result<R, BinaryJoltProverError> {
            let logical = match built {
                Some(BuiltWitness {
                    logical,
                    records: BuiltRecords::Native,
                }) => logical,
                #[cfg(feature = "test-utils")]
                Some(_) => return Err(shape()),
                None => tracing::info_span!("bitz.witness")
                    .in_scope(|| build_prepared(records, reader, layout))
                    .map_err(error)?,
            };
            if logical.layout() != layout {
                return Err(shape());
            }
            let source = NativeRecords { records, reader };
            let view = PackedArithmeticView::new(&logical, &source).map_err(error)?;
            prove(PreparedArithmeticView { view, records })
        }
        match &witness.trace {
            WitnessTrace::Narrow(narrow) => with_reader(
                &CycleReader::new(witness.view(), &narrow.trace),
                records,
                layout,
                built,
                prove,
            ),
            WitnessTrace::Wide(wide) => with_reader(
                &CycleReader::new(witness.view(), &wide.trace),
                records,
                layout,
                built,
                prove,
            ),
        }
    }
}

/// Borrowed native witness input to the integer arithmetic backend.
pub struct PreparedArithmeticView<'a> {
    view: PackedArithmeticView<'a>,
    records: &'a IntegerRecords,
}

impl PreparedArithmeticView<'_> {
    pub fn cycles(&self, opcode: MOpcode) -> &[u32] {
        self.records.cycles(opcode)
    }

    pub fn records(
        &self,
        opcode: MOpcode,
        start: usize,
        output: &mut [Record],
    ) -> Result<(), WitnessError> {
        self.view.records.fill_records(opcode, start, output)
    }

    /// Packs the live logical bits in record order for compact device ingress.
    pub fn compact_records(&self, opcode: MOpcode) -> Result<Vec<u8>, WitnessError> {
        let class = opcode.class();
        let stride = class.logical_bits().div_ceil(8) as usize;
        let count = self.cycles(opcode).len();
        let mut packed = Vec::with_capacity(count.checked_mul(stride).ok_or(WitnessError::Shape)?);
        let mut records = [opcode.dummy(); 256];
        for start in (0..count).step_by(records.len()) {
            let len = (count - start).min(records.len());
            self.records(opcode, start, &mut records[..len])?;
            for record in &records[..len] {
                packed.extend(
                    piop::witness::logical_words(class, record)
                        .into_iter()
                        .flat_map(u64::to_le_bytes)
                        .take(stride),
                );
            }
        }
        Ok(packed)
    }

    /// Copies a byte range of the live compact records in class-local rank order.
    pub fn copy_compact_logical(
        &self,
        opcode: MOpcode,
        start: usize,
        output: &mut [u8],
    ) -> Result<(), WitnessError> {
        self.view
            .logical
            .copy_compact(opcode, self.cycles(opcode).len(), start, output)
    }

    pub fn splits(
        &self,
        compiled: &CompiledLeaves,
        auxiliary: impl Fn(usize, &[&TensorTerm]) -> Result<Vec<F128>, BinaryJoltProverError>,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        self.splits_batched(compiled, |terms| {
            IntegerRun::group_auxiliary_splits(terms, auxiliary)
        })
    }

    /// Evaluates every auxiliary term with one callback, in split order.
    pub fn splits_batched(
        &self,
        compiled: &CompiledLeaves,
        auxiliary: impl FnOnce(&[&TensorTerm]) -> Result<Vec<F128>, BinaryJoltProverError>,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        IntegerRun::split_values(
            compiled,
            IntegerRun::no_offsets,
            |jobs| {
                splits::evaluate_batch(jobs, self.view.records, self.view.logical).map_err(error)
            },
            auxiliary,
            true,
        )
    }
}

/// Immutable binding key for one resident arithmetic front invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrontTicketKey {
    pub descriptor: [u8; 32],
    pub statement: [u8; 32],
    pub program: [u8; 32],
    pub suite: u8,
    pub placement: [u8; 32],
    pub plan: u64,
    pub proof: u64,
    pub cut: u64,
    pub arena: u64,
    pub generation: u64,
}

impl FrontTicketKey {
    pub fn is_valid(&self) -> bool {
        self.generation != 0 && self.arena != 0 && self.proof != 0
    }
}

/// Checked front-stage metadata validated synchronously before registration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontTicketMeta {
    pub arithmetic_present: bool,
    pub auxiliary_source: Option<AuxSource>,
    pub auxiliary_committed: bool,
    pub auxiliary_pending: bool,
    pub has_auxiliary_proof: bool,
    pub has_normalized_auxiliary: bool,
    pub decoder_separated: bool,
    pub shared_ticks: bool,
}

/// Non-cloneable opaque ticket reserving one resident front slot in the issuing
/// backend's session. No borrowed arena pointer escapes the backend return.
pub struct FrontTicket {
    key: FrontTicketKey,
    meta: FrontTicketMeta,
    payload: Box<dyn Any + Send + Sync>,
}

impl Debug for FrontTicket {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("FrontTicket")
            .field("key", &self.key)
            .field("meta", &self.meta)
            .finish_non_exhaustive()
    }
}

impl FrontTicket {
    pub fn new<T: Any + Send + Sync + 'static>(
        key: FrontTicketKey,
        meta: FrontTicketMeta,
        payload: T,
    ) -> Self {
        Self {
            key,
            meta,
            payload: Box::new(payload),
        }
    }

    pub fn key(&self) -> FrontTicketKey {
        self.key
    }

    pub fn meta(&self) -> &FrontTicketMeta {
        &self.meta
    }

    pub fn downcast<T: Any + Send + Sync + 'static>(
        self,
    ) -> Result<(FrontTicketKey, FrontTicketMeta, Box<T>), Self> {
        let Self { key, meta, payload } = self;
        match payload.downcast::<T>() {
            Ok(inner) => Ok((key, meta, inner)),
            Err(payload) => Err(Self { key, meta, payload }),
        }
    }

    pub fn downcast_ref<T: Any + Send + Sync + 'static>(&self) -> Option<&T> {
        self.payload.downcast_ref::<T>()
    }

    fn validate_front(
        &self,
        plan: Option<&BitzPlan>,
        source: Option<&AuxSource>,
    ) -> Result<(), BinaryJoltProverError> {
        if !self.key.is_valid() {
            return Err(shape());
        }
        let meta = &self.meta;
        if meta.arithmetic_present != plan.is_some() {
            return Err(shape());
        }
        if meta.arithmetic_present && !meta.decoder_separated {
            return Err(shape());
        }
        if meta.auxiliary_source.as_ref() != source {
            return Err(shape());
        }
        let has_root = source.is_some();
        if meta.auxiliary_committed != has_root
            || meta.auxiliary_pending
            || meta.has_auxiliary_proof
            || (has_root && !meta.arithmetic_present)
            || (!has_root && meta.has_normalized_auxiliary)
        {
            return Err(shape());
        }
        Ok(())
    }
}

/// The admitted arithmetic geometry consumed by the placed outer prologue.
#[derive(Clone, Copy)]
pub struct PlacedGeometry<'a> {
    pub layout: &'a IntegerLayout,
    pub plan: &'a BitzPlan,
    pub sparse: &'a SparseGeometry,
    pub auxiliary: Option<&'a AuxSource>,
}

impl<'a> TryFrom<&'a PreparedInteger> for PlacedGeometry<'a> {
    type Error = BinaryJoltProverError;

    fn try_from(prepared: &'a PreparedInteger) -> Result<Self, Self::Error> {
        let arithmetic = prepared.arithmetic().ok_or_else(shape)?;
        Ok(Self {
            layout: prepared.layout().ok_or_else(shape)?,
            plan: arithmetic.plan(),
            sparse: &arithmetic.sparse,
            auxiliary: arithmetic.auxiliary(),
        })
    }
}

/// The endpoint and the unweighted columns published by a placed outer member.
pub struct PlacedOutcome {
    pub point: Vec<F128>,
    pub output_claims: Vec<F128>,
}

pub type PlacedOutcomes = Arc<OnceLock<Vec<PlacedOutcome>>>;

#[cfg(feature = "test-utils")]
pub struct FixtureAuxiliary {
    pub commitment: Vec<u8>,
    pub state: BitzAuxiliaryState,
    pub member: Box<dyn HostedProver>,
}

pub struct PlacedAuxiliary<'a> {
    pub source: &'a AuxSource,
    pub claims: &'a [AuxiliaryEndpoint],
    pub state: &'a BitzAuxiliaryState,
    pub gammas: Vec<F128>,
    pub input: F128,
}

struct HostIntegerRun {
    normalized: NormalizedLeaves,
    arithmetic: Option<ArithmeticProof>,
    decoder: Vec<BoundPiece>,
    records: Option<Arc<dyn RecordSource + Send>>,
    auxiliary: Option<AuxiliaryCommitted>,
    auxiliary_source: Option<AuxSource>,
    pending: Option<AuxiliaryPending>,
    placed_outer: Option<SparsePrologue>,
    placed_outcomes: Option<PlacedOutcomes>,
}

enum RunPayload {
    Host(Box<HostIntegerRun>),
    Resident(Box<FrontTicket>),
}

/// The result of the arithmetic front, carried into the native coverage and opening batches.
pub struct IntegerRun {
    payload: RunPayload,
}

pub(crate) struct OuterMembers {
    pub(crate) prologue: Option<SparsePrologue>,
    pub(crate) sparse: Vec<Box<dyn HostedProver>>,
    pub(crate) auxiliary: Option<Box<dyn HostedProver>>,
}

type SplitMessages = (Vec<F128>, Vec<u128>, Option<AuxiliaryCommitted>);

struct BoundArithmetic {
    exponent: Vec<u8>,
    splits: Vec<F128>,
    bound: BoundLeaves,
}

impl BoundArithmetic {
    fn bind<T: PreparedTranscript, R>(
        layout: &IntegerLayout,
        plan: &BitzPlan,
        exponent: BitzProof,
        split: impl FnOnce(&CompiledLeaves) -> Result<(Vec<F128>, R), BinaryJoltProverError>,
        transcript: &mut T,
        output: Option<&mut Output>,
    ) -> Result<(Self, R), BinaryJoltProverError> {
        let compiled =
            combine(layout, &plan.schedule.levels, &exponent.claims, transcript).map_err(error)?;
        let (splits, state) = split(&compiled)?;
        if let Some(out) = output.filter(|_| !splits.is_empty()) {
            out.fields("bitz.splits", &splits);
        }
        let bound = compiled.bind(&splits, transcript).map_err(error)?;
        Ok((
            Self {
                exponent: exponent.bytes,
                splits,
                bound,
            },
            state,
        ))
    }

    fn finish(
        self,
        prime_nonce: Option<u32>,
        piop: PiopProof,
        partials: Vec<u128>,
        auxiliary: Option<AuxiliaryCommitted>,
        source: Option<&AuxSource>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        IntegerRun::from_bound_arithmetic(
            ArithmeticProof {
                prime_nonce,
                piop,
                auxiliary: None,
                partials,
                exponent: self.exponent,
                splits: self.splits,
                prologue_nonce: None,
                sparse_endpoints: Vec::new(),
            },
            self.bound,
            auxiliary,
            source,
        )
    }
}

impl IntegerRun {
    /// Wraps a non-cloneable resident front ticket returned by a device backend.
    pub fn from_resident_ticket(ticket: FrontTicket) -> Self {
        Self {
            payload: RunPayload::Resident(Box::new(ticket)),
        }
    }

    /// Whether this run carries a device-resident [`FrontTicket`] rather than host proof state.
    pub fn is_resident(&self) -> bool {
        matches!(self.payload, RunPayload::Resident(_))
    }

    pub fn resident_ticket(&self) -> Option<&FrontTicket> {
        match &self.payload {
            RunPayload::Resident(ticket) => Some(ticket),
            RunPayload::Host(_) => None,
        }
    }

    /// Consumes a resident run to extract its one-use [`FrontTicket`].
    pub fn into_resident_ticket(self) -> Result<FrontTicket, Self> {
        match self.payload {
            RunPayload::Resident(ticket) => Ok(*ticket),
            payload @ RunPayload::Host(_) => Err(Self { payload }),
        }
    }

    pub fn arithmetic_proof(&self) -> Option<&ArithmeticProof> {
        match &self.payload {
            RunPayload::Host(host) => host.arithmetic.as_ref(),
            RunPayload::Resident(_) => None,
        }
    }

    pub fn normalized(&self) -> Option<&NormalizedLeaves> {
        match &self.payload {
            RunPayload::Host(host) => Some(&host.normalized),
            RunPayload::Resident(_) => None,
        }
    }

    pub(crate) fn host_normalized(&self) -> Result<&NormalizedLeaves, BinaryJoltProverError> {
        match &self.payload {
            RunPayload::Host(host) => Ok(&host.normalized),
            RunPayload::Resident(_) => Err(shape()),
        }
    }

    fn host_mut(&mut self) -> Result<&mut HostIntegerRun, BinaryJoltProverError> {
        match &mut self.payload {
            RunPayload::Host(host) => Ok(host),
            RunPayload::Resident(_) => Err(shape()),
        }
    }

    fn set_host_records(&mut self, records: Arc<dyn RecordSource + Send>) {
        if let RunPayload::Host(host) = &mut self.payload {
            host.records = Some(records);
        }
    }

    /// Binds device splits before the sparse and auxiliary members join the outer sumcheck.
    pub fn finish_folded<T: PreparedTranscript>(
        prepared: &PreparedInteger,
        witness: &BinaryJoltWitness,
        prime_nonce: Option<u32>,
        piop: PiopProof,
        exponent: BitzProof,
        split: impl FnOnce(&CompiledLeaves) -> Result<SplitMessages, BinaryJoltProverError>,
        (transcript, output): (&mut T, Option<&mut Output>),
    ) -> Result<Self, BinaryJoltProverError> {
        let (bound, (partials, auxiliary)) = BoundArithmetic::bind(
            prepared.layout().ok_or_else(shape)?,
            prepared.plan().ok_or_else(shape)?,
            exponent,
            |compiled| {
                let (splits, partials, auxiliary) = split(compiled)?;
                Ok((splits, (partials, auxiliary)))
            },
            transcript,
            output,
        )?;
        let mut run = bound.finish(prime_nonce, piop, partials, auxiliary, prepared.auxiliary())?;
        run.set_host_records(Arc::new(witness.clone()));
        Ok(run)
    }

    /// Retains the split-bound leaves and records for the hosted outer. The caller
    /// leaves `arithmetic.auxiliary` empty and supplies `auxiliary` when the
    /// admitted plan requires an auxiliary root.
    pub fn from_arithmetic(
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        arithmetic: ArithmeticProof,
        bound: BoundLeaves,
        auxiliary: Option<AuxiliaryCommitted>,
        witness: Option<BinaryJoltWitness>,
    ) -> Result<Self, BinaryJoltProverError> {
        let source = if checked.bigint_plan().is_some() {
            checked.bigint_auxiliary()
        } else {
            checked
                .prepared_integer()
                .ok()
                .and_then(PreparedInteger::auxiliary)
        };
        let mut run = Self::from_bound_arithmetic(arithmetic, bound, auxiliary, source)?;
        if let Some(witness) = witness {
            run.set_host_records(Arc::new(witness));
        }
        Ok(run)
    }

    pub fn from_bound_arithmetic(
        arithmetic: ArithmeticProof,
        bound: BoundLeaves,
        auxiliary: Option<AuxiliaryCommitted>,
        source: Option<&AuxSource>,
    ) -> Result<Self, BinaryJoltProverError> {
        let (leaves, decoder) = bound.split_decoder();
        let normalized = leaves
            .normalize_endpoints(Default::default())
            .map_err(error)?;
        let mut run = Self::from_arithmetic_with_source(arithmetic, normalized, auxiliary, source);
        run.host_mut()?.decoder = decoder;
        Ok(run)
    }

    pub(crate) fn from_arithmetic_with_source(
        arithmetic: ArithmeticProof,
        normalized: NormalizedLeaves,
        auxiliary: Option<AuxiliaryCommitted>,
        auxiliary_source: Option<&AuxSource>,
    ) -> Self {
        Self {
            payload: RunPayload::Host(Box::new(HostIntegerRun {
                normalized,
                arithmetic: Some(arithmetic),
                decoder: Vec::new(),
                records: None,
                auxiliary,
                auxiliary_source: auxiliary_source.cloned(),
                pending: None,
                placed_outer: None,
                placed_outcomes: None,
            })),
        }
    }

    pub fn validate_front(
        &self,
        plan: Option<&BitzPlan>,
        source: Option<&AuxSource>,
    ) -> Result<(), BinaryJoltProverError> {
        match &self.payload {
            RunPayload::Host(host) => {
                if host.arithmetic.is_some() != plan.is_some() {
                    return Err(shape());
                }
                if host.auxiliary_source.as_ref() != source {
                    return Err(shape());
                }
                self.validate_auxiliary(false)
            }
            RunPayload::Resident(ticket) => ticket.validate_front(plan, source),
        }
    }

    pub fn validate_front_with_chains(
        &self,
        plan: Option<&BitzPlan>,
        source: Option<&AuxSource>,
        shared_ticks: bool,
    ) -> Result<(), BinaryJoltProverError> {
        self.validate_front(plan, source)?;
        if let RunPayload::Resident(ticket) = &self.payload {
            if ticket.meta().shared_ticks != shared_ticks {
                return Err(shape());
            }
        }
        Ok(())
    }

    pub(crate) fn validate_auxiliary(&self, opening: bool) -> Result<(), BinaryJoltProverError> {
        let RunPayload::Host(host) = &self.payload else {
            return Err(shape());
        };
        let has_root = host.auxiliary_source.is_some();
        let committed = has_root && !opening;
        let reduced = has_root && opening;
        let has_proof = host
            .arithmetic
            .as_ref()
            .is_some_and(|proof| proof.auxiliary.is_some());
        if host.auxiliary.is_some() != committed
            || host.pending.is_some() != reduced
            || has_proof != reduced
            || (has_root && host.arithmetic.is_none())
            || (!has_root && !host.normalized.auxiliary.is_empty())
        {
            return Err(shape());
        }
        Ok(())
    }
}

pub(crate) fn error(error: impl Error + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Integer(Box::new(error))
}

pub(crate) fn shape() -> BinaryJoltProverError {
    BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape).into()
}
