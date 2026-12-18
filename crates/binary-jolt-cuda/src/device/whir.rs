//! The folded WHIR trace commit and its opening on the [`fits`](crate::device::fits)
//! arena.
//!
//! The commit encodes the resident "committed rows" region into the "WHIR commit
//! codeword" region and hashes it into the "level-0 Merkle tree" region. The
//! opening gathers from the codeword when the arena can preserve it through
//! OPEN. In tighter arenas it regenerates just the queried groups from the
//! resident rows. Both paths read back only the queried leaves and digests.
//!
//! The commit and the opening never copy committed rows to the host. Level 0's
//! scalar and affine folds run on the device
//! ([`LevelZeroQueries::begin_level_zero`](binary_jolt_pcs::backend::LevelZeroQueries::begin_level_zero)):
//! the bridge weight and every fold live in the "WHIR open" region's fold parts.
//! Admission places the complete opening chain ([`levels`]). At each later level
//! the device encodes and hashes the folded message, answers its samples,
//! builds the next weight from the queries by the adjoint additive NTT, folds,
//! and answers that level's queries. Only round records, roots, answers, query
//! replies, overflow and the last level's message and weight return.
//! The opening grinds its nonces on the device
//! ([`LevelZeroQueries::search_grind`](binary_jolt_pcs::backend::LevelZeroQueries::search_grind))
//! from the prepared Keccak lanes in the "WHIR open" region's grind part.
//!
//! A proof context holds at most one trace lease and one auxiliary lease.
//! [`stage_rows`] claims the trace workspace before writing its rows.
//! [`AuxiliaryWhir`] uses a separate typed row lease and retains the
//! codeword for queries. Its regions cannot overlap the trace or its expansion.
//!
//! The commit and opening regions may share memory with a session's expanded
//! trace. Each new claim and each opening therefore waits for the trace's reader
//! and drops the trace before it writes ([`WhirWorkspace::overwriting_expansion`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::backend::{
    BackendCommitCommands, BackendCommitOutput, CheckedCommitShape, CommitBackend, CommitBinding,
    CommitCommands, CommitSampleRequest, EncodeCommitRequest, HostOracle, OwnedCommitInput,
    PcsExecutionError,
};
use binary_jolt_pcs::commit::{
    commit_backend_oracle_with_input, BackendProverState, StaticProverState,
};
use binary_jolt_pcs::open::{
    open_backend_oracle, open_backend_oracle_stream, open_committed_backend_oracle,
    open_committed_backend_oracle_stream,
};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::commitment::{BitsOpening, StaticGeometry, StaticOpening};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::join::CommittedOpeningProof;
use binary_jolt_verifier::whir::merkle::Digest;
use binary_jolt_verifier::whir::params::OOD_SAMPLES;
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use thiserror::Error;

pub(super) use self::arena::commit_sample_bytes;
pub(crate) use self::arena::rows_offset;
pub use self::arena::{admits, trace_retains_codeword};
use self::arena::{bytes, Span, WhirArena, WhirRegions};
use self::fold::DeviceFold;
use self::grind::grind_on;
#[cfg(feature = "cuda")]
pub(crate) use self::grind::search_suffix;
pub(crate) use self::grind::GRIND_FIELDS;
#[cfg(feature = "cuda")]
pub(crate) use self::ingress::{
    broadcast_staging_pack_pool, spawn_staged_ingress, stage_rows_compact_or_staged,
    PendingIngress, ReduceGate, StagedIngress, StagedIngressTarget,
};
use self::launch::{ArenaLaunch, Bank};
use self::levels::sample_parts;
pub(super) use self::levels::OpeningPlan;
use self::resident::ResidentLevelZero;
use self::stream::{run, ArenaStream, WhirStream};
use crate::device::context::lock;
use crate::device::encoding::limbs;
use crate::device::expand::Prebuilt;
#[cfg(all(feature = "test-utils", feature = "cuda"))]
use crate::device::ffi::vram::{self, ENABLED as VRAM_ENABLED};
#[cfg(all(feature = "test-utils", any(feature = "cuda", test)))]
use crate::device::ffi::vram::{oracle as audit_oracle, OracleEvent};
use crate::device::plan::WhirReadbackOracle;
use crate::device::{ArenaPlan, ExpandedTrace, GpuError, ProofContext};

pub(super) use self::auxiliary::auxiliary_shape;
pub use self::auxiliary::{
    AuxiliaryRows, AuxiliaryWhir, FoldedAuxiliaryOracle, PopulatedAuxiliaryRows,
};
pub(super) use self::batch::declare_schedule;
pub(crate) use self::resident::ResidentTraceRows;
use self::static_rows::StaticCache;
pub(crate) use self::static_rows::{ImageFace, StaticRows};

pub(super) const STATIC_ROWS: &str = "static WHIR rows";
pub(super) const STATIC_CODEWORD: &str = "static WHIR codeword";
pub(super) const STATIC_TREE: &str = "static WHIR tree";

/// Initializes the process-wide staged ingress packing thread pool
/// deterministically at warm runner setup.
pub fn prime_staging_pack_pool() -> Result<(), &'static str> {
    #[cfg(feature = "cuda")]
    {
        self::ingress::prime_staging_pack_pool()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(())
    }
}
pub(super) const STATIC_OPEN: &str = "static WHIR open";
pub(super) const STATIC_GROUPS: &str = "static WHIR leaves";

const ROWS: &str = "committed rows";
pub(super) const CODEWORD: &str = "WHIR commit codeword";
pub(super) const COMMIT_SAMPLES: &str = "WHIR commit samples";
const TREE: &str = "level-0 Merkle tree";
const GROUPS: &str = "WHIR opening lane groups";
const OPEN: &str = "WHIR open";
pub(super) const AUX_CODEWORD: &str = "auxiliary WHIR codeword";
pub(super) const AUX_TREE: &str = "auxiliary WHIR Merkle tree";
pub(super) const AUX_GROUPS: &str = "auxiliary WHIR opening leaves";
pub(super) const AUX_OPEN: &str = "auxiliary WHIR open";

/// Lanes of one level-zero leaf, and so of one regenerated lane group.
const LANES: usize = 32;
const LEAF_BYTES: u64 = 512;
const LEAF_WORDS: u64 = LEAF_BYTES / 8;
const DIGEST_BYTES: u64 = 32;
/// Low position bits tabulated per block in the direct regeneration sum.
const LOW_BITS: u32 = 8;
/// The most coordinates `sample_coordinates` forms, and so the most position bits.
const MAX_POSITION_BITS: u32 = 33;
/// Target block count across query groups and slabs in the direct sum.
const REGENERATE_BLOCKS: u64 = 2048;
/// Queries per direct sum block (8 warps of 4 queries each).
const REGENERATE_GROUP: u32 = 32;
/// Below 16,384 cycles (512 KiB of `BitsRow`s), raw H2D is faster than pipelining.
const MIN_COMPACT_CYCLES: usize = 1 << 14;
/// Maximum rows per compact tile (16 MiB compact input, 32 MiB expanded output).
const MAX_TILE_ROWS: usize = 1 << 20;
const MIN_TILE_ROWS: usize = 1024;

/// A folded commit or opening that the arena or the request refuses, or a device fault.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FoldedWhirError {
    #[error("the plan's {name:?} region holds {planned} bytes; the commit needs {needed}")]
    Region {
        name: &'static str,
        planned: u64,
        needed: u64,
    },
    #[error("{rows} resident rows; the commit shape commits {expected}")]
    Rows { rows: usize, expected: usize },
    #[error(
        "the folded arena does not support leaves of {lanes} lanes and {leaf_bytes} bytes for this oracle"
    )]
    Layout { lanes: usize, leaf_bytes: usize },
    #[error("the commit geometry has no checked device layout")]
    Geometry,
    #[error("the request belongs to another commit or row source")]
    Binding,
    #[error("the proof requires an auxiliary WHIR reservation in the CUDA session")]
    MissingAuxiliary,
    #[error("a query position, node index or count lies outside the oracle")]
    Bounds,
    #[error("a launch reaches {bytes} bytes at arena offset {offset} outside its assigned region")]
    Outside { offset: u64, bytes: u64 },
    #[error("another folded WHIR commit or oracle of this proof context is outstanding")]
    Claimed,
    #[error("the folded arena keeps the codeword on the device and returns no host oracle")]
    HostOracle,
    #[error("the device grind's control words are inconsistent with its nonce range")]
    GrindReply,
    #[error("the WHIR affine schedule failed: {0}")]
    Schedule(String),
    #[error("two ranges of one launch overlap at arena offset {offset}")]
    Overlap { offset: u64 },
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

type Failure = PcsExecutionError<FoldedWhirError>;

fn refuse<T>(error: FoldedWhirError) -> Result<T, Failure> {
    Err(PcsExecutionError::Backend(error))
}

fn backend(error: impl Into<FoldedWhirError>) -> Failure {
    PcsExecutionError::Backend(error.into())
}

fn geometry<E>(_: E) -> Failure {
    PcsExecutionError::Backend(FoldedWhirError::Geometry)
}

/// A session's expanded trace. A reader holds the lock while it reads, and
/// whatever may write over the trace's memory holds it while it writes.
pub(crate) type ExpansionSlot = Mutex<Option<ExpandedTrace>>;

/// A proof context's WHIR workspace, shared by the context's clones. Row handles
/// carry its identity, and one staged upload, commit or oracle at a time claims
/// it. Each claim takes the next generation.
#[derive(Debug, Default)]
pub(crate) struct WhirWorkspace {
    claimed: AtomicBool,
    next_generation: AtomicU64,
    affine_schedule: Mutex<()>,
    static_cache: Arc<Mutex<Option<StaticCache>>>,
    program: OnceLock<(Digest, StaticKey)>,
    /// The session's expansion slot. The reference is weak because the trace's
    /// tables keep the context, and so this workspace, alive.
    expansion: OnceLock<Weak<ExpansionSlot>>,
}

impl WhirWorkspace {
    pub(crate) fn bind_program(
        &self,
        digest: Digest,
        geometry: StaticGeometry,
        suite: HashSuite,
        root: Digest,
    ) -> Result<(), FoldedWhirError> {
        let binding = (
            digest,
            StaticKey {
                geometry,
                suite,
                root,
            },
        );
        if self.program.get_or_init(|| binding.clone()) != &binding {
            return Err(FoldedWhirError::Binding);
        }
        Ok(())
    }

    fn resident_rows(self: &Arc<Self>, rows: usize) -> ResidentRows {
        ResidentRows {
            rows,
            workspace: Arc::clone(self),
        }
    }

    fn claim(self: &Arc<Self>) -> Result<WhirClaim, FoldedWhirError> {
        let slot = self.expansion.get().and_then(Weak::upgrade);
        let mut trace = slot.as_deref().map(lock);
        if let Some(trace) = &mut trace {
            // A completed expansion can release its rows for the next proof.
            // A pending expansion or a device oracle still excludes ingress.
            drop(trace.take_if(|trace| trace.can_release_rows(self)));
        }
        if self
            .claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(FoldedWhirError::Claimed);
        }
        let generation = self.next_generation.fetch_add(1, Ordering::AcqRel);
        // The claimant commits next, which may write over an expanded trace.
        if let Some(trace) = &mut trace {
            drop(trace.take());
        }
        Ok(WhirClaim {
            workspace: Arc::clone(self),
            generation,
            retired: AtomicBool::new(false),
            staged: false,
        })
    }

    /// Registers the expansion slot of the context's session.
    pub(crate) fn guard_expansion(&self, slot: &Arc<ExpansionSlot>) {
        let _ = self.expansion.set(Arc::downgrade(slot));
        #[cfg(all(feature = "test-utils", feature = "cuda"))]
        vram::mark("session", 0, 0, 0);
    }

    /// Waits for any reader of the expanded trace, drops the trace, and runs
    /// `write`, which may write over its memory. No reader or expansion enters
    /// until `write` returns.
    pub(crate) fn overwriting_expansion<R>(&self, write: impl FnOnce() -> R) -> R {
        let slot = self.expansion.get().and_then(Weak::upgrade);
        let mut trace = slot.as_deref().map(lock);
        if let Some(trace) = &mut trace {
            drop(trace.take());
        }
        write()
    }
}

/// Holds its workspace's claim until drop. Staged rows, their oracle and
/// [`RowsClaim`] shares hold it through an `Arc`, so the workspace stays
/// claimed until the last of them drops.
#[derive(Debug)]
struct WhirClaim {
    workspace: Arc<WhirWorkspace>,
    generation: u64,
    /// Set when the oracle that took the claim has been opened or dropped.
    retired: AtomicBool,
    staged: bool,
}

impl WhirClaim {
    /// Whether this is `workspace`'s current claim.
    fn holds(&self, workspace: &Arc<WhirWorkspace>) -> bool {
        Arc::ptr_eq(&self.workspace, workspace)
            && workspace.claimed.load(Ordering::Acquire)
            && workspace.next_generation.load(Ordering::Acquire) == self.generation + 1
    }
}

impl Drop for WhirClaim {
    fn drop(&mut self) {
        #[cfg(all(feature = "test-utils", feature = "cuda"))]
        if VRAM_ENABLED && self.staged && !self.retired.load(Ordering::Acquire) {
            vram::mark("cancel", 0, 0, self.generation);
        }
        self.workspace.claimed.store(false, Ordering::Release);
    }
}

/// Rows that [`stage_rows`] wrote into the "committed rows" region under the
/// workspace's claim, which they hold until [`commit_claimed`] moves it into the
/// oracle or they drop.
pub(crate) struct ClaimedRows {
    rows: usize,
    claim: Arc<WhirClaim>,
}

impl ClaimedRows {
    /// Claims `workspace` for `rows` rows that the caller then stages.
    pub(crate) fn claim(
        workspace: &Arc<WhirWorkspace>,
        rows: usize,
    ) -> Result<Self, FoldedWhirError> {
        workspace.claim().map(|claim| Self {
            rows,
            claim: Arc::new(claim),
        })
    }

    /// A share of these rows' claim, which keeps the workspace claimed, and so
    /// keeps every other upload out of the "committed rows" region, after the
    /// rows or their oracle drop.
    pub(crate) fn share(&self) -> RowsClaim {
        RowsClaim {
            claim: Arc::clone(&self.claim),
            rows: self.rows,
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn generation(&self) -> u64 {
        self.claim.generation
    }

    pub(crate) fn belongs_to(&self, workspace: &Arc<WhirWorkspace>) -> bool {
        self.claim.holds(workspace)
    }
}

/// A share of the claim under which [`stage_rows`] staged rows.
#[derive(Debug)]
pub(crate) struct RowsClaim {
    claim: Arc<WhirClaim>,
    rows: usize,
}

impl RowsClaim {
    pub(crate) fn share(&self) -> Self {
        Self {
            claim: Arc::clone(&self.claim),
            rows: self.rows,
        }
    }

    /// Whether this is `workspace`'s claim.
    pub(crate) fn belongs_to(&self, workspace: &Arc<WhirWorkspace>) -> bool {
        self.claim.holds(workspace)
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Whether dropping this share will release `workspace`'s claim.
    pub(crate) fn is_last_share(&self, workspace: &Arc<WhirWorkspace>) -> bool {
        self.belongs_to(workspace) && Arc::strong_count(&self.claim) == 1
    }

    /// Whether the claim's device oracle has been opened or dropped, so that no
    /// proof still waits on rows kept under this share. A claim that never
    /// reached a device oracle is not retired.
    pub(crate) fn retired(&self) -> bool {
        self.claim.retired.load(Ordering::Acquire)
    }
}

/// The oracle's lease on the committed rows used by hosted record checks.
pub struct RecordRowsLease(Arc<RecordRows>);

#[derive(Debug)]
pub(crate) struct RecordRows {
    host: Arc<[BitsRow]>,
    claim: RowsClaim,
}

impl RecordRowsLease {
    pub(crate) fn new(rows: &ClaimedRows, host: Arc<[BitsRow]>) -> Self {
        Self(Arc::new(RecordRows {
            host,
            claim: rows.share(),
        }))
    }

    pub(crate) fn downgrade(&self) -> Weak<RecordRows> {
        Arc::downgrade(&self.0)
    }
}

impl RecordRows {
    pub(crate) fn matches(
        &self,
        workspace: &Arc<WhirWorkspace>,
        expanded: &RowsClaim,
        integer_rows: Option<&Arc<[BitsRow]>>,
    ) -> bool {
        Arc::ptr_eq(&self.claim.claim, &expanded.claim)
            && self.claim.belongs_to(workspace)
            && !self.claim.retired()
            && integer_rows.is_none_or(|host| Arc::ptr_eq(&self.host, host))
    }
}

/// An oracle's hold on its claim. Dropping it, as the opening does when it ends,
/// retires the claim.
struct OracleClaim(Arc<WhirClaim>);

impl Drop for OracleClaim {
    fn drop(&mut self) {
        #[cfg(all(feature = "test-utils", any(feature = "cuda", test)))]
        audit_oracle(OracleEvent::Drop, self.0.generation);
        self.0.retired.store(true, Ordering::Release);
    }
}

// keep: (b) dropping a committed oracle before opening cancels exactly its generation.
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
#[test]
fn unopened_oracle_cancels() -> Result<(), FoldedWhirError> {
    use crate::device::ffi::vram::LAST_ORACLE;

    let workspace = Arc::new(WhirWorkspace::default());
    let mut staged = workspace.claim()?;
    staged.staged = true;
    let share = Arc::new(staged);
    drop(OracleClaim(Arc::clone(&share)));
    assert!(share.retired.load(Ordering::Acquire));
    drop(share);
    assert_eq!(LAST_ORACLE.take(), Some(("cancel", 0)));
    let claim = OracleClaim(Arc::new(workspace.claim()?));
    audit_oracle(OracleEvent::Opening, claim.0.generation);
    drop(claim);
    assert_eq!(LAST_ORACLE.take(), Some(("retire", 1)));
    Ok(())
}

/// Claims `ctx`'s WHIR workspace, then stages `words`, the `rows` packed rows,
/// at arena offset `offset`. An outstanding claim refuses the upload with
/// [`FoldedWhirError::Claimed`] before any slot or region is written; a failed
/// upload releases the claim.
pub(crate) fn stage_rows(
    ctx: &ProofContext,
    offset: u64,
    rows: usize,
    words: &[u64],
) -> Result<ClaimedRows, FoldedWhirError> {
    if rows_offset(&ctx.device().plan, rows) != Some(offset) {
        return Err(FoldedWhirError::Binding);
    }
    if rows.checked_mul(size_of::<BitsRow>()) != Some(size_of_val(words)) {
        return Err(FoldedWhirError::Geometry);
    }
    let mut claimed = ClaimedRows::claim(ctx.whir_workspace(), rows)?;
    #[cfg(all(feature = "test-utils", feature = "cuda"))]
    vram::mark(
        "ingress",
        ctx.device().copy.addr(),
        ctx.scratch().addr(),
        claimed.claim.generation,
    );
    ctx.stage_region(offset, words)?;
    Arc::get_mut(&mut claimed.claim)
        .ok_or(FoldedWhirError::Binding)?
        .staged = true;
    Ok(claimed)
}

fn tile_rows_for(cycles: usize, upload_bytes: usize) -> Option<usize> {
    if cycles < MIN_COMPACT_CYCLES || !cycles.is_power_of_two() {
        return None;
    }
    let max_by_upload = upload_bytes / 16;
    if max_by_upload < MIN_TILE_ROWS {
        return None;
    }
    let upload_pow2 = 1_usize << max_by_upload.ilog2();
    let tile = (cycles / 4).min(MAX_TILE_ROWS).min(upload_pow2);
    (tile >= MIN_TILE_ROWS).then_some(tile)
}

/// Number of `tile_rows`-sized tiles per native sheet when compact on-card
/// ingress applies to a `cycles`-row trace under `upload_bytes`, or `None`
/// when ingress copies rows verbatim without compute launches.
pub fn compact_ingress_tiles(cycles: usize, upload_bytes: usize) -> Option<usize> {
    tile_rows_for(cycles, upload_bytes).map(|tile_rows| cycles / tile_rows)
}

/// Rows resident in the "committed rows" region of the proof context that issued
/// this handle ([`ProofContext::resident_rows`]).
#[derive(Clone, Debug)]
pub struct ResidentRows {
    rows: usize,
    workspace: Arc<WhirWorkspace>,
}

impl ProofContext {
    /// The handle for `rows` rows that this proof's expansion wrote into the
    /// "committed rows" region. Only this context and its clones accept it.
    pub fn resident_rows(&self, rows: usize) -> ResidentRows {
        self.whir_workspace().resident_rows(rows)
    }
}

/// The level-zero oracle of a folded commit and the PCS state that opening continues.
pub struct FoldedWhirOracle {
    state: BackendProverState<ResidentLevelZero>,
    /// Released when the opening ends or the oracle drops, unless a
    /// [`RowsClaim`] share still holds it.
    claim: OracleClaim,
    pub(crate) prebuilt: Option<Arc<Mutex<Option<Prebuilt>>>>,
    record_rows: Option<RecordRowsLease>,
}

/// Commits the resident rows under `shape` on `ctx`'s arena. Before any device
/// work, refuses rows that another context issued, a plan without the WHIR
/// regions for `shape`, a row count different from the shape's, and a commit
/// while another commit or oracle of `ctx` is outstanding.
pub fn commit<T: FieldTranscript<F128>>(
    ctx: &ProofContext,
    rows: ResidentRows,
    shape: CheckedCommitShape,
    transcript: &mut T,
) -> Result<(WhirCommitment, FoldedWhirOracle), PcsExecutionError<FoldedWhirError>> {
    let stream = Arc::new(ArenaStream(ctx.clone()));
    let plan = &ctx.device().plan;
    commit_on(stream, plan, ctx.whir_workspace(), rows, shape, transcript)
}

/// Commits rows that [`stage_rows`] staged on `ctx`, moving their claim into the
/// oracle. Refuses rows that another context staged with
/// [`FoldedWhirError::Binding`], and otherwise refuses exactly what [`commit`]
/// refuses, before any device work.
pub(crate) fn commit_claimed<T: FieldTranscript<F128>>(
    ctx: &ProofContext,
    rows: ClaimedRows,
    shape: CheckedCommitShape,
    transcript: &mut T,
) -> Result<(WhirCommitment, FoldedWhirOracle), PcsExecutionError<FoldedWhirError>> {
    commit_claimed_with(ctx, rows, shape, transcript, None)
}

/// Commits staged rows and runs `after_encode` on the host after level-0
/// encoding is queued on the compute stream, before waiting on the root.
pub(crate) fn commit_claimed_with<T: FieldTranscript<F128>>(
    ctx: &ProofContext,
    rows: ClaimedRows,
    shape: CheckedCommitShape,
    transcript: &mut T,
    after_encode: Option<&mut dyn FnMut()>,
) -> Result<(WhirCommitment, FoldedWhirOracle), PcsExecutionError<FoldedWhirError>> {
    let stream = Arc::new(ArenaStream(ctx.clone()));
    let plan = &ctx.device().plan;
    commit_claimed_on_with(
        stream,
        plan,
        ctx.whir_workspace(),
        rows,
        shape,
        transcript,
        after_encode,
    )
}

fn commit_on<T: FieldTranscript<F128>>(
    stream: Arc<dyn WhirStream>,
    plan: &ArenaPlan,
    workspace: &Arc<WhirWorkspace>,
    rows: ResidentRows,
    shape: CheckedCommitShape,
    transcript: &mut T,
) -> Result<(WhirCommitment, FoldedWhirOracle), Failure> {
    if !Arc::ptr_eq(&rows.workspace, workspace) {
        return refuse(FoldedWhirError::Binding);
    }
    let arena = checked_arena(plan, &shape, rows.rows)?;
    let claim = Arc::new(workspace.claim().map_err(backend)?);
    commit_held(stream, arena, rows.rows, claim, shape, transcript, None)
}

#[cfg(test)]
fn commit_claimed_on<T: FieldTranscript<F128>>(
    stream: Arc<dyn WhirStream>,
    plan: &ArenaPlan,
    workspace: &Arc<WhirWorkspace>,
    rows: ClaimedRows,
    shape: CheckedCommitShape,
    transcript: &mut T,
) -> Result<(WhirCommitment, FoldedWhirOracle), Failure> {
    commit_claimed_on_with(stream, plan, workspace, rows, shape, transcript, None)
}

fn commit_claimed_on_with<T: FieldTranscript<F128>>(
    stream: Arc<dyn WhirStream>,
    plan: &ArenaPlan,
    workspace: &Arc<WhirWorkspace>,
    rows: ClaimedRows,
    shape: CheckedCommitShape,
    transcript: &mut T,
    after_encode: Option<&mut dyn FnMut()>,
) -> Result<(WhirCommitment, FoldedWhirOracle), Failure> {
    if !rows.belongs_to(workspace) {
        return refuse(FoldedWhirError::Binding);
    }
    let arena = checked_arena(plan, &shape, rows.rows)?;
    commit_held(
        stream,
        arena,
        rows.rows,
        rows.claim,
        shape,
        transcript,
        after_encode,
    )
}

/// The arena of `shape` on `plan`, refusing rows other than the shape's.
fn checked_arena(
    plan: &ArenaPlan,
    shape: &CheckedCommitShape,
    rows: usize,
) -> Result<WhirArena, Failure> {
    let arena = WhirArena::new(plan, shape).map_err(backend)?;
    if rows != arena.row_count {
        return refuse(FoldedWhirError::Rows {
            rows,
            expected: arena.row_count,
        });
    }
    Ok(arena)
}

/// Commits `rows` resident rows under `claim`, which moves into the oracle.
fn commit_held<T: FieldTranscript<F128>>(
    stream: Arc<dyn WhirStream>,
    arena: WhirArena,
    rows: usize,
    claim: Arc<WhirClaim>,
    shape: CheckedCommitShape,
    transcript: &mut T,
    after_encode: Option<&mut dyn FnMut()>,
) -> Result<(WhirCommitment, FoldedWhirOracle), Failure> {
    let mut arena = arena;
    if let Some(layout) = &mut arena.static_layout {
        layout.cache = Arc::clone(&claim.workspace.static_cache);
        layout.expected = claim.workspace.program.get().map(|(_, key)| key.clone());
    }
    let (commitment, state) = commit_state(stream, arena, rows, shape, transcript, after_encode)?;
    let claim = OracleClaim(claim);
    Ok((
        commitment,
        FoldedWhirOracle {
            state,
            claim,
            prebuilt: None,
            record_rows: None,
        },
    ))
}

fn commit_state<T: FieldTranscript<F128>>(
    stream: Arc<dyn WhirStream>,
    arena: WhirArena,
    rows: usize,
    shape: CheckedCommitShape,
    transcript: &mut T,
    after_encode: Option<&mut dyn FnMut()>,
) -> Result<(WhirCommitment, BackendProverState<ResidentLevelZero>), Failure> {
    let source = Arc::new(());
    let input = shape.attach_backend_oracle(rows, Arc::clone(&source))?;
    let mut backend = FoldedCommit {
        stream,
        arena,
        source,
        binding: None,
        after_encode,
    };
    commit_backend_oracle_with_input(&mut backend, input, transcript)
}

impl FoldedWhirOracle {
    pub(crate) fn retain_record_rows(mut self, rows: Option<RecordRowsLease>) -> Self {
        self.record_rows = rows;
        self
    }

    /// Whether this oracle holds `workspace`'s current claim, and so came from
    /// a commit on the proof context that owns `workspace`.
    pub(crate) fn belongs_to(&self, workspace: &Arc<WhirWorkspace>) -> bool {
        self.claim.0.holds(workspace)
    }

    /// The public WHIR opening, byte-identical to the CPU prover's. The claim
    /// holds through the opening and is released after it.
    ///
    /// Before it writes, the opening waits for any
    /// [`CudaSession::with_expanded_trace`](crate::CudaSession::with_expanded_trace)
    /// reader of this context and drops the expanded trace, so opening from
    /// inside a reader deadlocks.
    pub fn open<T: PreparedTranscript>(
        self,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, PcsExecutionError<FoldedWhirError>> {
        self.with_open(|state| open_backend_oracle(state, opening, transcript))
    }

    pub(crate) fn open_stream<T: PreparedTranscript>(
        self,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), Failure> {
        self.with_open(|state| open_backend_oracle_stream(state, opening, transcript, wire))
    }

    /// The committed-program opening of the trace with the program's static
    /// faces, byte-identical to the CPU prover's. It excludes readers of the
    /// expanded trace as [`Self::open`] does.
    pub fn open_committed<T: PreparedTranscript>(
        self,
        static_state: &StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<CommittedOpeningProof, PcsExecutionError<FoldedWhirError>> {
        self.with_open(|state| {
            open_committed_backend_oracle(state, static_state, opening, statics, transcript)
        })
    }

    pub(crate) fn open_committed_stream<T: PreparedTranscript>(
        self,
        static_state: &StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), Failure> {
        self.with_open(|state| {
            open_committed_backend_oracle_stream(
                state,
                static_state,
                opening,
                statics,
                transcript,
                wire,
            )
        })
    }

    fn with_open<R>(self, open: impl FnOnce(BackendProverState<ResidentLevelZero>) -> R) -> R {
        #[cfg(all(feature = "test-utils", any(feature = "cuda", test)))]
        audit_oracle(OracleEvent::Opening, self.claim.0.generation);
        let Self {
            state,
            claim,
            prebuilt,
            record_rows,
        } = self;
        drop(prebuilt);
        let result = claim.0.workspace.overwriting_expansion(|| open(state));
        drop(claim);
        drop(record_rows);
        result
    }
}

/// The telemetry span for submitting one level-zero challenge fold.
pub const LEVEL_ZERO_CHALLENGE_FOLD: &str = "cuda.whir.open.challenge_fold";

#[derive(Clone, Debug, PartialEq, Eq)]
struct StaticKey {
    geometry: StaticGeometry,
    suite: HashSuite,
    root: Digest,
}

/// The commit's backend commands: one encode, then any commit samples.
struct FoldedCommit<'a> {
    stream: Arc<dyn WhirStream>,
    arena: WhirArena,
    source: Arc<()>,
    binding: Option<CommitBinding>,
    after_encode: Option<&'a mut dyn FnMut()>,
}

impl CommitBackend for FoldedCommit<'_> {
    type Error = FoldedWhirError;
    type Commands = Self;

    fn with_commit<R>(
        &mut self,
        input: OwnedCommitInput,
        finish: impl FnOnce(&mut Self, OwnedCommitInput) -> Result<R, Failure>,
    ) -> Result<R, Failure> {
        if !input.matches_backend_oracle(&self.source) {
            return refuse(FoldedWhirError::Binding);
        }
        self.binding = Some(input.binding());
        finish(self, input)
    }
}

impl CommitCommands for FoldedCommit<'_> {
    type Error = FoldedWhirError;

    fn encode_commit(&mut self, _: EncodeCommitRequest) -> Result<HostOracle, Failure> {
        refuse(FoldedWhirError::HostOracle)
    }

    fn commit_samples(&mut self, request: CommitSampleRequest) -> Result<Vec<F128>, Failure> {
        let binding = self.binding.as_ref().map(CommitBinding::oracle_binding);
        if !binding.is_some_and(|binding| request.is_for(&binding)) {
            return refuse(FoldedWhirError::Binding);
        }
        let tables = request.tables();
        let len = tables.len() as u64;
        if tables.count() != OOD_SAMPLES || len != 2 * self.arena.row_count as u64 {
            return refuse(FoldedWhirError::Geometry);
        }
        let words: Vec<u64> = tables.values().iter().flat_map(|&v| limbs(v)).collect();
        let (samples, bank) = if let Some(samples) = self.arena.commit_samples {
            (samples, Bank::CommitSamples)
        } else if self.arena.retain_codeword {
            (self.arena.scratch, Bank::Scratch)
        } else {
            (self.arena.codeword, Bank::Codeword)
        };
        let ([at, partials, answers], blocks) = sample_parts(samples, len).map_err(backend)?;
        let launches = [
            ArenaLaunch::Samples {
                message: self.arena.rows.offset,
                tables: at,
                partials,
                len,
                low_len: tables.low_len() as u64,
                high_len: tables.high_len() as u64,
                blocks,
            },
            ArenaLaunch::Reduce {
                partials,
                answers,
                len: u64::from(blocks),
            },
        ];
        self.arena
            .admit_in(&launches, |argument| match argument {
                Bank::Codeword => bank,
                other => other,
            })
            .map_err(backend)?;
        self.stream.upload(at, &words).map_err(backend)?;
        run(&*self.stream, &launches)?;
        let mut values = [0; 2 * OOD_SAMPLES];
        self.stream
            .download(answers, &mut values)
            .map_err(backend)?;
        Ok(values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| element(pair))
            .collect())
    }
}

impl BackendCommitCommands for FoldedCommit<'_> {
    type Oracle = ResidentLevelZero;

    fn encode_commit_backend_oracle(
        &mut self,
        request: EncodeCommitRequest,
    ) -> Result<BackendCommitOutput<ResidentLevelZero>, Failure> {
        let Some(binding) = self
            .binding
            .as_ref()
            .filter(|binding| request.is_for(binding))
        else {
            return refuse(FoldedWhirError::Binding);
        };
        let layout = &self.arena.layout;
        if request.row_count() != self.arena.row_count
            || layout.codeword_len().ok() != Some(request.codeword_len())
            || layout.node_count().ok() != Some(request.node_count())
        {
            return refuse(FoldedWhirError::Geometry);
        }
        let bases = layout
            .base_limbs(&request.layer_bases()?)
            .map_err(geometry)?;
        let launches = self.arena.encoding().map_err(backend)?;
        self.arena.admit(&launches).map_err(backend)?;
        self.stream
            .upload(self.arena.scratch.offset, &bases)
            .map_err(backend)?;
        run(&*self.stream, &launches)?;
        if let Some(after_encode) = self.after_encode.take() {
            after_encode();
        }
        let mut root = [0; 4];
        let tree = self.arena.tree;
        self.stream
            .download(tree.end() - DIGEST_BYTES, &mut root)
            .map_err(backend)?;
        let mut digest: Digest = [0; 32];
        for (bytes, word) in digest.as_chunks_mut::<8>().0.iter_mut().zip(root) {
            *bytes = word.to_le_bytes();
        }
        let oracle = ResidentLevelZero::new(
            Arc::clone(&self.stream),
            self.arena.clone(),
            binding.oracle_binding(),
        );
        Ok(BackendCommitOutput::new(&request, digest, oracle))
    }
}

fn element([lo, hi]: [u64; 2]) -> F128 {
    F128::from_raw(u128::from(hi) << 64 | u128::from(lo))
}

mod arena;
mod auxiliary;
mod batch;
mod fold;
mod grind;
#[cfg(all(test, feature = "test-utils"))]
mod grind_vectors;
#[cfg(any(feature = "cuda", test))]
mod ingress;
#[cfg(feature = "cuda")]
mod kernels;
mod launch;
mod layout;
mod levels;
mod nonce_search;
mod resident;
pub(crate) mod snapshot;
mod static_rows;
mod stream;

#[cfg(test)]
mod tests;

#[cfg(all(test, not(feature = "cuda")))]
use self::tests::Model;

#[cfg(all(test, not(feature = "cuda")))]
pub(crate) struct TraceModel(Arc<Model>);

#[cfg(all(test, not(feature = "cuda")))]
impl TraceModel {
    pub(crate) fn new(ctx: &ProofContext) -> Self {
        Self(Model::new(&ctx.device().plan))
    }

    pub(crate) fn commit<T: FieldTranscript<F128>>(
        &self,
        ctx: &ProofContext,
        rows: ClaimedRows,
        host: &[BitsRow],
        shape: CheckedCommitShape,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, FoldedWhirOracle), Failure> {
        let plan = &ctx.device().plan;
        let offset =
            rows_offset(plan, host.len()).ok_or_else(|| backend(FoldedWhirError::Geometry))?;
        self.0
            .upload(offset, host.as_flattened())
            .map_err(backend)?;
        commit_claimed_on(
            self.0.clone(),
            plan,
            ctx.whir_workspace(),
            rows,
            shape,
            transcript,
        )
    }
}
