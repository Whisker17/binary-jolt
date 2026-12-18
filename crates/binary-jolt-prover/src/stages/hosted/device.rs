//! Borrowed inputs for lowering a hosted member before its first round.

use super::{HostedOutcome, HostedProver};
use crate::bitz::sparse::SparseSpec;
#[cfg(any(test, feature = "test-utils"))]
pub mod testing;
pub use crate::bitz::bridge::sources::{
    ColumnValues, CycleColumnSpec, Fetched, NativeAffine, NativeKind, NativeRead, PushedRead,
    ReadColumn, SourceColumn,
};
pub use crate::optimized::routers::links::CycleLinkSpec;
use crate::stages::link::cycle::{LinkColumn, LinkProduct};
pub use crate::stages::link::ports::DigitRead;
pub use crate::stages::router::cycles::links::{LinkGroup, LinkOutput, LinkSource, LinkTerm};
use binary_jolt_arith::{
    family::segments::Rect, keccak::KeccakPartition, straddle::Family, BitsRow,
};
use binary_jolt_kernels::link::{FamilyKernel, FusedRecordKernel, RecordKernel, RecordProductNode};
use binary_jolt_kernels::round::{DenseProducts, ProductNodeView};
use binary_jolt_kernels::router::cycle::{CycleSupport, SparseCycleColumn};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::claims::SourceGather;
use binary_jolt_verifier::bitz::bridge::coverage::RecordReduction;
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::stages::link::binary::gf::RecordReduction as BinaryReduction;
use binary_jolt_verifier::stages::link::keccak_port::link::{
    LinkMember, LinkOutput as KeccakLinkOutput,
};
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::reduce::ports::{
    ClassId, Functional, Pointer, PortColumn, PortFamily, PortPoints, WordForm,
};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::stages::router::cycles::ports::PortLinkValues;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::{RoundGroupKey, SumcheckError};
use std::collections::BTreeMap;
use std::ops::{Deref, Range};
use std::sync::{Arc, LazyLock};

/// Inputs used by the member's own round engine. Batch scheduling metadata
/// comes from the member's degree profile and its prefix and joint flags.
pub enum HostedDeviceSpec<'a> {
    Sparse(SparseSpec<'a>),
    ResidentAuxiliary,
    BridgeGather(BridgeGatherSpec<'a>),
    BridgeCertificate(BridgeCertificateSpec<'a>),
    RecordCheck(RecordCheckSpec<'a>),
    KeccakLink(KeccakLinkSpec<'a>),
    BigintRecord(BigintRecordSpec<'a>),
    BinaryRecord(BinaryRecordSpec<'a>),
    Port(PortSpec<'a>),
    PortCarrier(PortCarrierSpec<'a>),
    FamilyReduction(FamilyReductionSpec<'a>),
    AttachedLink(AttachedLinkSpec),
    NativeCycles(NativeCyclesSpec<'a>),
    PortLink(PortLinkSpec<'a>),
    ResidentBigintPrefix(ResidentBigintPrefixSpec),
    ResidentBigintCycle(ResidentBigintCycleSpec),
    JoinedResidentBigintCycle(
        NativeCyclesSpec<'a>,
        ResidentBigintCycleSpec,
        ResidentJoinPosition,
    ),
    ResidentBigintRecord(ResidentBigintRecordSpec),
    ResidentPortLink(ResidentPortLinkSpec<'a>),
}

/// Resident Xbigint prefix gather descriptor (zero host witness).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentBigintPrefixSpec {
    pub gather_index: usize,
    pub exit_fields: usize,
}

/// Order of host-backed cycle terms relative to a resident Xbigint cycle member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentJoinPosition {
    /// Host-backed M terms precede resident Xbigint (`[M, Xbigint]`).
    BeforeResident,
    /// Host-backed scalar straddle terms follow resident Xbigint (`[Xbigint, scalar]`).
    AfterResident,
    /// Host-backed M terms precede and scalar straddle terms follow (`[M, Xbigint, scalar]`).
    AroundResident,
}

/// Resident Xbigint cycle-join descriptor (zero host witness).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentBigintCycleSpec {
    pub log_t: usize,
    pub ported_classes: usize,
    pub sends_scalar_cells: bool,
}

/// Resident Xbigint record-check descriptor (zero host witness).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentBigintRecordSpec {
    pub ordinal: usize,
    pub indicator_count: usize,
    pub log_records: usize,
    pub live: usize,
}

/// Resident port class-link descriptor in `router.cycles` (zero host `port_calls()`).
#[derive(Clone, Copy, Debug)]
pub struct ResidentPortLinkSpec<'a> {
    pub family_id: usize,
    pub rounds: usize,
    pub r_link: &'a [F128],
    pub reg_alphas: &'a [F128],
    pub output_slots: usize,
}

/// Each pair contributes its coefficient times the product of its two
/// multilinear factors. The output indices address the flattened factors.
pub struct BridgeGatherSpec<'a> {
    pub pairs: &'a [[Vec<F128>; 2]],
    pub coefficients: &'a [F128],
    pub outputs: &'a [usize],
    /// One range of pairs per prefix-exit field.
    pub exit_shares: &'a [Range<usize>],
}

/// The P7 certificate's compact factors and masked relation.
pub struct BridgeCertificateSpec<'a> {
    pub tables: &'a [CertificateFactor],
    pub tau: &'a [F128],
    pub live: usize,
    pub digits: usize,
    pub mirror_constant: F128,
    pub mirror_linear: &'a [(F128, usize)],
    pub mirror_quadratic: &'a [(F128, usize, usize)],
}

/// The verifier's pointer certificate and the original committed allocation it reads.
pub struct RecordCheckSpec<'a> {
    pub reduction: &'a RecordReduction,
    pub rows: &'a Arc<[BitsRow]>,
}

/// A factor's stored prefix and constant tail. The final factor holds the
/// record weight. All earlier factors supply endpoint values in order.
pub struct CertificateFactor {
    pub values: Vec<F128>,
    pub default: F128,
}

pub struct KeccakLinkSpec<'a> {
    /// The owning proof partition. Standalone record-kernel fixtures have none.
    pub partition: Option<KeccakPartition>,
    pub kernel: &'a RecordKernel,
    /// The glue's columns in wire order. Other members send no outputs.
    pub outputs: &'a [usize],
    /// Verifier-owned check and wire order for hosted Bytecode verification.
    pub check: Option<(&'a LinkMember, &'a [KeccakLinkOutput])>,
}

/// The legacy lowering reads a packed bank. A folded member instead borrows
/// the masked factors and sends the direct digits followed by J.
pub enum BigintRecordTerminal<'a> {
    Indicators(&'a [u64]),
    Folded(BridgeCertificateSpec<'a>),
}

pub trait BigintRecordSource: Sync {
    fn terminal(&self) -> BigintRecordTerminal<'_>;
}

impl BigintRecordSource for Vec<u64> {
    fn terminal(&self) -> BigintRecordTerminal<'_> {
        BigintRecordTerminal::Indicators(self)
    }
}

impl Deref for dyn BigintRecordSource + '_ {
    type Target = [u64];

    fn deref(&self) -> &Self::Target {
        match self.terminal() {
            BigintRecordTerminal::Indicators(bank) => bank,
            BigintRecordTerminal::Folded(_) => &[],
        }
    }
}

pub struct BigintRecordSpec<'a> {
    pub tables: &'a [Vec<F128>],
    pub products: ProductNodeView<'a>,
    pub indicators: &'a dyn BigintRecordSource,
    /// Wire field count for either terminal.
    pub indicator_count: usize,
    pub words_per_record: usize,
    /// Verifier-owned record reduction for hosted Bytecode verification.
    pub reduction: Option<&'a BigintRecordReduction>,
}

impl<'a> BigintRecordSpec<'a> {
    pub fn terminal(&self) -> BigintRecordTerminal<'a> {
        self.indicators.terminal()
    }

    pub(crate) fn folded(
        source: &'a dyn BigintRecordSource,
        reduction: Option<&'a BigintRecordReduction>,
    ) -> Option<Self> {
        let BigintRecordTerminal::Folded(bridge) = source.terminal() else {
            return None;
        };
        // Keep the legacy product view empty. A bank-only backend must reject
        // the nonempty terminal before copying any tables.
        static EMPTY: LazyLock<Option<DenseProducts<1>>> =
            LazyLock::new(|| DenseProducts::new(vec![vec![F128::from_raw(0)]], Vec::new(), 0).ok());
        Some(Self {
            tables: &[],
            products: EMPTY.as_ref()?.device_view().1,
            indicators: source,
            indicator_count: bridge.digits + 1,
            words_per_record: 0,
            reduction,
        })
    }
}

pub struct BinaryRecordSpec<'a> {
    pub kernel: &'a FusedRecordKernel,
    /// Equality, live and gather weight precede the authenticated reads.
    pub first_output: usize,
    pub reduction: &'a BinaryReduction,
}

pub struct PortSpec<'a> {
    pub kernel: &'a FamilyKernel,
    /// Member-local indices of opened columns.
    pub outputs: &'a [usize],
}

pub struct PortCarrierSpec<'a> {
    pub relation: RecordRelation,
    /// Shared CPU family kernel when host-backed (`None` for device-symbolic carriers).
    pub kernel: Option<&'a FamilyKernel>,
    /// Compact device-only symbolic port family and member view (`Some` for
    /// `FamilyPortRecords::Resident` carriers, `None` for host-backed CPU carriers).
    pub symbolic: Option<SymbolicPortSpec<'a>>,
    pub send: Option<PortSendSpec<'a>>,
}

/// One active chunk lookup table inside a multi-chunk pointer factor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolicPtrChunk {
    /// Bit shift of the chunk within the pointer (`chunk.bits.start`).
    pub shift: usize,
    /// Digit bitmask (`radix - 1`, where `radix = 1 << chunk.bits.len() <= 256`).
    pub mask: usize,
    /// Chunk radix (`mask + 1`, `<= 256`, derived from `PointerLayout::radix`).
    pub radix: usize,
    /// Digit-major lookup table: `dict[digit * width + local_lane]`, where
    /// `width = 1 << (lane_end - lane_start)`. For `MultiPtr`, the read's
    /// constant is folded once into chunk `0`'s `dict` and never into chunks `1..`.
    pub dict: Vec<F128>,
}

/// Public factors and witness reads for device port lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymbolicPortFactor {
    /// Constant `1` everywhere (factorless counting tables, `Equality`
    /// at `m = 0`, or full-cube `Mask`). Zero storage, zero multiplications.
    ConstOne,
    /// Lane mask or constant pointer row.
    /// `values.len() == 1 << (lane_end - lane_start)`. Folded on lane rounds
    /// `lane_start..lane_end` and constant across all record rounds.
    ConstLane { values: Vec<F128> },
    /// Equality over record variables, split at `records / 2`.
    SplitEq {
        record_point: Vec<F128>,
        lane_weights: Option<Vec<F128>>,
    },
    /// Implicit class tile (`PortColumn::Tile { class }`, `low = 0`).
    /// Evaluates to `1` for `g < live` and `0` for `g >= live`, folded via the
    /// 3-piece recurrence `(L_k, b_k)` with `L_0 = live`, `b_0 = 1` (or
    /// identically `0` when `live == 0`).
    Tile { class: ClassId, live: usize },
    /// The multilinear extension of equality restricted to live ranks.
    JointTile {
        record_point: Vec<F128>,
        live: usize,
    },
    /// The scalar trace gather at the word-bit point.
    TraceWeight {
        weight: Omega,
        r_bit: Vec<F128>,
        records: usize,
    },
    /// Logical pushed virtual-view weight (`PortColumn::Pushed { port, view }`)
    /// without tensor-group expansion. Evaluated on-the-fly from `ReadLayout`'s
    /// `Prefix` table for all `m >= 0` (including `m = 0`), independent of `live`.
    Pushed { port: usize, view: PortView },
    /// Single active pointer chunk (`radix <= 256`, derived from
    /// `PointerLayout::radix`). Constant is folded once into `dict[d * width + l]`,
    /// where `width = 1 << (lane_end - lane_start)` and empty-record tail is
    /// `dict[..width]`.
    DictPtr {
        pointer: Pointer,
        bits: usize,
        shift: usize,
        mask: usize,
        radix: usize,
        dict: Vec<F128>,
    },
    /// Multi-chunk pointer read (`chunks.len() >= 2`, each `radix <= 256`).
    /// Constant is folded once into `chunks[0].dict`. Evaluates
    /// `sum_k chunks[k].dict[((ptr(g) >> shift_k) & mask_k) * width + l]` for
    /// `g < live` and `tail[l] = sum_k chunks[k].dict[l]` for `g >= live`.
    MultiPtr {
        pointer: Pointer,
        bits: usize,
        chunks: Vec<SymbolicPtrChunk>,
    },
    /// Mutually exclusive flavour flag (`Functional::Flag(flavour)`).
    /// `1` iff `g < live && local_flavour(g) == flavour`, else `0` (`tail = 0`).
    Flag { flavour: usize },
    /// Record-decoded word read (`Functional::Word(form)`).
    /// Evaluated via `BitLinearMap(r_bit)` on compact `u64` words (`tail = 0`).
    Word { form: WordForm },
}

/// One deduplicated logical family table in [`SymbolicPortSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolicPortTable {
    /// Semantic column source from `PortMember` (`None` only for an appended
    /// factorless `ConstOne` counting table emitted for empty-factor terms).
    pub column: Option<PortColumn>,
    /// Reading member's lane bits for `Pushed`, zero otherwise.
    pub slots: usize,
    /// Start of the family lane variable window `[lane_start, lane_end)`.
    pub lane_start: usize,
    /// End of the family lane variable window `[lane_start, lane_end)`.
    pub lane_end: usize,
    /// Whether this table varies over record variables (`lanes..lanes + records`).
    /// Always `false` when `records == 0`, and for `ConstOne` / `ConstLane`.
    pub records: bool,
    /// Symbolic factor for this table.
    pub factor: SymbolicPortFactor,
}

impl SymbolicPortTable {
    /// Number of lane variables in `[lane_start, lane_end)`.
    pub const fn lane_width(&self) -> usize {
        self.lane_end - self.lane_start
    }

    /// Number of local lane cells (`1 << lane_width()`).
    pub const fn local_lanes(&self) -> usize {
        1usize << self.lane_width()
    }

    /// Empty-record (`g >= live`) tail row of length `local_lanes()` for
    /// witness factors (`DictPtr`, `MultiPtr`, `Flag`, `Word`, `Tile`), or
    /// `None` for non-tailed factors (`ConstOne`, `ConstLane`, `SplitEq`, `Pushed`).
    pub fn tail(&self) -> Option<Vec<F128>> {
        let width = self.local_lanes();
        match &self.factor {
            SymbolicPortFactor::DictPtr { dict, .. } => Some(dict[..width].to_vec()),
            SymbolicPortFactor::MultiPtr { chunks, .. } => {
                let mut tail = vec![F128::zero(); width];
                for chunk in chunks {
                    for (dst, &src) in tail.iter_mut().zip(&chunk.dict[..width]) {
                        *dst += src;
                    }
                }
                Some(tail)
            }
            SymbolicPortFactor::Flag { .. }
            | SymbolicPortFactor::Word { .. }
            | SymbolicPortFactor::Tile { .. } => Some(vec![F128::zero(); width]),
            SymbolicPortFactor::ConstOne
            | SymbolicPortFactor::ConstLane { .. }
            | SymbolicPortFactor::JointTile { .. }
            | SymbolicPortFactor::TraceWeight { .. }
            | SymbolicPortFactor::SplitEq { .. }
            | SymbolicPortFactor::Pushed { .. } => None,
        }
    }
}

/// One member's symbolic projection into its shared [`SymbolicPortFamily`].
pub struct SymbolicPortMember {
    pub relation: RecordRelation,
    pub degrees: Vec<usize>,
    /// Family variable index of the member's first round (`lanes - slots`, in `{0, lanes}`).
    pub offset: usize,
    /// Member-local column index -> shared family table index in `0..tables.len()`.
    pub columns: Vec<usize>,
    /// Ungrouped `(coefficient, node_index)` pairs in `member.check().terms()` order.
    pub terms: Vec<(F128, usize)>,
}

/// Shared device-only symbolic representation of one occupied port family.
pub struct SymbolicPortFamily {
    identity: RoundGroupKey,
    lanes: usize,
    records: usize,
    live: usize,
    tables: Vec<SymbolicPortTable>,
    nodes: Vec<RecordProductNode>,
    opened: BTreeMap<Functional, usize>,
    members: Vec<SymbolicPortMember>,
}

impl SymbolicPortFamily {
    pub(crate) fn new(
        lanes: usize,
        records: usize,
        live: usize,
        tables: Vec<SymbolicPortTable>,
        nodes: Vec<RecordProductNode>,
        opened: BTreeMap<Functional, usize>,
        members: Vec<SymbolicPortMember>,
    ) -> Self {
        Self {
            identity: RoundGroupKey::default(),
            lanes,
            records,
            live,
            tables,
            nodes,
            opened,
            members,
        }
    }

    pub fn identity(&self) -> &RoundGroupKey {
        &self.identity
    }

    pub const fn lanes(&self) -> usize {
        self.lanes
    }

    pub const fn records(&self) -> usize {
        self.records
    }

    pub const fn live(&self) -> usize {
        self.live
    }

    pub fn tables(&self) -> &[SymbolicPortTable] {
        &self.tables
    }

    pub fn nodes(&self) -> &[RecordProductNode] {
        &self.nodes
    }

    pub fn opened(&self) -> &BTreeMap<Functional, usize> {
        &self.opened
    }

    pub fn members(&self) -> &[SymbolicPortMember] {
        &self.members
    }

    /// Borrows the [`SymbolicPortSpec`] view for member `member`.
    pub fn member_spec(&self, member: usize) -> Option<SymbolicPortSpec<'_>> {
        let view = self.members.get(member)?;
        Some(SymbolicPortSpec {
            identity: &self.identity,
            member,
            lanes: self.lanes,
            records: self.records,
            live: self.live,
            tables: &self.tables,
            nodes: &self.nodes,
            opened: &self.opened,
            offset: view.offset,
            columns: &view.columns,
            terms: &view.terms,
        })
    }
}

/// Compact, `O(1)`-in-`T`-and-`live` symbolic lowering of one port family and
/// one member's projection into it, emitted on [`PortCarrierSpec`] for device
/// backends (`FamilyPortRecords::Resident`).
#[derive(Clone, Copy)]
pub struct SymbolicPortSpec<'a> {
    /// Shared family identity matching [`HostedProver::serial_group`].
    pub identity: &'a RoundGroupKey,
    /// Zero-based position of this member within its port family (`0` is the sender).
    pub member: usize,
    /// Family lane variable count `ν = family.lane_bits()`.
    pub lanes: usize,
    /// Family record variable count `m = family.records`.
    pub records: usize,
    /// Live record count bound (`live <= 2^m`). Exact for tiled families
    /// (`Selector::Tiles`); for flag families on device, authoritative `live`
    /// comes from the device record source (`FamilyHistory` or `compact_meta`).
    pub live: usize,
    /// Shared deduplicated logical family tables (one logical `Pushed` per key,
    /// one implicit `Tile`, one `Read` per `(functional, window)` key, plus an
    /// optional trailing factorless `ConstOne` table for empty-factor terms).
    pub tables: &'a [SymbolicPortTable],
    /// Shared unexpanded `RecordProductNode` DAG over `0..tables.len()`.
    /// Nodes `0..tables.len()` are `RecordProductNode::Column(0..tables.len())`;
    /// every subsequent node references strictly smaller node indices.
    /// Structurally independent of sampled challenge values.
    pub nodes: &'a [RecordProductNode],
    /// Family table index (widest lane window) for each opened or sent functional.
    pub opened: &'a BTreeMap<Functional, usize>,
    /// Family variable index of this member's first round (`lanes - slots`, in `{0, lanes}`).
    pub offset: usize,
    /// Member-local column index -> shared family table index in `0..tables.len()`.
    pub columns: &'a [usize],
    /// Ungrouped member terms `(coefficient, node_index)` in `member.check().terms()`
    /// order (`terms.len() == T_raw`, structurally independent of challenge values).
    pub terms: &'a [(F128, usize)],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortTableSpec {
    pub column: PortColumn,
    pub lane_start: usize,
    pub lane_end: usize,
}

/// Replay inputs captured right before `reduce.ports` draws so device Bytecode
/// verification can re-run the verifier's `prepare_ports` on the exact state.
#[cfg(not(target_os = "zkvm"))]
#[derive(Clone, Debug)]
pub struct PortReplaySpec {
    pub before_ports: LaneKeccak,
    pub late_values: PortLinkValues,
    pub keccak_addresses: Vec<F128>,
    pub has_prefix: bool,
}

pub struct PortSendSpec<'a> {
    pub family: &'a PortFamily,
    pub points: &'a PortPoints,
    pub mirror: &'a [Vec<MirrorCoefficients>],
    /// Family table indices from which the endpoint obtains its fields.
    pub opened: &'a BTreeMap<Functional, usize>,
    /// Semantic source and lane window for each shared family table in index order.
    pub tables: &'a [PortTableSpec],
    #[cfg(not(target_os = "zkvm"))]
    pub replay: Option<&'a PortReplaySpec>,
}

/// Resolves against a group in the router's registered cycle-link inputs.
pub struct AttachedLinkSpec {
    pub group_key: usize,
    pub straddle: Option<Family>,
}

pub struct NativeCyclesSpec<'a> {
    /// Matches the key on the registered cycle terms.
    pub group_key: usize,
    pub first: CycleOutputSpec<'a>,
    /// Each subsequent registration and its starting offset in ordered reads.
    pub joined: Vec<(usize, CycleOutputSpec<'a>)>,
}

/// An endpoint's wire order is pushed reads, ordered reads, scalar source
/// slots, then coverage reads. Cached coverage is published separately.
pub struct CycleOutputSpec<'a> {
    pub pushed_reads: &'a [PushedRead],
    /// From the same source weight folded by the round engine, in pushed-read order.
    pub weight_openings: &'a [Option<CycleWeightOpening>],
    pub scalar_slots: &'a [usize],
    pub coverage: &'a [PushedRead],
    /// For cached endpoints, sum the terminal cycle equality over these records.
    pub cached_coverage_cycles: Option<&'a [usize]>,
}

#[derive(Clone, Copy)]
pub struct CycleWeightOpening {
    pub column: usize,
    pub inverse: F128,
}

#[derive(Clone, Copy)]
pub struct CycleTermsSpec<'a> {
    pub group_key: usize,
    pub r_bit: &'a [F128],
    pub columns: &'a [SourceColumn],
    pub weights: &'a [SparseCycleColumn],
    pub extra_weights: &'a [(usize, SparseCycleColumn)],
    pub read_columns: &'a [ReadColumn],
    pub read_order: &'a [usize],
}

/// Borrowed mapped-gather inputs for device-side L2 cycle-weight projection.
#[derive(Clone, Copy, Debug)]
pub struct CycleProjectionSpec<'a> {
    pub gathers: &'a [SourceGather],
    pub alphas: &'a [F128],
    pub record_cycles: &'a [usize],
}

pub struct PortLinkSpec<'a> {
    pub(crate) columns: &'a [LinkColumn],
    pub(crate) terms: &'a [LinkProduct],
    pub outputs: &'a [usize],
}

impl PortLinkSpec<'_> {
    pub fn columns(&self) -> impl ExactSizeIterator<Item = PortLinkColumn<'_>> {
        self.columns.iter().map(|column| column.device_view())
    }

    /// Coefficient, sparse column, and remaining factor columns per term.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (F128, usize, &[usize])> {
        self.terms
            .iter()
            .map(|term| (term.coefficient, term.sparse, term.other.as_slice()))
    }
}

pub enum PortLinkColumn<'a> {
    Dense {
        key: usize,
        values: &'a [F128],
    },
    Sparse(&'a [(usize, F128)]),
    Support(&'a CycleSupport),
    Native {
        key: usize,
        part: PortLinkNativePart<'a>,
        cycles: usize,
    },
    NativeSum {
        key: usize,
        parts: PortLinkNativeSum<'a>,
        cycles: usize,
    },
    One,
}

#[derive(Clone, Copy)]
pub enum PortLinkWord {
    Trace(usize),
    Increment,
    Bytecode(usize),
    Address,
    Code,
}

pub struct PortLinkNativePart<'a> {
    pub word: PortLinkWord,
    pub bit_weights: &'a [F128; 64],
    pub coefficient: F128,
}

pub use crate::stages::link::words::PortLinkNativeSum;
pub use crate::stages::reduce::cycles::family::FamilyReductionSpec;

/// A checked bank before contraction. Each pair indexes a claim and a read
/// in the drawn member. The row point excludes the rectangle's fixed bits.
pub struct FamilyBankRecipe {
    pub rect: Rect,
    pub slot_bits: usize,
    pub point: Vec<F128>,
    pub reads: Vec<(usize, usize)>,
}

pub struct FamilyBankSpec<'a> {
    pub rect: Rect,
    pub slot_bits: usize,
    pub source_index: usize,
    pub sheet_start: usize,
    pub word: usize,
    pub phi: &'a [[F128; 64]],
    pub point: &'a [F128],
    /// The source row interval is sheet-local.
    pub pattern_start: usize,
    pub pattern: &'a [u64],
    pub retained_rows: usize,
}

/// The batch-wide prefix-exit values, in their existing wire order.
pub struct DevicePrefixExit<'a> {
    pub native_claim: F128,
    pub fields: &'a [F128],
}

/// Extra terminal state used by a member after its wire fields are recorded.
/// The registered protocol specifies the size of the wire fields separately.
#[derive(Default)]
pub enum DeviceCompletion {
    #[default]
    Wire,
    NativeCycles {
        /// One scalar per cached registration in wire order.
        coverage: Vec<F128>,
    },
}

/// A member's terminal output in queue order. The point and its idle scale
/// can be reconstructed from the batch point.
pub struct DeviceMemberTerminal {
    pub coefficient: F128,
    pub final_claim: F128,
    pub output_claims: Vec<F128>,
    pub completion: DeviceCompletion,
}

impl DeviceMemberTerminal {
    pub fn complete(
        self,
        member: Box<dyn HostedProver>,
        batch_point: &[F128],
        exit: Option<&DevicePrefixExit<'_>>,
    ) -> Result<HostedOutcome, SumcheckError<F128>> {
        let rounds = member.num_rounds();
        let wrong_rounds = || SumcheckError::WrongNumberOfRounds {
            expected: rounds,
            got: batch_point.len(),
        };
        let (point, scale) = if member.exits() {
            if exit.is_none() {
                return Err(missing_completion("prefix exit"));
            }
            (
                batch_point.get(..rounds).ok_or_else(wrong_rounds)?,
                F128::one(),
            )
        } else {
            if exit.is_some() {
                return Err(missing_completion("prefix member"));
            }
            let head = batch_point
                .len()
                .checked_sub(rounds)
                .ok_or_else(wrong_rounds)?;
            let (idle, point) = batch_point.split_at(head);
            let scale = idle.iter().map(|&r| F128::one() - r).product();
            (point, scale)
        };
        member.complete_from_device(point, &self.output_claims, self.completion)?;
        Ok(HostedOutcome {
            member,
            point: point.to_vec(),
            coefficient: self.coefficient,
            scale,
            final_claim: self.final_claim,
            output_claims: self.output_claims,
            exit_claim: exit.map(|exit| exit.native_claim),
            #[cfg(not(target_os = "zkvm"))]
            exit_fields: exit.map_or_else(Vec::new, |exit| exit.fields.to_vec()),
        })
    }
}

pub(crate) fn missing_completion(kind: &'static str) -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource { kind }
}
