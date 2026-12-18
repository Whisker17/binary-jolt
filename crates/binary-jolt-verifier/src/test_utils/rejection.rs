//! Protocol check names independent of Rust diagnostics and witness values.
use crate::{
    admission::descriptor::DomainError,
    error::{BinaryJoltVerifierError as Error, ProofDecodeError as Decode},
    format::FormatError,
    grinding::GrindingError,
    whir::error::{WhirError, WhirPart, WhirPhase},
};
use jolt_verifier::error::VerifierError as Upstream;

use crate::{
    commitment::BitsGeometry,
    whir::params::{OpeningSite, Schedule},
};
use std::collections::BTreeMap;

pub const BATCHES: [&str; 7] = [
    "spartan.outer",
    "router.slots",
    "router.cycles",
    "memory.read",
    "memory.value",
    "memory.bytecode",
    "reduce.cycles",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    Batches,
    Wire,
    Whir,
    Exempt(&'static str),
}

enum Scope {
    Single(Coverage),
    EveryBatch,
    Halt,
    Predicate,
    Backend,
}

// The classifier can only return a declared reason. Declaring one also
// determines its instances and which fixture must witness each instance.
macro_rules! reasons {
    ($($id:ident => $name:literal, $scope:expr;)*) => {
        #[derive(Clone, Copy)]
        pub enum Reason { $($id,)* }
        impl Reason {
            const ALL: &'static [(Self,Scope)] = &[$((Self::$id,$scope),)*];
            pub fn label(self)->&'static str {
                match self {$(Self::$id=>$name,)*}
            }
        }
    };
}

reasons! {
    HeaderRegistration => "header.registration", Scope::Single(Coverage::Wire);
    HeaderTrace => "header.trace", Scope::Single(Coverage::Wire);
    HeaderRam => "header.ram", Scope::Single(Coverage::Wire);
    HeaderRestriction => "header.restriction", Scope::Single(Coverage::Exempt("The row policy and public configuration are fixed by preprocessing."));
    HeaderContext => "header.context", Scope::Single(Coverage::Wire);
    HeaderDimension => "header.dimension", Scope::Single(Coverage::Exempt("Other dimensions are fixed by the registered public program."));
    Descriptor => "descriptor", Scope::Single(Coverage::Wire);
    FormatTruncated => "format.truncated", Scope::Single(Coverage::Wire);
    FormatMagic => "format.magic", Scope::Single(Coverage::Wire);
    FormatEpoch => "format.epoch", Scope::Single(Coverage::Wire);
    FormatKind => "format.kind", Scope::Single(Coverage::Wire);
    FormatRoute => "format.route", Scope::Single(Coverage::Wire);
    FormatPolicy => "format.policy", Scope::Single(Coverage::Exempt("The registered native route fixes the policy."));
    DecodeDimensions => "decode.dimensions", Scope::Single(Coverage::Wire);
    DecodeTruncated => "decode.truncated", Scope::Single(Coverage::Wire);
    DecodeLength => "decode.length", Scope::Single(Coverage::Wire);
    DecodeScheme => "decode.scheme", Scope::Single(Coverage::Wire);
    DecodeTrailing => "decode.trailing", Scope::Single(Coverage::Wire);
    DecodeShape => "decode.shape", Scope::Single(Coverage::Wire);
    HeaderTraceLimit => "header.trace_limit", Scope::Single(Coverage::Wire);
    DecodeDifficulty => "decode.difficulty", Scope::Single(Coverage::Exempt("The registered row fixes the phase table."));
    DecodeResource => "decode.resource", Scope::Single(Coverage::Exempt("Admitted native geometry bounds body allocations."));
    Terminal => "terminal", Scope::EveryBatch;
    Sumcheck => "sumcheck", Scope::EveryBatch;
    Upstream => "upstream", Scope::Single(Coverage::Exempt("The native driver fixes opening IDs, degrees and batch geometry."));
    Grinding => "grinding", Scope::Single(Coverage::Exempt("Decoding fixes nonce shape and the phase table."));
    HeaderTraceZero => "header.trace_zero", Scope::Single(Coverage::Exempt("The wire reader rejects zero as decode.dimensions."));
    HeaderRamMin => "header.ram_min", Scope::Single(Coverage::Exempt("The wire reader rejects undersized RAM as decode.dimensions."));
    HeaderLayout => "header.layout", Scope::Single(Coverage::Exempt("Admitted bytecode and RAM masks fit the single sheet."));
    HeaderRamRange => "header.ram_range", Scope::Single(Coverage::Exempt("Admitted RAM exponents bound address arithmetic."));
    StatementAdvice => "statement.advice", Scope::Single(Coverage::Wire);
    StatementLayout => "statement.layout", Scope::Single(Coverage::Wire);
    StatementCanonical => "statement.canonical", Scope::Single(Coverage::Wire);
    StatementAddress => "statement.address", Scope::Single(Coverage::Wire);
    StatementRamBound => "statement.ram_bound", Scope::Single(Coverage::Exempt("Canonical memory layout bounds the RAM domain."));
    StatementRamSize => "statement.ram_size", Scope::Single(Coverage::Wire);
    StatementInputs => "statement.inputs", Scope::Single(Coverage::Wire);
    StatementOutputs => "statement.outputs", Scope::Single(Coverage::Wire);
    StatementIo => "statement.io", Scope::Single(Coverage::Exempt("Canonical segment geometry and input lengths are checked first."));
    StatementIoRange => "statement.io_range", Scope::Single(Coverage::Wire);
    StatementImageIo => "statement.image_io", Scope::Single(Coverage::Wire);
    StatementImageRange => "statement.image_range", Scope::Single(Coverage::Wire);
    StatementCode => "statement.code", Scope::Single(Coverage::Wire);
    HeaderPcAlignment => "header.pc_alignment", Scope::Single(Coverage::Wire);
    HeaderPcBase => "header.pc_base", Scope::Single(Coverage::Wire);
    HeaderPcRange => "header.pc_range", Scope::Single(Coverage::Wire);
    HeaderPcExtent => "header.pc_extent", Scope::Single(Coverage::Exempt("RV64I has a contiguous grid. Only expansion grids have odd tails."));
    Halt => "halt", Scope::Halt;
    HeaderRows => "header.rows", Scope::Single(Coverage::Exempt("The admitted trace mask bounds a single sheet."));
    Advice => "advice", Scope::Single(Coverage::Exempt("No advice on the public path."));
    Family => "family", Scope::Single(Coverage::Exempt("RV64I has no extension families."));
    Transcript => "transcript", Scope::Single(Coverage::Exempt("The admitted row fixes the draw plan."));
    Continuation => "continuation", Scope::Single(Coverage::Exempt("No continuations on the public path."));
    Planner => "planner", Scope::Single(Coverage::Exempt("Planned proofs are outside registered native verification."));
    Backend => "backend", Scope::Backend;
    Pow => "pow", Scope::Predicate;
    OpenTransparentDigest => "open.transparent.digest", Scope::Single(Coverage::Batches);
    OpenTransparentEvaluation => "open.transparent.evaluation", Scope::Single(Coverage::Batches);
    OpenTransparentShape => "open.transparent.shape", Scope::Single(Coverage::Exempt("Decoding and the checked statement fix the table and points."));
}

impl Reason {
    fn in_batch(self, batch: &str) -> String {
        format!("{batch}.{}", self.label())
    }
    fn at_site(self, site: usize) -> String {
        format!("{}.{site}", self.label())
    }
}
fn domain(error: &DomainError) -> Reason {
    match error {
        DomainError::Context("header registration") => Reason::HeaderRegistration,
        DomainError::Dimension("trace") => Reason::HeaderTrace,
        DomainError::Dimension("RAM" | "ram") => Reason::HeaderRam,
        DomainError::Restriction(_) => Reason::HeaderRestriction,
        DomainError::Context(_) => Reason::HeaderContext,
        DomainError::Dimension(_) => Reason::HeaderDimension,
        DomainError::Format(..)
        | DomainError::NotAdmitted
        | DomainError::DescriptorLength
        | DomainError::Truncated
        | DomainError::TrailingBytes
        | DomainError::SchemaVersion
        | DomainError::Unknown(..)
        | DomainError::RecordDomains
        | DomainError::TraceExponentTooLarge { .. }
        | DomainError::Declarations
        | DomainError::NativeGeometry
        | DomainError::Resource(..)
        | DomainError::KeccakGeometry
        | DomainError::Geometry => Reason::Descriptor,
    }
}

fn decode(error: &Decode) -> Reason {
    match error {
        Decode::Format(format) => match format {
            FormatError::Truncated => Reason::FormatTruncated,
            FormatError::WrongMagic => Reason::FormatMagic,
            FormatError::WrongEpoch { .. } => Reason::FormatEpoch,
            FormatError::UnknownKind(_) => Reason::FormatKind,
            FormatError::DisallowedKind(_) => Reason::FormatRoute,
            FormatError::UnsupportedPolicy => Reason::FormatPolicy,
        },
        Decode::Descriptor(error) => domain(error),
        Decode::Dimensions => Reason::DecodeDimensions,
        Decode::Truncated => Reason::DecodeTruncated,
        Decode::Length => Reason::DecodeLength,
        Decode::Scheme => Reason::DecodeScheme,
        Decode::TrailingBytes => Reason::DecodeTrailing,
        Decode::ProofShape => Reason::DecodeShape,
        Decode::TraceExponentTooLarge(_) => Reason::HeaderTraceLimit,
        Decode::GrindingDifficulty { .. } => Reason::DecodeDifficulty,
        Decode::Planner(_) | Decode::RecordCountBucket => Reason::Planner,
        Decode::Resource(_) => Reason::DecodeResource,
    }
}

fn upstream(error: &Upstream) -> Reason {
    match error {
        Upstream::StageClaimOutputMismatch { .. } => Reason::Terminal,
        Upstream::StageClaimSumcheckFailed { .. } => Reason::Sumcheck,
        Upstream::ProtocolConfigMismatch { .. }
        | Upstream::ProtocolAxisUnimplemented { .. }
        | Upstream::MissingProofPayload { .. }
        | Upstream::MissingPreprocessingPayload { .. }
        | Upstream::ExpectedClearProof { .. }
        | Upstream::ExpectedCommittedProof { .. }
        | Upstream::UnexpectedBlindFoldProof
        | Upstream::MissingBlindFoldProof
        | Upstream::UnexpectedOpeningClaims
        | Upstream::MissingOpeningClaim { .. }
        | Upstream::UnexpectedOpeningClaim { .. }
        | Upstream::MissingVectorCommitmentSetup
        | Upstream::InvalidVectorCommitmentCapacity { .. }
        | Upstream::MemoryLayoutMismatch
        | Upstream::InputTooLarge { .. }
        | Upstream::OutputTooLarge { .. }
        | Upstream::InvalidTraceLength { .. }
        | Upstream::InvalidRamK { .. }
        | Upstream::InvalidMemoryLayout { .. }
        | Upstream::InvalidPrecommittedSchedule { .. }
        | Upstream::InvalidCommittedProgram { .. }
        | Upstream::MissingStageClaimChallenge { .. }
        | Upstream::ChallengeDraw(..)
        | Upstream::MissingStageClaimDerived { .. }
        | Upstream::StageClaimOpeningMismatch { .. }
        | Upstream::BatchMemberRoundDegreeCountMismatch { .. }
        | Upstream::BatchDegreeScheduleAllocationFailed { .. }
        | Upstream::StageClaimPublicInputFailed { .. }
        | Upstream::InvalidCommitmentCount { .. }
        | Upstream::MissingFinalOpeningCommitment { .. }
        | Upstream::FinalOpeningBatchFailed { .. }
        | Upstream::FinalOpeningVerificationFailed { .. }
        | Upstream::BlindFoldConstructionFailed { .. }
        | Upstream::BlindFoldVerificationFailed { .. }
        | Upstream::UnsupportedInstruction { .. }
        | Upstream::EntryNotInstruction { .. }
        | Upstream::InvalidFieldInlineBytecode { .. }
        | Upstream::PreprocessingDigestFailed { .. }
        | Upstream::PowDifficulty
        | Upstream::ProofOfWorkRejected { .. }
        | Upstream::TranscriptRejected
        | Upstream::NargNotConsumed => Reason::Upstream,
    }
}

pub fn decode_name(error: &Decode) -> &'static str {
    decode(error).label()
}

macro_rules! parts {
    ($($id:ident => $name:literal,)*) => {
        const PARTS:&[WhirPart]=&[$(WhirPart::$id,)*];
        fn part(part:WhirPart)->&'static str {match part { $(WhirPart::$id=>$name,)* }}
    };
}
parts! {
    Rows => "rows",
    ColumnPoint => "column_point",
    CyclePoint => "cycle_point",
    Columns => "columns",
    LaneValues => "lane_values",
    Levels => "levels",
    Rounds => "rounds",
    FinalValues => "final_values",
    Leaves => "leaves",
    Digests => "digests",
    Nonce => "nonce",
    BytecodeRowPoint => "bytecode_row_point",
    ImageRowPoint => "image_row_point",
    RowPoint => "row_point",
    Overflow => "overflow",
    CommitSamples => "commit_samples",
}

fn phase(phase: WhirPhase) -> &'static str {
    match phase {
        WhirPhase::Bridge => "bridge",
        WhirPhase::Fold => "fold",
        WhirPhase::Positions => "positions",
        WhirPhase::Batch => "batch",
        WhirPhase::Closing => "closing",
    }
}

const SHAPE: Coverage = Coverage::Exempt(
    "The admitted schedule fixes the lengths, parameters and nonce presence before replay.",
);
const RESOURCE: Coverage =
    Coverage::Exempt("Requires an allocation failure or overflow outside admitted geometry.");
const DEEP: Coverage =
    Coverage::Exempt("The largest fixture has two levels. Deeper schedules repeat this check.");

macro_rules! whir_checks {
    ($($id:ident $(($($arg:ident:$ty:ty),+))? => $label:expr, $instances:expr;)*) => {
        enum WhirCheck { $($id $(($($ty),+))?,)* }
        impl WhirCheck {
            fn name(self,stage:&str)->String {
                let label:String=match self {$(Self::$id $(($($arg),+))? => $label,)*};
                format!("{stage}.whir.{label}")
            }

            fn inventory(add:&mut impl FnMut(String,Coverage)) {
                $(for (check,coverage) in $instances {add(check.name("open"),coverage);})*
            }
        }
    };
}

fn schedules() -> impl Iterator<Item = Schedule> {
    (1..=26).filter_map(|log_rows| Schedule::new(BitsGeometry { log_rows }).ok())
}

fn levels() -> impl Iterator<Item = usize> {
    schedules().flat_map(|s| 0..s.levels().len())
}

fn sites() -> impl Iterator<Item = (usize, WhirPhase, bool)> {
    schedules().flat_map(|s| {
        s.grind_sites(true, None)
            .filter_map(|site| match site {
                OpeningSite::Grind {
                    level, phase, bits, ..
                } => Some((level, phase, bits.is_some())),
                OpeningSite::CommitSamples(_) | OpeningSite::Samples { .. } => None,
            })
            .collect::<Vec<_>>()
    })
}

fn level_coverage(level: usize) -> Coverage {
    if level < 2 {
        Coverage::Whir
    } else {
        DEEP
    }
}

whir_checks! {
    Setup => "setup".into(), [(WhirCheck::Setup,SHAPE)];
    Shape(p:WhirPart) => format!("shape.{}",part(p)),
        PARTS.iter().map(|&p|(WhirCheck::Shape(p),SHAPE));
    Resource(p:WhirPart) => format!("resource.{}",part(p)),
        PARTS.iter().map(|&p|(WhirCheck::Resource(p),RESOURCE));
    Schedule(level:usize) => format!("level.{level}.schedule"),
        schedules().flat_map(|s|0..=s.levels().len()).map(|i|(WhirCheck::Schedule(i),SHAPE));
    Count(level:usize,p:WhirPart) => format!("level.{level}.count.{}",part(p)),
        levels().flat_map(|i|[WhirPart::Leaves,WhirPart::Digests].map(|p|(WhirCheck::Count(i,p),level_coverage(i))));
    Power(level:usize,p:WhirPhase) => format!("level.{level}.{}.pow",phase(p)),
        sites().filter(|&(_,_,priced)|priced).map(|(i,p,_)|{
            let at=if p==WhirPhase::Closing {i.saturating_sub(1)} else {i};
            (WhirCheck::Power(i,p),level_coverage(at))
        });
    Nonce(level:usize,p:WhirPhase) => format!("level.{level}.{}.nonce",phase(p)),
        sites().map(|(i,p,_)|(WhirCheck::Nonce(i,p),SHAPE));
    Authentication(level:usize) => format!("level.{level}.authentication"),
        levels().map(|i|(WhirCheck::Authentication(i),level_coverage(i)));
    Final => "final.code".into(), [(WhirCheck::Final,Coverage::Whir)];
    Identity => "closing.identity".into(), [(WhirCheck::Identity,Coverage::Whir)];
}

/// Public RV64I checks over the registered trace schedules. Different rows
/// and rounds may reach the same check.
pub fn inventory() -> BTreeMap<String, Coverage> {
    let mut names = BTreeMap::new();
    let mut add = |name: String, coverage| {
        if let Some(old) = names.insert(name.clone(), coverage) {
            assert_eq!(old, coverage, "{name}");
        }
    };
    for &(reason, ref scope) in Reason::ALL {
        match scope {
            Scope::Single(coverage) => add(reason.label().to_owned(), *coverage),
            Scope::EveryBatch => {
                for batch in BATCHES {
                    add(reason.in_batch(batch), Coverage::Batches);
                }
            }
            Scope::Halt => add(reason.in_batch("memory.bytecode"), Coverage::Wire),
            Scope::Predicate => {
                for (index, batch) in ["spartan.outer", "memory.read"].into_iter().enumerate() {
                    add(format!("{batch}.{}", reason.at_site(index)), Coverage::Whir);
                }
            }
            Scope::Backend => {
                for stage in ["commit", "open"] {
                    add(
                        reason.in_batch(stage),
                        Coverage::Exempt("Both in-scope schemes have typed backend errors."),
                    );
                }
            }
        }
    }
    add(WhirCheck::Setup.name("commit"), SHAPE);
    WhirCheck::inventory(&mut add);
    names
}

fn whir(error: &WhirError) -> WhirCheck {
    match error {
        WhirError::Shape { part: p, .. } => WhirCheck::Shape(*p),
        WhirError::CountMismatch { level, part: p, .. } => WhirCheck::Count(*level, *p),
        WhirError::PhaseProofOfWork {
            phase: p, level, ..
        } => WhirCheck::Power(*level, *p),
        WhirError::NonceShape {
            phase: p, level, ..
        } => WhirCheck::Nonce(*level, *p),
        WhirError::MerkleAuthentication { level } => WhirCheck::Authentication(*level),
        WhirError::FinalCodeMismatch { .. } => WhirCheck::Final,
        WhirError::ClosingIdentityMismatch => WhirCheck::Identity,
        WhirError::InvalidSchedule { level } => WhirCheck::Schedule(*level),
        WhirError::Allocation { part: p } | WhirError::LengthOverflow { part: p } => {
            WhirCheck::Resource(*p)
        }
        WhirError::Wire { .. }
        | WhirError::Transcript
        | WhirError::JoinFormatMismatch
        | WhirError::HashSuiteMismatch { .. }
        | WhirError::ParameterSetMismatch { .. }
        | WhirError::UnsupportedParameterSet { .. }
        | WhirError::MissingParameters { .. }
        | WhirError::IncompatibleTraceSource { .. }
        | WhirError::UnsupportedGeometry { .. }
        | WhirError::GeometryMismatch { .. }
        | WhirError::PointEvaluation(..)
        | WhirError::StaticGeometryMismatch { .. }
        | WhirError::StaticOpeningContextMismatch { .. } => WhirCheck::Setup,
    }
}

pub fn rejection_name(error: &Error) -> String {
    match error {
        Error::Batch { batch, source } => {
            let name = if let Error::TerminalMismatch { .. } = source.as_ref() {
                Reason::Terminal.label().to_owned()
            } else if let Error::Verifier(err) = source.as_ref() {
                upstream(err).label().to_owned()
            } else {
                rejection_name(source)
            };
            return format!("{batch}.{name}");
        }
        Error::TerminalMismatch { batch } => return Reason::Terminal.in_batch(batch),
        Error::Verifier(Upstream::StageClaimSumcheckFailed { stage, .. }) => {
            return Reason::Sumcheck.in_batch(stage)
        }
        Error::Verifier(err) => upstream(err),
        Error::Grinding(why) => match why {
            GrindingError::PredicateFailed { site } => return Reason::Pow.at_site(*site),
            GrindingError::Exhausted { .. }
            | GrindingError::NonceOutOfRange { .. }
            | GrindingError::MissingNonce { .. }
            | GrindingError::LeftoverNonces
            | GrindingError::PlanMismatch { .. }
            | GrindingError::PlanNotExhausted => Reason::Grinding,
        },
        Error::CommitPhase(source) | Error::Opening(source) => {
            let stage = if matches!(error, Error::CommitPhase(_)) {
                "commit"
            } else {
                "open"
            };
            return match source.downcast_ref::<WhirError>() {
                Some(e) => whir(e).name(stage),
                None => format!("{stage}.{}", Reason::Backend.label()),
            };
        }
        Error::Descriptor(e) | Error::InvalidHeader(e) => domain(e),
        Error::Wire {
            at: 0 | 4 | 8,
            error: Decode::Truncated,
        } => Reason::FormatTruncated,
        Error::Wire { error: e, .. } | Error::ProofDecode(e) | Error::ProofShape(e) => decode(e),
        Error::TraceExponentZero => Reason::HeaderTraceZero,
        Error::TraceExponentTooLarge(_) => Reason::HeaderTraceLimit,
        Error::RamExponentTooSmall { .. } => Reason::HeaderRamMin,
        Error::Layout(_) => Reason::HeaderLayout,
        Error::RamRangeOverflow => Reason::HeaderRamRange,
        Error::AdviceNotEmpty => Reason::StatementAdvice,
        Error::MemoryLayout(_) => Reason::StatementLayout,
        Error::NonCanonicalMemoryLayout => Reason::StatementCanonical,
        Error::LowestAddressMismatch => Reason::StatementAddress,
        Error::RamBound(_) => Reason::StatementRamBound,
        Error::RamTooLarge => Reason::StatementRamSize,
        Error::InputsTooLong => Reason::StatementInputs,
        Error::OutputsTooLong => Reason::StatementOutputs,
        Error::PublicIo(_) => Reason::StatementIo,
        Error::IoRangeTooLarge => Reason::StatementIoRange,
        Error::ImageInsideIo { .. } => Reason::StatementImageIo,
        Error::ImageOutsideRam { .. } => Reason::StatementImageRange,
        Error::CodeOutsideRam { .. } => Reason::StatementCode,
        Error::FinalPcMisaligned { .. } => Reason::HeaderPcAlignment,
        Error::FinalPcBelowBase { .. } => Reason::HeaderPcBase,
        Error::FinalPcPastRange { .. } => Reason::HeaderPcRange,
        Error::FinalPcPastExtent { .. } => Reason::HeaderPcExtent,
        Error::FinalPcNotHalt { .. } => Reason::Halt,
        Error::RowExponentTooLarge { .. } => Reason::HeaderRows,
        Error::AdvisedExecution(_) | Error::Advice(_) => Reason::Advice,
        Error::Integer(_)
        | Error::PortTermLimit(_)
        | Error::FamilyExponentCount { .. }
        | Error::FamilyExponent { .. }
        | Error::UnprovedFamily { .. } => Reason::Family,
        Error::NativeTranscript(_) | Error::Transcript(_) => Reason::Transcript,
        Error::ContinuationShape
        | Error::ContinuationStatement { .. }
        | Error::ContinuationUncertified
        | Error::ContinuationRequiresJoin
        | Error::ContinuationSnapshotSize => Reason::Continuation,
    }
    .label()
    .into()
}
