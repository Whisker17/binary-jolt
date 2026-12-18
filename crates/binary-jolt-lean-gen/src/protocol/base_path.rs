//! The base-path batches read from the verifier's own objects.
//!
//! Batch order, each batch's rounds and degree cap, and each present member's rounds and offset
//! come from `proof::geometry_for_layout` and `Schedule::hosts()` at the exact layout, checked
//! equal to the geometry of a batch value built at that layout. Batch names are the ones the
//! verifier reports for the batch struct's stage label. Member order, member names and member relation
//! types come from the `<batch>_members!` callback macro that `#[derive(SumcheckBatch)]` exports
//! for every `stages/*/mod.rs` batch struct, so no member list is restated here. Each member's
//! `RelationId` is `SymbolicSumcheck::id()` of the member's `ConcreteSumcheck::Symbolic` type,
//! so every relation found here has a `SymbolicSumcheck` implementor by construction. Each
//! present member's rounds, degree and expressions come from that `SymbolicSumcheck` object and
//! its aliases from `ConcreteSumcheck::aliased_output_openings`; the ids it uses are read off its
//! expressions.

use std::collections::BTreeSet;
use std::fmt::Debug;
use std::sync::Arc;

use binary_jolt_arith::{Layout, LANE_ROWS};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::ids::{
    BytecodeCycleDerived, ChallengeId, DerivedId, OpeningId, PolynomialId, RelationId,
    RouterShortDerived, VirtualPolynomial,
};
use binary_jolt_verifier::proof::geometry_for_layout;
use binary_jolt_verifier::public::routes::RouteTensors;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, MemoryBytecodeBatchSumchecks,
};
use binary_jolt_verifier::stages::memory::read::{
    MemoryReadBatchSumchecks, RamOutputCheck, RamReadChecking, RegistersReadChecking,
};
use binary_jolt_verifier::stages::memory::value::{
    MemoryValueBatchSumchecks, RamValEvaluation, RegistersValEvaluation,
};
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReduction, BytecodeReadCycle, ChunkMirror, RamRaProduct, ReduceCyclesBatchSumchecks,
};
use binary_jolt_verifier::stages::router::cycles::{
    RouterCycleBranch, RouterCycleCompare, RouterCycleMemory, RouterCycleShift, RouterCycleVariant,
    RouterCyclesBatchSumchecks,
};
use binary_jolt_verifier::stages::router::slots::{RouterShortLane, RouterSlotsBatchSumchecks};
use binary_jolt_verifier::stages::spartan::lane::{SpartanLaneBatchSumchecks, SpartanOuter};
use jolt_claims::{Expr, Source, SymbolicSumcheck};
use jolt_field::{Zero, F128};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;

use super::id_enum::{tag, Named};

/// Constructor tags `(enum, constructor)` of the ids that some expressions use.
pub(crate) type Tags = BTreeSet<(&'static str, String)>;

/// A claim expression over the verifier's id types, instantiated at `F128`.
pub(crate) type ClaimExpr = Expr<F128, OpeningId, DerivedId, ChallengeId>;

/// What `SymbolicSumcheck` and `ConcreteSumcheck` say about one present member.
pub(crate) struct Detail {
    /// `SymbolicSumcheck::rounds()`.
    pub(crate) rounds: usize,
    /// `SymbolicSumcheck::degree()`.
    pub(crate) degree: usize,
    /// `SymbolicSumcheck::input_expression()`.
    pub(crate) input: ClaimExpr,
    /// `SymbolicSumcheck::output_expression()`.
    pub(crate) output: ClaimExpr,
    /// `ConcreteSumcheck::aliased_output_openings()`: (aliased output, canonical opening).
    pub(crate) aliases: Vec<(OpeningId, OpeningId)>,
}

/// One member of a batch struct, in declaration order.
pub(crate) struct Member {
    /// The field name in the batch struct.
    pub(crate) name: &'static str,
    /// `SymbolicSumcheck::id()` of the member's symbolic relation.
    pub(crate) relation: RelationId,
    /// Whether the field is `Option`.
    pub(crate) optional: bool,
    /// The member's symbolic data, when it is present.
    pub(crate) detail: Option<Detail>,
}

impl Member {
    /// The tags of the ids in the member's input and output expressions, when it is present.
    pub(crate) fn tags(&self) -> Option<Tags> {
        self.detail.as_ref().map(Detail::tags)
    }
}

/// One batch of `Schedule::hosts()`, with every declared member.
pub(crate) struct Batch {
    /// The batch's nonce owner, which names it.
    pub(crate) host: RoundBatch,
    /// The batch name the verifier reports, such as `spartan.outer`.
    pub(crate) name: String,
    /// The batch round count: the length of the `BatchPrelude`'s degree schedule.
    pub(crate) rounds: usize,
    /// The batch degree cap: the largest degree in that schedule.
    pub(crate) degree: usize,
    /// `(rounds, offset)` of each member of the `BatchPrelude`, in order.
    pub(crate) windows: Vec<(usize, usize)>,
    /// The members of the batch struct in declaration order, present or not.
    pub(crate) members: Vec<Member>,
}

/// Records the tag of `value` under its enum.
fn insert<T: Named + Debug>(tags: &mut Tags, value: &T) {
    let _ = tags.insert((T::NAME, tag(value)));
}

fn opening_tags(opening: OpeningId, tags: &mut Tags) {
    insert(tags, &opening.polynomial);
    match opening.polynomial {
        PolynomialId::Committed(p) => insert(tags, &p),
        PolynomialId::Virtual(p) => {
            insert(tags, &p);
            if let VirtualPolynomial::RouterFold(router) = p {
                insert(tags, &router);
            }
        }
        PolynomialId::Static(p) => insert(tags, &p),
    }
}

fn derived_tags(derived: DerivedId, tags: &mut Tags) {
    insert(tags, &derived);
    match derived {
        DerivedId::SpartanOuter(d) => insert(tags, &d),
        DerivedId::RouterShort(d) => {
            insert(tags, &d);
            if let RouterShortDerived::RouteWeight(router) = d {
                insert(tags, &router);
            }
        }
        DerivedId::RouterCycle(router, d) => {
            insert(tags, &router);
            insert(tags, &d);
        }
        DerivedId::RegistersReadChecking(d) | DerivedId::RamReadChecking(d) => insert(tags, &d),
        DerivedId::RamOutputCheck(d) => insert(tags, &d),
        DerivedId::RegistersValEvaluation(d) => insert(tags, &d),
        DerivedId::RamValEvaluation(d) => insert(tags, &d),
        DerivedId::BytecodeReadAddress(d) => insert(tags, &d),
        DerivedId::BytecodeReadCycle(d) => {
            insert(tags, &d);
            match d {
                BytecodeCycleDerived::BytecodeFold(weight)
                | BytecodeCycleDerived::Weight(weight) => {
                    insert(tags, &weight);
                }
                BytecodeCycleDerived::CaptureFold
                | BytecodeCycleDerived::CaptureWeight
                | BytecodeCycleDerived::AddressFold
                | BytecodeCycleDerived::AddressWeight => {}
            }
        }
        DerivedId::RamRaProduct(d) => insert(tags, &d),
        DerivedId::BitsReduction(d) => insert(tags, &d),
        DerivedId::ImageInitEval(d) => insert(tags, &d),
        DerivedId::ChunkMirror(d) => insert(tags, &d),
        DerivedId::LinkCycleGf(d) | DerivedId::LinkCycleCl(d) => insert(tags, &d),
    }
}

fn challenge_tags(challenge: ChallengeId, tags: &mut Tags) {
    insert(tags, &challenge);
    match challenge {
        ChallengeId::RouterShort(c) => insert(tags, &c),
        ChallengeId::RegistersReadChecking(c) => insert(tags, &c),
        ChallengeId::RamValEvaluation(c) => insert(tags, &c),
        ChallengeId::BytecodeReadAddress(c) => insert(tags, &c),
        ChallengeId::RamRaProduct(c) => insert(tags, &c),
        ChallengeId::BitsReduction(c) => insert(tags, &c),
        ChallengeId::RegistersValEvaluation(c) => insert(tags, &c),
        ChallengeId::LinkCycleGf(c) | ChallengeId::LinkCycleCl(c) => insert(tags, &c),
        ChallengeId::LinkCycleKeccak(_) => {}
    }
}

impl Detail {
    /// Reads the symbolic data of `symbolic` and the aliases of its concrete relation.
    fn of<S>(symbolic: &S, aliases: Vec<(OpeningId, OpeningId)>) -> Self
    where
        S: SymbolicSumcheck<
            OpeningId = OpeningId,
            DerivedId = DerivedId,
            ChallengeId = ChallengeId,
        >,
    {
        Self {
            rounds: symbolic.rounds(),
            degree: symbolic.degree(),
            input: symbolic.input_expression::<F128>(),
            output: symbolic.output_expression::<F128>(),
            aliases,
        }
    }

    /// The tags of every id in the input and output expressions.
    fn tags(&self) -> Tags {
        let mut tags = Tags::new();
        for expression in [&self.input, &self.output] {
            for factor in expression.terms.iter().flat_map(|term| &term.factors) {
                match *factor {
                    Source::Opening(o) => opening_tags(o, &mut tags),
                    Source::Derived(d) => derived_tags(d, &mut tags),
                    Source::Challenge(c) => challenge_tags(c, &mut tags),
                }
            }
        }
        tags
    }
}

/// `SymbolicSumcheck::id()` of the symbolic relation `S`.
fn relation_of<S: SymbolicSumcheck<RelationId = RelationId>>() -> RelationId {
    S::id()
}

/// One member of an `instance` batch: required members are always present, optional ones when
/// the batch value has them.
macro_rules! member {
    (required, $member:ident, $relation:ident, $batch:ident) => {
        Member {
            name: stringify!($member),
            relation: relation_of::<<$relation<F128> as ConcreteSumcheck<F128>>::Symbolic>(),
            optional: false,
            detail: Some(Detail::of(
                ConcreteSumcheck::<F128>::symbolic(&$batch.$member),
                <$relation<F128> as ConcreteSumcheck<F128>>::aliased_output_openings(),
            )),
        }
    };
    (optional, $member:ident, $relation:ident, $batch:ident) => {
        Member {
            name: stringify!($member),
            relation: relation_of::<<$relation<F128> as ConcreteSumcheck<F128>>::Symbolic>(),
            optional: true,
            detail: $batch.$member.as_ref().map(|member| {
                Detail::of(
                    ConcreteSumcheck::<F128>::symbolic(member),
                    <$relation<F128> as ConcreteSumcheck<F128>>::aliased_output_openings(),
                )
            }),
        }
    };
}

/// The callback given to a `<batch>_members!` macro; it returns the batch label and the members.
/// `(instance batch)` reads each member from the batch value `batch`.
macro_rules! members {
    ((instance $batch:ident) batch = $name:ident, label = $label:literal,
     aggregates = { $($aggregate:tt)* }, shape = $shape:ident,
     members = [ $({name: $member:ident, relation: $relation:ident, presence: $presence:ident},)+ ]) => {
        ($label, vec![ $( member!($presence, $member, $relation, $batch) ),+ ])
    };
}

/// The batch name the verifier reports for the stage label `label` of a batch struct, read from
/// the verifier's conversion of `VerifierError::StageClaimSumcheckFailed`.
fn batch_name(label: &str) -> Result<String, String> {
    let error = BinaryJoltVerifierError::from(VerifierError::StageClaimSumcheckFailed {
        stage: label.to_owned(),
        reason: String::new(),
    });
    if let BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed {
        stage,
        ..
    }) = error
    {
        if stage != label {
            return Ok(stage);
        }
    }
    Err(format!(
        "the verifier reports no batch name for stage {label}"
    ))
}

fn debug_error<E: Debug>(context: &'static str) -> impl Fn(E) -> String {
    move |error| format!("{context}: {error:?}")
}

/// Rounds, degree cap and member `(rounds, offset)` windows of a `BatchPrelude`. It is a macro
/// because the generator does not depend on `jolt_sumcheck`, which defines the type.
macro_rules! prelude_geometry {
    ($prelude:expr) => {{
        let prelude = $prelude;
        let windows = prelude
            .members
            .iter()
            .map(|member| match member.windows.as_slice() {
                &[(offset, rounds)] => Ok((rounds, offset)),
                other => Err(format!("expected single window, got {other:?}")),
            })
            .collect::<Result<Vec<_>, String>>()?;
        (
            prelude.degree_schedule().num_rounds(),
            prelude.degree_schedule().max_degree(),
            windows,
        )
    }};
}

/// The batches of a Single proof without a committed program at trace exponent `t` and
/// committed layout `layout`, in wire order.
///
/// Batch order comes from `proof::geometry_for_layout` and `Schedule::hosts()` at `layout`.
/// Each batch takes its geometry from the batch value's own `geometry()`, and the function fails
/// unless it equals the schedule's rounds, degree cap and member windows. `for_geometry` builds
/// every batch value at `layout` except `router.slots`, which `RouterSlotsBatchSumchecks::new`
/// builds from zero points and the lane route tensors of `RouteTensors::lane`.
pub(crate) fn batches(t: usize, layout: &Layout) -> Result<Vec<Batch>, String> {
    let schedule =
        geometry_for_layout(t, layout, None).map_err(debug_error("proof::geometry_for_layout"))?;
    let mut out = Vec::new();
    for (host, prelude) in schedule.hosts() {
        let scheduled = prelude_geometry!(prelude);
        let (label, members, own) = match host {
            RoundBatch::Outer => {
                let batch = SpartanLaneBatchSumchecks::<F128>::for_geometry(t)
                    .map_err(debug_error("spartan.outer"))?;
                let own = batch
                    .geometry()
                    .map_err(debug_error("spartan.outer geometry"))?;
                let (label, members) = binary_jolt_verifier::spartan_lane_batch_sumchecks_members!(
                    members(instance batch)
                );
                (label, members, prelude_geometry!(&own))
            }
            RoundBatch::Slots => {
                let routes =
                    RouteTensors::lane(layout, false).map_err(debug_error("RouteTensors::lane"))?;
                let batch = RouterSlotsBatchSumchecks::<F128>::new(
                    vec![F128::zero(); LANE_ROWS.ilog2() as usize],
                    vec![F128::zero(); t],
                    Arc::new(routes),
                    layout,
                )
                .map_err(debug_error("router.slots"))?;
                let own = batch
                    .geometry()
                    .map_err(debug_error("router.slots geometry"))?;
                let (label, members) = binary_jolt_verifier::router_slots_batch_sumchecks_members!(
                    members(instance batch)
                );
                (label, members, prelude_geometry!(&own))
            }
            RoundBatch::Cycles => {
                let batch = RouterCyclesBatchSumchecks::<F128>::for_geometry(t, layout)
                    .map_err(debug_error("router.cycles"))?;
                let own = batch
                    .geometry()
                    .map_err(debug_error("router.cycles geometry"))?;
                let (label, members) = binary_jolt_verifier::router_cycles_batch_sumchecks_members!(
                    members(instance batch)
                );
                (label, members, prelude_geometry!(&own))
            }
            RoundBatch::Read => {
                let batch = MemoryReadBatchSumchecks::<F128>::for_geometry(t, layout)
                    .map_err(debug_error("memory.read"))?;
                let own = batch
                    .geometry()
                    .map_err(debug_error("memory.read geometry"))?;
                let (label, members) = binary_jolt_verifier::memory_read_batch_sumchecks_members!(
                    members(instance batch)
                );
                (label, members, prelude_geometry!(&own))
            }
            RoundBatch::Value => {
                // `stages/memory/value/verify.rs::from_upstream_with_evaluators` applies the RAM
                // protection weight on every proof.
                let mut batch = MemoryValueBatchSumchecks::<F128>::for_geometry(t, layout)
                    .map_err(debug_error("memory.value"))?;
                batch.ram_val_evaluation = batch
                    .ram_val_evaluation
                    .with_protection_weight(F128::zero());
                let own = batch
                    .geometry()
                    .map_err(debug_error("memory.value geometry"))?;
                let (label, members) = binary_jolt_verifier::memory_value_batch_sumchecks_members!(
                    members(instance batch)
                );
                (label, members, prelude_geometry!(&own))
            }
            RoundBatch::Bytecode => {
                let batch = MemoryBytecodeBatchSumchecks::<F128>::for_geometry(t, layout)
                    .map_err(debug_error("memory.bytecode"))?;
                let own = batch
                    .geometry()
                    .map_err(debug_error("memory.bytecode geometry"))?;
                let (label, members) = binary_jolt_verifier::memory_bytecode_batch_sumchecks_members!(members(
                    instance batch
                ));
                (label, members, prelude_geometry!(&own))
            }
            RoundBatch::Reduction => {
                let batch = ReduceCyclesBatchSumchecks::<F128>::for_geometry(t, layout)
                    .map_err(debug_error("reduce.cycles"))?;
                let own = batch
                    .geometry()
                    .map_err(debug_error("reduce.cycles geometry"))?;
                let (label, members) = binary_jolt_verifier::reduce_cycles_batch_sumchecks_members!(members(
                    instance batch
                ));
                (label, members, prelude_geometry!(&own))
            }
            RoundBatch::Image | RoundBatch::Columns => {
                return Err(format!("batch {host:?} is off the base path"));
            }
        };
        if own != scheduled {
            return Err(format!(
                "batch {host:?}: the batch value's geometry {own:?} differs from \
                 Schedule::hosts() {scheduled:?}"
            ));
        }
        let (rounds, degree, windows) = own;
        out.push(Batch {
            host,
            name: batch_name(label)?,
            rounds,
            degree,
            windows,
            members,
        });
    }
    Ok(out)
}
