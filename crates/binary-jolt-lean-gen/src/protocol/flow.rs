//! The claim flow of `Protocol/Catalogue/Flow.lean`, computed from the batches that the generator reads
//! from Rust at each sample layout, for `Tests/Protocol/Flow.lean`.
//!
//! A member produces the openings that its output expression mentions and consumes the
//! openings that its input expression mentions, each in first-use order. The producer of an
//! opening is the first member in wire order that produces it. The functions mirror
//! `Flow.producer`, `Flow.edges`, `Flow.externalInputs`, `Flow.aliasedOutputs` and the three
//! classes of `Flow.danglingOutputs`.

use binary_jolt_verifier::ids::{DerivedId, OpeningId, PolynomialId, RelationId};
use jolt_claims::Source;

use super::base_path::{Batch, ClaimExpr};

/// One present member with the index of its batch.
pub(crate) struct Present<'a> {
    pub(crate) batch: usize,
    pub(crate) relation: RelationId,
    pub(crate) input: &'a ClaimExpr,
    pub(crate) output: &'a ClaimExpr,
    pub(crate) aliases: &'a [(OpeningId, OpeningId)],
}

/// One edge (`Flow.Edge`): the producing member, the consuming member and the opening passed
/// between them, each member given by its batch index and relation.
pub(crate) struct Edge {
    pub(crate) producer: (usize, RelationId),
    pub(crate) consumer: (usize, RelationId),
    pub(crate) opening: OpeningId,
}

/// The openings of `expression`, without repeats, in first-use order (`Expr.openings`).
pub(crate) fn openings(expression: &ClaimExpr) -> Vec<OpeningId> {
    let mut out: Vec<OpeningId> = Vec::new();
    for factor in expression.terms.iter().flat_map(|term| &term.factors) {
        if let Source::Opening(o) = *factor {
            if !out.contains(&o) {
                out.push(o);
            }
        }
    }
    out
}

/// Appends the items of `items` that `out` does not hold yet.
fn extend_unique(out: &mut Vec<OpeningId>, items: impl IntoIterator<Item = OpeningId>) {
    for item in items {
        if !out.contains(&item) {
            out.push(item);
        }
    }
}

/// The claim flow of one batch list.
pub(crate) struct Flow<'a> {
    /// The present members in wire order.
    pub(crate) members: Vec<Present<'a>>,
}

impl<'a> Flow<'a> {
    /// The present members of `batches`.
    pub(crate) fn new(batches: &'a [Batch]) -> Self {
        let members = batches
            .iter()
            .enumerate()
            .flat_map(|(batch, b)| {
                b.members.iter().filter_map(move |member| {
                    member.detail.as_ref().map(|detail| Present {
                        batch,
                        relation: member.relation,
                        input: &detail.input,
                        output: &detail.output,
                        aliases: &detail.aliases,
                    })
                })
            })
            .collect();
        Self { members }
    }

    /// The batch index and relation of the first member whose output mentions `opening`.
    pub(crate) fn producer(&self, opening: &OpeningId) -> Option<(usize, RelationId)> {
        self.members
            .iter()
            .find(|member| openings(member.output).contains(opening))
            .map(|member| (member.batch, member.relation))
    }

    /// `Flow.edges`: for each member in wire order and each opening it consumes that some
    /// member produces, one edge.
    pub(crate) fn edges(&self) -> Vec<Edge> {
        let mut out = Vec::new();
        for member in &self.members {
            for opening in openings(member.input) {
                if let Some(producer) = self.producer(&opening) {
                    out.push(Edge {
                        producer,
                        consumer: (member.batch, member.relation),
                        opening,
                    });
                }
            }
        }
        out
    }

    /// Every consumed opening, without repeats, in wire order.
    fn consumed(&self) -> Vec<OpeningId> {
        let mut out = Vec::new();
        for member in &self.members {
            extend_unique(&mut out, openings(member.input));
        }
        out
    }

    /// Every produced opening, without repeats, in wire order.
    fn produced(&self) -> Vec<OpeningId> {
        let mut out = Vec::new();
        for member in &self.members {
            extend_unique(&mut out, openings(member.output));
        }
        out
    }

    /// `Flow.externalInputs`: consumed openings that no member produces.
    pub(crate) fn external_inputs(&self) -> Vec<OpeningId> {
        self.consumed()
            .into_iter()
            .filter(|o| self.producer(o).is_none())
            .collect()
    }

    /// The aliased sides of every alias, without repeats, in wire order.
    fn alias_sides(&self) -> Vec<OpeningId> {
        let mut out = Vec::new();
        for member in &self.members {
            extend_unique(&mut out, member.aliases.iter().map(|alias| alias.0));
        }
        out
    }

    /// `Flow.aliasedOutputs`: the aliased sides that some member produces.
    pub(crate) fn aliased_outputs(&self) -> Vec<OpeningId> {
        self.alias_sides()
            .into_iter()
            .filter(|o| self.producer(o).is_some())
            .collect()
    }

    /// `Flow.danglingOutputs` of one polynomial class: produced openings that no member
    /// consumes and that are not aliased outputs.
    pub(crate) fn dangling(&self, class: fn(&PolynomialId) -> bool) -> Vec<OpeningId> {
        let consumed = self.consumed();
        let aliased = self.aliased_outputs();
        self.produced()
            .into_iter()
            .filter(|o| !consumed.contains(o) && !aliased.contains(o) && class(&o.polynomial))
            .collect()
    }

    /// Checks the claims that `Flow.lean` guards: every consumed opening is external or
    /// produced in an earlier batch, no member consumes its own output, every produced opening
    /// names its producer, no aliased output is consumed, every canonical side is produced,
    /// and the three classes cover the dangling outputs.
    pub(crate) fn check(&self) -> Result<(), String> {
        let external = self.external_inputs();
        for member in &self.members {
            for opening in openings(member.input) {
                let earlier = self
                    .producer(&opening)
                    .is_some_and(|(batch, _)| batch < member.batch);
                if !earlier && !external.contains(&opening) {
                    return Err(format!(
                        "{:?} consumes {opening:?} from no earlier batch",
                        member.relation
                    ));
                }
                if openings(member.output).contains(&opening) {
                    return Err(format!(
                        "{:?} consumes its own output {opening:?}",
                        member.relation
                    ));
                }
            }
            for alias in member.aliases {
                if self.producer(&alias.1).is_none() {
                    return Err(format!("no member produces the canonical {:?}", alias.1));
                }
            }
        }
        for opening in self.produced() {
            if self.producer(&opening).map(|p| p.1) != Some(opening.relation) {
                return Err(format!("{opening:?} does not name its producer"));
            }
        }
        let consumed = self.consumed();
        if let Some(o) = self.aliased_outputs().iter().find(|o| consumed.contains(o)) {
            return Err(format!("the aliased output {o:?} is consumed"));
        }
        let all = self.dangling(|_| true).len();
        let split = self.dangling(is_static).len()
            + self.dangling(is_virtual).len()
            + self.dangling(is_committed).len();
        if all != split {
            return Err(format!(
                "{all} dangling outputs but {split} in the three classes"
            ));
        }
        Ok(())
    }
}

/// Whether `p` is a static polynomial.
pub(crate) fn is_static(p: &PolynomialId) -> bool {
    match p {
        PolynomialId::Committed(_) | PolynomialId::Virtual(_) => false,
        PolynomialId::Static(_) => true,
    }
}

/// Whether `p` is a virtual polynomial.
pub(crate) fn is_virtual(p: &PolynomialId) -> bool {
    match p {
        PolynomialId::Committed(_) | PolynomialId::Static(_) => false,
        PolynomialId::Virtual(_) => true,
    }
}

/// Whether `p` is a committed polynomial.
pub(crate) fn is_committed(p: &PolynomialId) -> bool {
    match p {
        PolynomialId::Virtual(_) | PolynomialId::Static(_) => false,
        PolynomialId::Committed(_) => true,
    }
}

/// Every opening and derived value of the present members, without repeats, in wire order.
pub(crate) struct Uses {
    pub(crate) openings: Vec<OpeningId>,
    pub(crate) derived: Vec<DerivedId>,
}

impl Uses {
    pub(crate) fn new(flow: &Flow<'_>) -> Self {
        let mut uses = Self {
            openings: Vec::new(),
            derived: Vec::new(),
        };
        for member in &flow.members {
            for expression in [member.input, member.output] {
                for factor in expression.terms.iter().flat_map(|term| &term.factors) {
                    match *factor {
                        Source::Opening(o) if !uses.openings.contains(&o) => uses.openings.push(o),
                        Source::Derived(d) if !uses.derived.contains(&d) => uses.derived.push(d),
                        Source::Opening(_) | Source::Derived(_) | Source::Challenge(_) => {}
                    }
                }
            }
        }
        uses
    }
}
