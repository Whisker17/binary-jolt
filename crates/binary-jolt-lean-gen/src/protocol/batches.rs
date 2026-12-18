//! Renders `Tests/Protocol/Expected.lean` and `Tests/Protocol/Batches.lean`: the base-path batches
//! that Rust builds at each sample layout, against `Protocol/Catalogue/Batches.lean`'s `batches logT widths` at the same trace exponent and chunk
//! widths. For each sample the test compares batch names, rounds and degree caps, every member's
//! relation, rounds, offset and degree, every member's input and output expression and aliases,
//! and evaluates the claim-flow and table-coverage checks of `Protocol/Catalogue/Flow.lean` and
//! `Protocol/Catalogue/Semantics.lean`.
//!
//! Before rendering, the generator checks each sample: seven batches and 17 present members;
//! each batch's rounds and its members' `(rounds, offset)` equal the values that
//! `windows::expected_windows` computes from the members' `SymbolicSumcheck::rounds()` and the
//! alignment rule, which implies that each member's scheduled rounds equal its symbolic rounds
//! and that each window `[offset, offset + rounds)` lies inside the batch; each member's degree
//! is at most the batch's degree cap, and the cap is the largest member degree; every
//! coefficient is one.
//!
//! `Tests/Protocol/Expected.lean` holds Rust's member expressions, each written once and shared by
//! the samples that agree on it; `Tests/Protocol/Batches.lean` holds the guards of each sample.

use std::error::Error;
use std::fmt::Write as _;
use std::sync::OnceLock;

use binary_jolt_verifier::ids::OpeningId;
use jolt_field::{One, F128};

use super::base_path::{batches, Batch, ClaimExpr};
use super::id_enum::tag;
use super::layouts::{samples, Sample, SharedDefs, BASE_PATH_LEN, HEADER};
use super::lean_term::IdNames;
use super::windows::expected_windows;

/// The generated Lean file of sample guards, relative to `BinaryJoltQed/`.
pub const PROTOCOL_BATCHES_TESTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/Batches.lean";

/// The generated Lean file of expected member expressions, relative to `BinaryJoltQed/`.
pub const PROTOCOL_EXPECTED_PATH: &str = "BinaryJoltQed/Tests/Protocol/Expected.lean";

/// The number of base-path batches.
const BATCHES: usize = 7;

/// The batches of `sample` after every self-check of the module documentation.
pub(crate) fn checked_batches(sample: &Sample) -> Result<Vec<Batch>, String> {
    let name = format!("sample {}", sample.index);
    let batches = batches(sample.t, &sample.layout)?;
    if batches.len() != BATCHES {
        return Err(format!("{name}: {} batches, not {BATCHES}", batches.len()));
    }
    let mut present = 0;
    for batch in &batches {
        let members: Vec<_> = batch
            .members
            .iter()
            .filter_map(|member| member.detail.as_ref().map(|detail| (member, detail)))
            .collect();
        present += members.len();
        if members.len() != batch.windows.len() {
            return Err(format!(
                "{name}: batch {} has {} present members but its schedule has {}",
                batch.name,
                members.len(),
                batch.windows.len()
            ));
        }
        let symbolic: Vec<_> = members
            .iter()
            .map(|(member, detail)| (member.relation, detail.rounds))
            .collect();
        let (rounds, windows) = expected_windows(&batch.name, &symbolic)?;
        if rounds != batch.rounds || windows != batch.windows {
            return Err(format!(
                "{name}: batch {} has {} rounds and windows {:?} in Schedule::hosts(), but its \
                 members' symbolic rounds and alignments give {rounds} rounds and windows \
                 {windows:?}",
                batch.name, batch.rounds, batch.windows
            ));
        }
        let mut largest = 0;
        for (member, detail) in &members {
            if detail.degree > batch.degree {
                return Err(format!(
                    "{name}: {}.{} has degree {} above the batch cap {}",
                    batch.name, member.name, detail.degree, batch.degree
                ));
            }
            largest = largest.max(detail.degree);
        }
        if largest != batch.degree {
            return Err(format!(
                "{name}: batch {} has cap {} but its largest member degree is {largest}",
                batch.name, batch.degree
            ));
        }
    }
    if present != BASE_PATH_LEN {
        return Err(format!(
            "{name}: {present} present members, not {BASE_PATH_LEN}"
        ));
    }
    Ok(batches)
}

/// The Lean list of the factor lists of `expression`; fails unless every coefficient is one.
fn factor_lists(names: &mut IdNames, expression: &ClaimExpr) -> Result<String, String> {
    let mut lists = Vec::new();
    for term in &expression.terms {
        if term.coefficient != F128::one() {
            return Err(format!(
                "a term has coefficient {:?}, not one",
                term.coefficient
            ));
        }
        let factors = term
            .factors
            .iter()
            .map(|factor| names.source(*factor))
            .collect::<Result<Vec<_>, _>>()?;
        lists.push(format!("[{}]", factors.join(", ")));
    }
    Ok(format!("[{}]", lists.join(",\n       ")))
}

/// The Lean list of a member's aliases.
fn alias_list(names: &mut IdNames, aliases: &[(OpeningId, OpeningId)]) -> Result<String, String> {
    let items = aliases
        .iter()
        .map(|(aliased, canonical)| {
            Ok(format!(
                "({}, {})",
                names.openings.name(*aliased)?,
                names.openings.name(*canonical)?
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(format!("[{}]", items.join(", ")))
}

/// The guards of one sample.
fn render_sample(
    out: &mut String,
    shared: &mut SharedDefs,
    sample: &Sample,
    batches: &[Batch],
    names: &mut IdNames,
) -> Result<(), Box<dyn Error>> {
    let (layout, trace) = (sample.layout_name(), sample.trace_name());
    let lean = format!("(batches {trace} {layout})");
    writeln!(
        out,
        "/-! ## Sample {}\n\n`{}`, trace exponent {}. -/\n",
        sample.index, sample.construction, sample.t
    )?;
    writeln!(
        out,
        "theorem exponentRange_{layout} : ExponentRange {trace} {layout} := by decide\n"
    )?;
    let heads: Vec<String> = batches
        .iter()
        .map(|b| format!("(\"{}\", {}, {})", b.name, b.rounds, b.degree))
        .collect();
    writeln!(
        out,
        "#guard {lean}.map (fun b => (b.name, b.rounds, b.degree)) ==\n  [{}]",
        heads.join(", ")
    )?;
    let mut windows = Vec::new();
    let mut expected = Vec::new();
    for batch in batches {
        let present = batch
            .members
            .iter()
            .filter_map(|member| member.detail.as_ref().map(|detail| (member, detail)));
        let mut row = Vec::new();
        for ((member, detail), &(rounds, offset)) in present.zip(&batch.windows) {
            let relation = tag(&member.relation);
            row.push(format!(
                ".{relation}, {rounds}, {offset}, {}",
                detail.degree
            ));
            let body = format!(
                "{{ input :=\n      {},\n    output :=\n      {},\n    aliases := {} }}",
                factor_lists(names, &detail.input)?,
                factor_lists(names, &detail.output)?,
                alias_list(names, &detail.aliases)?
            );
            expected.push(shared.name(
                &relation,
                "Expected",
                &format!(
                    "Rust's expressions and aliases of `{relation}` at the samples whose guard \
                     names this definition."
                ),
                &body,
            ));
        }
        let row: Vec<String> = row.iter().map(|w| format!("({w})")).collect();
        windows.push(format!("[{}]", row.join(", ")));
    }
    writeln!(
        out,
        "#guard {lean}.map (·.members.map Member.window) ==\n  [{}]",
        windows.join(",\n   ")
    )?;
    writeln!(out, "#guard agreeAll {lean}\n  [{}]", expected.join(", "))?;
    let ctx = format!("(zeroContext {trace} {layout} exponentRange_{layout})");
    for (function, ty) in [
        ("committedNone", "CommittedPolynomial"),
        ("virtualNone", "VirtualPolynomial"),
        ("staticNone", "StaticPolynomial"),
    ] {
        writeln!(
            out,
            "#guard {function} {ctx} ==\n  {ty}.ctorTags.filter (!{ty}.basePathTags.contains ·)"
        )?;
    }
    writeln!(
        out,
        "#guard routerFoldsModelled {ctx}\n#guard batchesModelled {ctx}\n"
    )?;
    Ok(())
}

const EXPECTED_PREAMBLE: &str = r"/-! # Rust's member expressions at the sample layouts

The input and output expressions and aliases of each base-path member that Rust builds
(`SymbolicSumcheck` and `ConcreteSumcheck::aliased_output_openings`) at the samples of
`Tests/Protocol/Samples.lean`. An expression that several samples share is written once;
`Tests/Protocol/Batches.lean` compares each sample's members with these values. -/

namespace BinaryJoltQed.Tests.Protocol.Expected

open BinaryJoltQed.Protocol

/-- A factor of a claim expression. -/
abbrev Factor : Type := Source OpeningId DerivedId ChallengeId

/-- What Rust gives for one member: the factor lists of its input and output terms, and its
aliases. -/
structure Expected where
  /-- The factors of each input term. -/
  input : List (List Factor)
  /-- The factors of each output term. -/
  output : List (List Factor)
  /-- The aliased output and canonical opening pairs. -/
  aliases : List (OpeningId × OpeningId)

/-- The factor lists of `e`, when every coefficient is one. -/
def unitTerms (e : Expr OpeningId DerivedId ChallengeId) : Option (List (List Factor)) :=
  if e.terms.all (·.coefficient == 1) then some (e.terms.map (·.factors)) else none

/-- Whether member `m` has the expressions and aliases `x`. -/
def agree (m : Member) (x : Expected) : Bool :=
  unitTerms m.input == some x.input && unitTerms m.output == some x.output &&
    m.aliases == x.aliases

/-- Whether the members of `bs`, in wire order, agree with `xs`. -/
def agreeAll (bs : List Batch) (xs : List Expected) : Bool :=
  let ms := bs.flatMap (·.members)
  ms.length == xs.length && (ms.zip xs).all fun (m, x) => agree m x

/-! ## Expected expressions -/

";

const PREAMBLE: &str = r"/-! # Base-path batches against Rust

At each sample of `Tests/Protocol/Samples.lean`, a `decide` theorem shows that the exponents are
in range (`ExponentRange`), and 8 `#guard` tests (72 in all) compare the batches that Rust
builds (`proof::geometry_for_layout` at the sample's exact layout for the batch order, each
batch value's `geometry()` for its rounds, degree cap and member windows, checked equal to that
schedule, and `SymbolicSumcheck` and `ConcreteSumcheck::aliased_output_openings` for each
member) against `batches logT widths` of `Protocol/Catalogue/Batches.lean`. The guards compare
batch names, rounds and degree caps, each member's `(relation, rounds, offset, degree)`, and
each member's input and output expressions (every coefficient is one) and aliases, which
`Tests/Protocol/Expected.lean` writes once for the samples that share them. Each sample also
checks that the tables of `Protocol/Catalogue/Semantics.lean` are `none` exactly off the base
path and that every id of the batches is modelled, at the all-zero context. -/

namespace BinaryJoltQed.Tests.Protocol.Batches

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Guard BinaryJoltQed.Tests.Protocol.Samples
open BinaryJoltQed.Tests.Protocol.Expected

";

/// The shared expected expressions and the per-sample guards, at every sample. Both renderers
/// read them. The first call renders the samples once, and later calls return that result.
fn render_parts() -> Result<&'static (String, String), Box<dyn Error>> {
    static PARTS: OnceLock<Result<(String, String), String>> = OnceLock::new();
    let parts = PARTS.get_or_init(|| {
        let render = || -> Result<(String, String), Box<dyn Error>> {
            let mut names = IdNames::default();
            let mut shared = SharedDefs::default();
            let mut guards = String::new();
            for sample in samples()? {
                let batches = checked_batches(&sample)?;
                render_sample(&mut guards, &mut shared, &sample, &batches, &mut names)?;
            }
            Ok((shared.out, guards))
        };
        render().map_err(|error| error.to_string())
    });
    parts.as_ref().map_err(|error| error.clone().into())
}

/// Renders `Tests/Protocol/Expected.lean`: Rust's member expressions and aliases at every sample.
///
/// # Errors
///
/// Fails when a self-check of the module documentation fails, or when an expression mentions
/// an id that does not render to a unique Lean term.
pub fn render_protocol_expected() -> Result<String, Box<dyn Error>> {
    let (shared, _) = render_parts()?;
    let mut out = String::from(HEADER);
    out.push_str("\nimport BinaryJoltQed.Protocol.Catalogue.Batches\n\n");
    out.push_str(EXPECTED_PREAMBLE);
    out.push_str(shared);
    out.push_str("end BinaryJoltQed.Tests.Protocol.Expected\n");
    Ok(out)
}

/// Renders `Tests/Protocol/Batches.lean` from the verifier's batches at every sample.
///
/// # Errors
///
/// Fails when a self-check of the module documentation fails, or when an expression mentions
/// an id that does not render to a unique Lean term.
pub fn render_protocol_batches_tests() -> Result<String, Box<dyn Error>> {
    let (_, guards) = render_parts()?;
    let mut out = String::from(HEADER);
    out.push_str(
        "\nimport BinaryJoltQed.Protocol.Catalogue.Semantics\nimport BinaryJoltQed.Tests.Protocol.Expected\n\
         import BinaryJoltQed.Tests.Protocol.Samples\n\n",
    );
    out.push_str(PREAMBLE);
    out.push_str(guards);
    out.push_str("end BinaryJoltQed.Tests.Protocol.Batches\n");
    Ok(out)
}
