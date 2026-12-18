//! Renders `Tests/Protocol/Flow.lean`: the claim flow that the Rust mirror in `flow` computes at
//! every sample layout, written out as Lean lists and compared by `#guard` with `Flow.edges` and
//! the five classes of `Protocol/Catalogue/Flow.lean` on `batches logT widths`, followed by the structural
//! checks of `Protocol/Catalogue/Flow.lean`. A difference in any edge (batch index, relation or opening),
//! in any class, or in the order of either fails the build.

use std::error::Error;
use std::fmt::Write as _;

use binary_jolt_verifier::ids::OpeningId;

use super::batches::checked_batches;
use super::flow::{is_committed, is_static, is_virtual, Flow};
use super::layouts::{samples, SharedDefs, HEADER};
use super::lean_term::lean_id;

/// The generated Lean file, relative to `BinaryJoltQed/`.
pub const PROTOCOL_FLOW_TESTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/Flow.lean";

const PREAMBLE: &str = r"/-! # Claim flow against the Rust mirror

135 `#guard` tests of the claim flow. The generator computes the claim flow in Rust
(`crates/binary-jolt-lean-gen/src/protocol/flow.rs`) from the verifier's batches at each sample
of `Tests/Protocol/Samples.lean`, and writes the results below: every edge of `Flow.edges` with
its producer's and consumer's batch index and relation, and each of the five classes of
openings. The first class, the external inputs (`Flow.externalInputs`, Rust
`flow.rs::Flow::external_inputs`), holds the openings that some member consumes and no member
produces. The other four classes, the aliased outputs and the static, projected and committed
openings, hold produced openings that no member consumes. The list guards check that
`Protocol/Catalogue/Flow.lean`, evaluated on `batches logT widths` at the sample, returns
exactly the Rust list, in the same order; lists that several samples share are written once.
Each sample then checks the structural properties of `Protocol/Catalogue/Flow.lean`: every
consumed opening is an external input or comes from an earlier batch, no member consumes its own
output, every produced opening names its producer, aliases are well formed, the dangling outputs
split into the three polynomial classes, the committed openings are the `bitsReduction` columns
of the single sheet, the static and projected openings come from the expected members, and no
edge joins two members of the same relation. -/

namespace BinaryJoltQed.Tests.Protocol.Flow

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Flow BinaryJoltQed.Tests.Protocol.Samples

";

/// A Lean list, one item per line.
fn lean_list(items: &[String]) -> String {
    if items.is_empty() {
        "[]".to_owned()
    } else {
        format!("[\n  {}]", items.join(",\n  "))
    }
}

/// The Lean terms of `openings`.
fn opening_terms(openings: &[OpeningId]) -> Result<Vec<String>, String> {
    openings.iter().map(lean_id).collect()
}

/// Writes the `#guard` that compares `lean` with the shared definition of one Rust list.
fn write_check(
    out: &mut String,
    shared: &mut SharedDefs,
    prefix: &str,
    ty: &str,
    doc: &str,
    items: &[String],
    lean: &str,
) -> Result<(), Box<dyn Error>> {
    let def = shared.name(prefix, ty, doc, &lean_list(items));
    writeln!(out, "#guard {lean} == {def}")?;
    Ok(())
}

/// The structural checks of `Protocol/Catalogue/Flow.lean` on the batch term `bs`.
fn structural_checks(bs: &str) -> String {
    format!(
        "#guard consumedFromEarlierBatches {bs}
#guard noSelfConsumption {bs}
#guard producerMatchesRelation {bs}
#guard aliasesWellFormed {bs}
#guard danglingClassified {bs}
#guard committedOpenings {bs} == bitsReductionColumns 256
#guard !(staticOpenings {bs}).isEmpty &&
  (staticOpenings {bs}).all fun o =>
    o.relation == .bytecodeReadAddress &&
      match o.polynomial with
      | .static (.bytecodeColumn _) => true
      | _ => false
#guard !(projectedOpenings {bs}).isEmpty &&
  (projectedOpenings {bs}).all fun o =>
    [RelationId.bytecodeReadCycle, .ramRaProduct, .chunkMirror].contains o.relation
#guard (edges {bs}).all fun e => e.producer.2 != e.consumer.2
"
    )
}

/// Renders `Tests/Protocol/Flow.lean`.
///
/// # Errors
///
/// Fails when a sample's batches fail their self-checks or an id has no Lean term.
pub fn render_protocol_flow_tests() -> Result<String, Box<dyn Error>> {
    let mut shared = SharedDefs::default();
    let mut guards = String::new();
    for sample in samples()? {
        let batches = checked_batches(&sample)?;
        if sample.layout.columns() != 256 {
            return Err(format!(
                "sample {} has {} columns, not 256",
                sample.index,
                sample.layout.columns()
            )
            .into());
        }
        let flow = Flow::new(&batches);
        flow.check()?;
        let lean_batches = format!("(batches {} {})", sample.trace_name(), sample.layout_name());
        writeln!(
            guards,
            "/-! ## Sample {}\n\n`{}`, trace exponent {}. -/\n",
            sample.index, sample.construction, sample.t
        )?;
        let edges = flow
            .edges()
            .iter()
            .map(|edge| {
                Ok(format!(
                    "⟨({}, {}), ({}, {}), {}⟩",
                    edge.producer.0,
                    lean_id(&edge.producer.1)?,
                    edge.consumer.0,
                    lean_id(&edge.consumer.1)?,
                    lean_id(&edge.opening)?
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        write_check(
            &mut guards,
            &mut shared,
            "edges",
            "List Edge",
            "Edges that the Rust mirror computes, in `Flow.edges` order.",
            &edges,
            &format!("edges {lean_batches}"),
        )?;
        let classes = [
            (
                "externalInputs",
                "Class 1, the external inputs",
                flow.external_inputs(),
            ),
            (
                "aliasedOutputs",
                "Class 2, the aliased outputs",
                flow.aliased_outputs(),
            ),
            (
                "staticOpenings",
                "Class 3, the static openings",
                flow.dangling(is_static),
            ),
            (
                "projectedOpenings",
                "Class 4, the projected openings",
                flow.dangling(is_virtual),
            ),
            (
                "committedOpenings",
                "Class 5, the committed openings",
                flow.dangling(is_committed),
            ),
        ];
        for (function, doc, openings) in classes {
            write_check(
                &mut guards,
                &mut shared,
                &format!("rust{}", capitalize(function)),
                "List OpeningId",
                &format!("{doc} that the Rust mirror computes."),
                &opening_terms(&openings)?,
                &format!("{function} {lean_batches}"),
            )?;
        }
        guards.push_str(&structural_checks(&lean_batches));
        guards.push('\n');
    }
    let mut out = String::from(HEADER);
    out.push_str(
        "\nimport BinaryJoltQed.Protocol.Catalogue.Flow\nimport BinaryJoltQed.Tests.Protocol.Samples\n\n",
    );
    out.push_str(PREAMBLE);
    out.push_str("/-! ## Rust lists -/\n\n");
    out.push_str(&shared.out);
    out.push_str(&guards);
    out.push_str("end BinaryJoltQed.Tests.Protocol.Flow\n");
    Ok(out)
}

/// `name` with its first letter in upper case.
fn capitalize(name: &str) -> String {
    let mut chars = name.chars();
    chars
        .next()
        .map(|c| c.to_ascii_uppercase())
        .into_iter()
        .chain(chars)
        .collect()
}
