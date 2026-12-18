//! `Tests/Protocol/Catalogue.lean`: a `#check` of every Lean name that the protocol catalogue
//! cites, then the typed batch-grouping checks.
//!
//! The names come from the base path that Rust builds at every sample layout: the definitions of
//! the polynomials and derived values that its members use, then the constraint entries and the
//! coverage ledger. Before it records them, `cited_names` runs the checks of the catalogue:
//! batch order, claim flow, arities, succinct point sizes, batch grouping and cited files.
//!
//! From the generator's entry table (`lean_names::ENTRIES` and `BATCH_STRUCTURES`), the checks
//! assert in Lean that `ConstraintEquations` has exactly one field per batch structure plus
//! `commitment`, that each field's type is the batch structure (or `BitsBoolean`), that each
//! batch structure has exactly the fields of the entries first checked in its batch, each typed
//! by the entry's `Prop`, and that the `IdealTrace` fields are typed by `ChunksOneHot`,
//! `LaneRowsHold`, `OutputsAgree` and `EntryPc`. Each field check compares the full type of the
//! field with the expected type `E a₁ … aₙ` that `ARGUMENTS` gives (the entry `E` applied to the
//! named structure parameters, the implicit and instance arguments inferred), so a field of type
//! `False → RegisterReads widths bits pub`, or `RegisterReads` applied to other arguments, fails.

use std::error::Error;
use std::fmt::Write as _;

use binary_jolt_verifier::ids::{
    CommittedPolynomial, PolynomialId, StaticPolynomial, VirtualPolynomial,
};

use super::arity::check_arities;
use super::batches::checked_batches;
use super::catalogue::{committed_polynomial, static_polynomial, virtual_polynomial};
use super::flow::{Flow, Uses};
use super::id_enum::{tag, Named, Scope};
use super::layouts::{samples, HEADER};
use super::lean_names::{
    derived_definition, polynomial_definitions, Entry, Names, BATCH_STRUCTURES, ENTRIES,
};
use super::ledger::{check_cited_paths, check_grouping, cite_ledger};
use super::opening_points::opening_dimensions;
use super::succinct_uses::{check_succinct, Family};

/// The generated test file, relative to `BinaryJoltQed/`.
pub const PROTOCOL_CATALOGUE_TESTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/Catalogue.lean";

/// The namespace of the protocol modules.
const PROTOCOL: &str = "BinaryJoltQed.Protocol";

/// The Lean helpers that the checks call.
const HELPERS: &str = r#"/-! ## Batch grouping of the constraint entries

`expectFields` fails unless a structure has exactly the listed fields, in any order, and
`expectFieldType` fails unless the type of a field is exactly the named declaration applied to
the named structure parameters, with no further binders. The checks below use them to state in
Lean the grouping that section Constraints of `CATALOGUE.md` shows. -/

namespace BinaryJoltQed.Tests.Protocol.Catalogue

open Lean Meta

/-- Fails unless the structure `s` has exactly the fields `expected`, in any order. -/
def expectFields (s : Name) (expected : List Name) : MetaM Unit := do
  let actual := (getStructureFields (← getEnv) s).toList
  unless actual.length == expected.length && expected.all actual.contains do
    throwError m!"{s} has fields {actual}, not {expected}"

/-- Fails unless the projection `decl` of a structure field has type
`∀ params (self : S params), head args`, where `args` are the structure parameters named
`explicit`, given for the explicit binders of `head`, and the implicit and instance arguments
are inferred. The comparison is up to reducible unfolding only, so it does not unfold `head`. -/
def expectFieldType (decl head : Name) (explicit : List Name) : MetaM Unit := do
  let some proj := (← getEnv).getProjectionFnInfo? decl
    | throwError m!"{decl} is not a structure projection"
  forallTelescope (← getConstInfo decl).type fun xs body => do
    unless xs.size == proj.numParams + 1 do
      throwError m!"{decl} has {xs.size - proj.numParams - 1} binders beyond its structure"
    let params ← xs.pop.mapM fun x => return ((← x.fvarId!.getUserName), x)
    let args ← explicit.mapM fun name => match params.find? (·.1 == name) with
      | some (_, x) => pure x
      | none => throwError m!"{decl} has no structure parameter {name}"
    let expected ← instantiateMVars (← mkAppM head args.toArray)
    unless ← withReducible (isDefEq body expected) do
      throwError m!"{decl} has type {body}, not {expected}"

"#;

/// The explicit arguments, by structure-parameter name, of each entry `Prop` and batch structure
/// in the type of the field that holds it (`Protocol/Constraints.lean`, section Batches and
/// `IdealTrace`). An entry has the same arguments in its batch structure and in `IdealTrace`.
const ARGUMENTS: [(&str, &[&str]); 23] = [
    (
        "SpartanOuterEntries",
        &["widths", "bits", "pub", "lowestAddress"],
    ),
    (
        "RouterSlotsEntries",
        &["widths", "bits", "pub", "lowestAddress"],
    ),
    (
        "RouterCyclesEntries",
        &["widths", "bits", "pub", "r₆", "claimedRow"],
    ),
    ("MemoryReadEntries", &["widths", "bits", "pub"]),
    ("MemoryValueEntries", &["widths", "bits", "pub"]),
    ("MemoryBytecodeEntries", &["widths", "bits", "pub", "panic"]),
    ("ReduceCyclesEntries", &["widths", "bits"]),
    ("LaneRowsHold", &["widths", "bits", "pub", "lowestAddress"]),
    (
        "RoutedWitnessMatches",
        &["widths", "bits", "pub", "lowestAddress"],
    ),
    ("ChunksOneHot", &["widths", "bits"]),
    ("PositionSelected", &["bits"]),
    ("RamWordSelected", &["widths", "bits"]),
    ("BytecodeRowSelected", &["widths", "bits"]),
    ("RegisterReads", &["widths", "bits", "pub"]),
    ("RegisterWrite", &["widths", "bits", "pub"]),
    ("RamAccess", &["widths", "bits", "pub"]),
    ("PcSuccessor", &["widths", "bits", "pub"]),
    ("EntryPc", &["widths", "bits", "pub"]),
    ("FinalRowHalts", &["widths", "pub", "panic"]),
    ("OutputsAgree", &["widths", "bits", "pub"]),
    ("InitialMemory", &["widths", "bits", "pub"]),
    ("BitsBoolean", &["bits"]),
    ("ColumnClaimsCorrect", &["bits", "r₆", "claimedRow"]),
];

/// The explicit arguments of `head` in the type of the field that holds it.
fn arguments(head: &str) -> Result<&'static [&'static str], String> {
    ARGUMENTS
        .iter()
        .find(|(name, _)| *name == head)
        .map(|(_, args)| *args)
        .ok_or_else(|| format!("no expected arguments for {head}"))
}

/// A Lean name literal of a declaration of `BinaryJoltQed.Protocol`.
fn literal(name: &str) -> String {
    format!("`{PROTOCOL}.{name}")
}

/// The longest line the checks write before wrapping.
const WIDTH: usize = 100;

/// `run_meta` applying `function` to `args`, on one line when it fits in `WIDTH`. Otherwise the
/// application starts on the next line, indented by two spaces, with each argument after the
/// first on its own line, indented by four, so that Lean reads one `do` element.
fn run_meta(function: &str, args: &[String]) -> String {
    let line = format!("run_meta {function} {}", args.join(" "));
    if line.len() <= WIDTH {
        line
    } else {
        format!("run_meta\n  {function} {}", args.join("\n    "))
    }
}

/// Writes the `expectFields` check of `structure` and one `expectFieldType` per field.
fn write_structure(
    out: &mut String,
    structure: &str,
    fields: &[(&str, &str)],
) -> Result<(), String> {
    let names: Vec<String> = fields
        .iter()
        .map(|(field, _)| format!("`{field}"))
        .collect();
    let _ = writeln!(
        out,
        "{}",
        run_meta(
            "expectFields",
            &[literal(structure), format!("[{}]", names.join(", "))]
        )
    );
    for (field, head) in fields {
        let args: Vec<String> = arguments(head)?
            .iter()
            .map(|arg| format!("`{arg}"))
            .collect();
        let _ = writeln!(
            out,
            "{}",
            run_meta(
                "expectFieldType",
                &[
                    literal(&format!("{structure}.{field}")),
                    literal(head),
                    format!("[{}]", args.join(", ")),
                ]
            )
        );
    }
    out.push('\n');
    Ok(())
}

/// The fields of `structure` that the entry table names, each with the entry it holds.
fn entry_fields(
    structure: &str,
    field_of: fn(&'static Entry) -> Option<&'static str>,
) -> Vec<(&'static str, &'static str)> {
    ENTRIES
        .iter()
        .filter_map(|entry| {
            let (owner, field) = field_of(entry)?.split_once('.')?;
            (owner == structure).then_some((field, entry.name))
        })
        .collect()
}

/// The typed grouping checks, with their helpers.
///
/// # Errors
///
/// Fails when a batch structure holds no entry, or a field's head has no expected arguments.
pub(crate) fn render_grouping_checks() -> Result<String, String> {
    let mut out = String::from(HELPERS);
    let mut top: Vec<(&str, &str)> = BATCH_STRUCTURES
        .iter()
        .map(|batch| (batch.field, batch.structure))
        .collect();
    top.extend(entry_fields("ConstraintEquations", |entry| {
        Some(entry.field)
    }));
    write_structure(&mut out, "ConstraintEquations", &top)?;
    for batch in &BATCH_STRUCTURES {
        let fields = entry_fields(batch.structure, |entry| Some(entry.field));
        if fields.is_empty() {
            return Err(format!(
                "the structure {} of batch {} holds no entry",
                batch.structure, batch.batch
            ));
        }
        write_structure(&mut out, batch.structure, &fields)?;
    }
    write_structure(
        &mut out,
        "IdealTrace",
        &entry_fields("IdealTrace", |entry| entry.ideal),
    )?;
    out.push_str("end BinaryJoltQed.Tests.Protocol.Catalogue\n");
    Ok(out)
}

/// The listing and constructor of `polynomial`, without its payload.
fn constructor(polynomial: PolynomialId) -> (&'static str, String) {
    match polynomial {
        PolynomialId::Committed(p) => (CommittedPolynomial::NAME, tag(&p)),
        PolynomialId::Virtual(p) => (VirtualPolynomial::NAME, tag(&p)),
        PolynomialId::Static(p) => (StaticPolynomial::NAME, tag(&p)),
    }
}

/// Records the definitions of the polynomials and derived values that the base path uses.
///
/// # Errors
///
/// Fails when a constructor listed as `Base` is unused or has no Lean definition, or when a
/// used derived value has none.
fn cite_definitions(names: &mut Names, uses: &Uses) -> Result<(), String> {
    let listings = [
        committed_polynomial()?,
        virtual_polynomial()?,
        static_polynomial()?,
    ];
    for listing in &listings {
        names.cite(&format!("{}.table", listing.name));
    }
    for listing in &listings {
        for ctor in listing.ctors.iter().filter(|c| c.scope == Scope::Base) {
            let id = format!("{}.{}", listing.name, ctor.name);
            let polynomial = uses
                .openings
                .iter()
                .map(|opening| opening.polynomial)
                .find(|p| constructor(*p) == (listing.name, ctor.name.clone()))
                .ok_or_else(|| format!("{id} is Base but unused"))?;
            let definitions = polynomial_definitions(polynomial);
            if definitions.is_empty() {
                return Err(format!("{id} is Base but has no Lean definition"));
            }
            names.cite_all(definitions);
        }
    }
    names.cite("DerivedId.value");
    for derived in &uses.derived {
        names.cite(
            derived_definition(*derived)
                .ok_or_else(|| format!("{derived:?} is used but has no Lean value"))?,
        );
    }
    Ok(())
}

/// Records the constraint entries by batch, then the fields and theorems of each entry.
fn cite_entries(names: &mut Names) {
    for batch in &BATCH_STRUCTURES {
        names.cite_all(batch.entries);
    }
    names.cite_all(&[
        "Lane.holds_witness_iff",
        "Lane.LaneWords.witness",
        "Lane.CycleRelation",
        "ConstraintEquations",
        "IdealTrace",
    ]);
    for entry in &ENTRIES {
        let holder = BATCH_STRUCTURES
            .iter()
            .find(|batch| entry.field.split('.').next() == Some(batch.structure));
        if let Some(batch) = holder {
            names.cite(&format!("ConstraintEquations.{}", batch.field));
        }
        names.cite(entry.field);
        for name in entry.ideal.iter().chain(&entry.replay) {
            names.cite(name);
        }
        names.cite(entry.name);
        names.cite_all(entry.facts);
    }
}

/// The Lean names of the catalogue in first-use order, after the checks of the module
/// documentation at every sample layout.
fn cited_names() -> Result<Vec<String>, String> {
    check_grouping()?;
    check_cited_paths()?;
    let mut common: Option<Vec<String>> = None;
    for sample in samples()? {
        let at = |error: String| format!("sample {}: {error}", sample.index);
        let batches = checked_batches(&sample)?;
        if !batches
            .iter()
            .map(|batch| batch.name.as_str())
            .eq(BATCH_STRUCTURES.iter().map(|batch| batch.batch))
        {
            return Err(at(
                "the batches are not those of BATCH_STRUCTURES".to_owned()
            ));
        }
        let flow = Flow::new(&batches);
        flow.check().map_err(at)?;
        let uses = Uses::new(&flow);
        let dimensions = opening_dimensions(sample.t, &sample.layout)?;
        check_arities(&sample, &uses.openings, &dimensions).map_err(at)?;
        check_succinct(&uses.derived, &sample, &dimensions).map_err(at)?;

        let mut names = Names::default();
        cite_definitions(&mut names, &uses).map_err(at)?;
        names.cite_all(&[
            "EvalContext.mleAt",
            "mirrorTarget",
            "EvalContext.mirrorInput",
        ]);
        names.cite_all(&Family::ALL.map(Family::lean));
        cite_entries(&mut names);
        names.cite_all(&["Flow.edges", "Flow.aliasedOutputs"]);
        cite_ledger(&mut names);
        let names = names.into_list();
        if common.as_ref().is_some_and(|first| *first != names) {
            return Err(at(
                "the cited names differ from the first sample's".to_owned()
            ));
        }
        common = Some(names);
    }
    common.ok_or_else(|| "the sample list is empty".to_owned())
}

/// `Tests/Protocol/Catalogue.lean`: one `#check` per Lean name of `cited_names`, then the typed
/// batch-grouping checks of `render_grouping_checks`.
///
/// # Errors
///
/// Fails when a check of `cited_names` or `render_grouping_checks` fails.
pub fn render_protocol_catalogue_tests() -> Result<String, Box<dyn Error>> {
    let names = cited_names()?;
    let mut out = String::from(HEADER);
    let _ = write!(
        out,
        "\n\
         import BinaryJoltQed.Protocol.Catalogue.Semantics\n\
         import BinaryJoltQed.Protocol.Catalogue.Flow\n\
         import BinaryJoltQed.Protocol.Constraints\n\n\
         /-! # The Lean names of `CATALOGUE.md`\n\n\
         {} `#check`s of every Lean declaration that `CATALOGUE.md` cites, fully qualified, in\n\
         the order the page first cites it. A `#check` of a missing declaration does not\n\
         elaborate, so the page cannot name a declaration that does not exist. The checks after\n\
         them state the batch grouping of the constraint entries: each batch structure has\n\
         exactly the listed fields, and each field has exactly the named type (`expectFields`,\n\
         `expectFieldType`). -/\n\n",
        names.len()
    );
    for name in names {
        let _ = writeln!(out, "#check @{name}");
    }
    out.push('\n');
    out.push_str(&render_grouping_checks()?);
    Ok(out)
}
