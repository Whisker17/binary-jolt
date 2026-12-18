//! Renders `Protocol/Catalogue/Ids.lean`: the verifier's id enums as Lean inductives, their constructor
//! and base-path tag lists, and the base path in wire order.
//!
//! Before rendering, the generator checks the listings against the verifier at every sample
//! layout: every enum's variants are distinct and in declaration order,
//! the base path has 17 members that are all `SymbolicSumcheck` relations, and each listing's
//! base-path scopes are exactly the ids that the base-path members use.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt as formatting;
use std::fmt::Write as _;

use binary_jolt_verifier::ids::RelationId;

use super::base_path::{batches, Batch, Tags};
use super::catalogue::{
    committed_polynomial, cycle_weight, polynomial_id, relation_id, router, static_polynomial,
    virtual_polynomial,
};
use super::id_enum::{tag, IdEnum, Scope};
use super::layouts::{samples, BASE_PATH_LEN, HEADER};
use super::scoped::{
    bits_reduction_challenge, bits_reduction_derived, bytecode_address_derived, bytecode_challenge,
    bytecode_cycle_derived, challenge_id, chunk_mirror_derived, derived_id, image_init_derived,
    link_challenge, link_derived, outer_derived, output_check_derived, ram_ra_challenge,
    ram_ra_product_derived, ram_val_challenge, ram_val_evaluation_derived, read_checking_derived,
    registers_read_challenge, registers_val_challenge, router_cycle_derived,
    router_short_challenge, router_short_derived, val_evaluation_derived,
};

/// The generated Lean file, relative to `BinaryJoltQed/`.
pub const PROTOCOL_IDS_PATH: &str = "BinaryJoltQed/Protocol/Catalogue/Ids.lean";

/// The listed enums in dependency order; `OpeningId` follows the polynomial enums.
pub(crate) fn enums() -> Result<(Vec<IdEnum>, Vec<IdEnum>), String> {
    let polynomials = vec![
        router()?,
        cycle_weight()?,
        relation_id()?,
        committed_polynomial()?,
        virtual_polynomial()?,
        static_polynomial()?,
        polynomial_id()?,
    ];
    let scoped = vec![
        outer_derived()?,
        router_short_derived()?,
        router_cycle_derived()?,
        read_checking_derived()?,
        output_check_derived()?,
        val_evaluation_derived()?,
        ram_val_evaluation_derived()?,
        bytecode_address_derived()?,
        bytecode_cycle_derived()?,
        ram_ra_product_derived()?,
        bits_reduction_derived()?,
        image_init_derived()?,
        chunk_mirror_derived()?,
        link_derived()?,
        derived_id()?,
        router_short_challenge()?,
        registers_read_challenge()?,
        ram_val_challenge()?,
        registers_val_challenge()?,
        bytecode_challenge()?,
        ram_ra_challenge()?,
        bits_reduction_challenge()?,
        link_challenge()?,
        challenge_id()?,
    ];
    Ok((polynomials, scoped))
}

/// The base path of one layout, after checking each batch against its schedule.
///
/// A member must be present exactly when its relation is listed as `Base`; a required member
/// must be listed as `Base`; each batch's present members must match the member count of its
/// `BatchPrelude`; and the base path must have 17 distinct relations.
fn base_path(
    layout: &str,
    batches: &[Batch],
    relations: &IdEnum,
) -> Result<Vec<RelationId>, String> {
    let mut path = Vec::new();
    for batch in batches {
        let mut present = 0;
        for member in &batch.members {
            let name = tag(&member.relation);
            let base = relations
                .ctors
                .iter()
                .find(|ctor| ctor.name == name)
                .ok_or_else(|| format!("RelationId.{name} is not listed"))?
                .scope
                == Scope::Base;
            if member.detail.is_some() != base || (!member.optional && !base) {
                return Err(format!(
                    "{layout}: {:?}.{} ({name}) is {} but RelationId.{name} is listed as {}",
                    batch.host,
                    member.name,
                    if member.detail.is_some() {
                        "present"
                    } else {
                        "absent"
                    },
                    if base { "Base" } else { "Outside" },
                ));
            }
            if member.detail.is_some() {
                present += 1;
                path.push(member.relation);
            }
        }
        if present != batch.windows.len() {
            return Err(format!(
                "{layout}: batch {:?} has {present} present members but its schedule has {}",
                batch.host,
                batch.windows.len()
            ));
        }
    }
    let distinct: BTreeSet<RelationId> = path.iter().copied().collect();
    if path.len() != BASE_PATH_LEN || distinct.len() != BASE_PATH_LEN {
        return Err(format!(
            "{layout}: the base path has {} members ({} distinct), not {BASE_PATH_LEN}",
            path.len(),
            distinct.len()
        ));
    }
    Ok(path)
}

/// Checks that the `Base` constructors of each enum other than `RelationId` are exactly the
/// constructors that the base-path members' expressions use.
fn check_scopes(listed: &[&IdEnum], used: &Tags) -> Result<(), String> {
    let mut problems = Vec::new();
    for listing in listed {
        if listing.name == "RelationId" {
            continue;
        }
        let base: BTreeSet<&str> = listing
            .ctors
            .iter()
            .filter(|ctor| ctor.scope == Scope::Base)
            .map(|ctor| ctor.name.as_str())
            .collect();
        let found: BTreeSet<&str> = used
            .iter()
            .filter(|(name, _)| *name == listing.name)
            .map(|(_, ctor)| ctor.as_str())
            .collect();
        for ctor in base.difference(&found) {
            problems.push(format!(
                "{}.{ctor} is listed as Base but unused",
                listing.name
            ));
        }
        for ctor in found.difference(&base) {
            problems.push(format!(
                "{}.{ctor} is used but listed as Outside",
                listing.name
            ));
        }
    }
    let unknown: BTreeSet<&str> = used
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| listed.iter().all(|listing| listing.name != *name))
        .collect();
    for name in unknown {
        problems.push(format!("{name} is used but not listed"));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("\n"))
    }
}

/// The base path, the same at every sample layout, after every self-check, with the ids it uses.
fn checked_base_path(listed: &[&IdEnum], relations: &IdEnum) -> Result<Vec<RelationId>, String> {
    let mut path: Option<Vec<RelationId>> = None;
    let mut used = Tags::new();
    for sample in samples()? {
        let batches = batches(sample.t, &sample.layout)?;
        let found = base_path(&format!("sample {}", sample.index), &batches, relations)?;
        if let Some(path) = &path {
            if *path != found {
                return Err(format!(
                    "the base paths differ at sample {}: {path:?} and {found:?}",
                    sample.index
                ));
            }
        }
        path = Some(found);
        for member in batches.iter().flat_map(|batch| &batch.members) {
            used.extend(member.tags().into_iter().flatten());
        }
    }
    check_scopes(listed, &used)?;
    path.ok_or_else(|| "the sample list is empty".to_owned())
}

/// A Lean string list.
fn string_list<'a>(items: impl Iterator<Item = &'a str>) -> String {
    let quoted: Vec<String> = items.map(|item| format!("\"{item}\"")).collect();
    format!("[{}]", quoted.join(", "))
}

/// Renders one enum: the inductive, its tag lists and the `run_meta` check of its names.
fn render_enum(out: &mut String, listing: &IdEnum) -> Result<(), formatting::Error> {
    let name = listing.name;
    writeln!(out, "/-- {} -/", listing.doc)?;
    writeln!(out, "inductive {name} where")?;
    for ctor in &listing.ctors {
        writeln!(out, "  /-- {} -/", ctor.doc)?;
        if ctor.binders.is_empty() {
            writeln!(out, "  | {}", ctor.name)?;
        } else {
            writeln!(out, "  | {} {}", ctor.name, ctor.binders)?;
        }
    }
    writeln!(out, "  deriving DecidableEq, Repr\n")?;
    writeln!(
        out,
        "/-- The constructor names of `{name}` in Rust declaration order. -/"
    )?;
    writeln!(
        out,
        "def {name}.ctorTags : List String :=\n  {}\n",
        string_list(listing.ctors.iter().map(|ctor| ctor.name.as_str()))
    )?;
    writeln!(
        out,
        "/-- The constructors of `{name}` that the base path uses, in declaration order. -/"
    )?;
    writeln!(
        out,
        "def {name}.basePathTags : List String :=\n  {}\n",
        string_list(
            listing
                .ctors
                .iter()
                .filter(|ctor| ctor.scope == Scope::Base)
                .map(|ctor| ctor.name.as_str())
        )
    )?;
    writeln!(
        out,
        "run_meta checkCtorTags ``BinaryJoltQed.Protocol.{name} {name}.ctorTags\n"
    )
}

const PREAMBLE: &str = r#"import Lean

/-! The id enums of `binary-jolt-verifier/src/ids.rs`.

Each Rust id enum is an inductive with the same constructors in declaration order and the same
payloads. `E.ctorTags` lists the constructor names; a `run_meta` checks it against the
environment. `E.basePathTags` lists the constructors that the base path uses: a public program,
a Single proof, aligned `rv64i`, no advice and no add-ons. The generator checked those scopes
against the input and output expressions of the base-path members at every sample layout of
`Tests/Protocol/Samples.lean`. `basePath` lists the 17 members of the seven base-path batches in
wire order. -/

namespace BinaryJoltQed.Protocol

open Lean in
/-- Fails unless the constructors of the inductive `type`, read from the environment, are named
`tags` in order. -/
def checkCtorTags (type : Name) (tags : List String) : MetaM Unit := do
  let some (.inductInfo info) := (← getEnv).find? type
    | throwError "{type} is not an inductive type"
  let names := info.ctors.map (·.getString!)
  unless names == tags do
    throwError "{type}: constructors {names} differ from {tags}"

"#;

const OPENING_ID: &str = r"/-- An opening: a polynomial evaluated at the opening point of a relation. -/
structure OpeningId where
  /-- The opened polynomial. -/
  polynomial : PolynomialId
  /-- The relation whose opening point the evaluation is at. -/
  relation : RelationId
  deriving DecidableEq, Repr

";

/// Renders `Protocol/Catalogue/Ids.lean` from the verifier's id enums and batch structs.
///
/// # Errors
///
/// Fails when a listing does not match the verifier: see the module documentation.
pub fn render_protocol_ids() -> Result<String, Box<dyn Error>> {
    let (polynomials, scoped) = enums()?;
    let listed: Vec<&IdEnum> = polynomials.iter().chain(&scoped).collect();
    let relations = polynomials
        .iter()
        .find(|listing| listing.name == "RelationId")
        .ok_or("RelationId is not listed")?;
    let path = checked_base_path(&listed, relations)?;

    let mut out = String::from(HEADER);
    out.push('\n');
    out.push_str(PREAMBLE);
    for listing in &polynomials {
        render_enum(&mut out, listing)?;
    }
    out.push_str(OPENING_ID);
    for listing in &scoped {
        render_enum(&mut out, listing)?;
    }
    writeln!(
        out,
        "/-- The {BASE_PATH_LEN} members of the base path in wire order: batch order from \
         `Schedule::hosts()`, member order from the `#[derive(SumcheckBatch)]` structs. -/"
    )?;
    let members: Vec<String> = path
        .iter()
        .map(|relation| format!(".{}", tag(relation)))
        .collect();
    writeln!(
        out,
        "def basePath : List RelationId :=\n  [{}]\n",
        members.join(",\n   ")
    )?;
    writeln!(
        out,
        "/-- The base path has {BASE_PATH_LEN} members. -/\ntheorem basePath_length : \
         basePath.length = {BASE_PATH_LEN} := rfl\n"
    )?;
    out.push_str("end BinaryJoltQed.Protocol\n");
    Ok(out)
}
