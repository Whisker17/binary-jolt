//! Renders the base-path wire registrations and the ordered opening coordinates for the sample
//! layouts. After deriving the Rust maps, rendering scans the IDs and coordinates once, with
//! a logarithmic lookup per opening to group IDs sharing a point. A lookup compares
//! up to the length of a point at each tree node.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;

use binary_jolt_verifier::ids::{
    CommittedPolynomial, OpeningId, RelationId, StaticPolynomial, VirtualPolynomial,
};

use super::layouts::{samples, HEADER};
use super::lean_term::lean_id;
use super::ledger::check_paths;
use super::opening_points::{opening_points, Coordinate, PointSource};

/// The common wire inventory, relative to `BinaryJoltQed/`.
pub const REGISTERED_OPENINGS_PATH: &str =
    "BinaryJoltQed/Protocol/Catalogue/RegisteredOpenings.lean";

/// The sample point maps, relative to `BinaryJoltQed/`.
pub const PROTOCOL_OPENING_POINTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/OpeningPoints.lean";

/// Lean IDs, with a range rendering for the two dense column families when the Rust IDs
/// form the full consecutive run. The checks and rendering are linear in the ID count
/// and the byte length of the emitted terms.
fn ids_term(ids: &[OpeningId]) -> Result<String, String> {
    let bytecode_address = OpeningId::virtual_polynomial(
        VirtualPolynomial::BytecodeAddressClaim,
        RelationId::BytecodeReadAddress,
    );
    if let Some((first, cols)) = ids.split_first() {
        if *first == bytecode_address
            && cols.iter().enumerate().all(|(i, id)| {
                *id == OpeningId::static_polynomial(
                    StaticPolynomial::BytecodeColumn(i),
                    RelationId::BytecodeReadAddress,
                )
            })
        {
            return Ok(format!(
                "{} :: (List.range {}).map (fun i => ⟨.static (.bytecodeColumn i), .bytecodeReadAddress⟩)",
                lean_id(first)?,
                cols.len()
            ));
        }
        if ids.iter().enumerate().all(|(i, id)| {
            *id == OpeningId::committed(CommittedPolynomial::Column(i), RelationId::BitsReduction)
        }) {
            return Ok(format!(
                "(List.range {}).map (fun i => ⟨.committed (.column i), .bitsReduction⟩)",
                ids.len()
            ));
        }
    }
    let terms = ids.iter().map(lean_id).collect::<Result<Vec<_>, _>>()?;
    Ok(format!("[{}]", terms.join(", ")))
}

/// Renders the common production wire inventory. After deriving the maps, it compares
/// each inventory with the first and renders the IDs in time linear in the inventory size
/// and emitted text.
///
/// # Errors
///
/// Fails if Rust's sampled inventories differ or an ID cannot be rendered.
pub fn render_registered_openings() -> Result<String, Box<dyn Error>> {
    const UPSTREAM_RELATIONS: &str = "upstream/crates/jolt-verifier/src/stages/relations.rs";
    check_paths([UPSTREAM_RELATIONS])?;
    let mut common = None;
    for sample in samples()? {
        let inventory = opening_points(sample.t, &sample.layout)?.wire;
        match &common {
            Some(expected) if *expected != inventory => {
                return Err(format!("wire registrations vary at sample {}", sample.index).into())
            }
            Some(_) => {}
            None => common = Some(inventory),
        }
    }
    let inventory = common.ok_or("missing sample wire inventories")?;
    let mut out = format!(
        r"{HEADER}
import BinaryJoltQed.Protocol.Catalogue.Ids

/-! # Registered output openings

The output IDs that the base-path members register through
`{UPSTREAM_RELATIONS}::ConcreteSumcheck::wire_output_openings`.
The generator checks that the inventories agree at all sample geometries. It renders
dense column families as ranges, which take linear time in their length to construct. -/

namespace BinaryJoltQed.Protocol.Catalogue.RegisteredOpenings

open BinaryJoltQed.Protocol

"
    );
    let mut entries = Vec::new();
    for (relation, ids) in inventory {
        let ids = ids.into_iter().collect::<Vec<_>>();
        let mut term = ids_term(&ids)?;
        let name = if relation == RelationId::BytecodeReadAddress {
            Some("bytecodeAddressRegisteredOutputs")
        } else if relation == RelationId::BitsReduction {
            Some("bitsReductionRegisteredOutputs")
        } else {
            None
        };
        if let Some(name) = name {
            writeln!(
                out,
                "/-- The registered outputs of `{}`, built in linear time in their number. -/
def {name} : List OpeningId :=
  {term}

",
                lean_id(&relation)?
            )?;
            name.clone_into(&mut term);
        }
        entries.push(format!("({}, {term})", lean_id(&relation)?));
    }
    writeln!(
        out,
        "/-- The registered outputs by member, with empty lists for members that register none.
Constructing the lists takes linear time in the number of members and registered outputs. -/
def wireOutputs : List (RelationId × List OpeningId) :=
  [{}]

end BinaryJoltQed.Protocol.Catalogue.RegisteredOpenings",
        entries.join(",\n   ")
    )?;
    Ok(out)
}

/// Renders contiguous coordinates of each source as slices, in time linear in the point
/// length and the emitted text.
fn point_term(point: &[Coordinate]) -> Result<String, String> {
    let mut parts = Vec::new();
    let mut rest = point;
    while let Some((first, tail)) = rest.split_first() {
        let count = 1 + tail
            .iter()
            .enumerate()
            .take_while(|(offset, coord)| {
                coord.source == first.source
                    && coord.complemented == first.complemented
                    && coord.index == first.index + offset + 1
            })
            .count();
        parts.push(format!(
            "pointSlice {} {} {count} {}",
            lean_id(&first.source)?,
            first.index,
            first.complemented
        ));
        rest = &rest[count..];
    }
    if parts.is_empty() {
        Ok("#[]".to_owned())
    } else {
        Ok(parts.join(" ++ "))
    }
}

/// Renders the sample coordinate maps. Beyond `samples` and one `opening_points` call per
/// sample, grouping `n` openings with at most `l` coordinates per point costs
/// `O(n * (l + 1) * log(n + 1))` per sample. Rendering then scans each ID and distinct point
/// once and spends time linear in the emitted bytes.
///
/// # Errors
///
/// Fails when Rust cannot resolve an opening or when an identifier cannot be rendered.
pub fn render_protocol_opening_points() -> Result<String, Box<dyn Error>> {
    let mut out = format!(
        r"{HEADER}
import BinaryJoltQed.Protocol.Catalogue.Ids
import BinaryJoltQed.Tests.Protocol.Samples

/-! # Verifier opening coordinates

The generator calls each member's `derive_opening_points` on Rust field vectors with
an independent basis bit per coordinate across the projected runs. It retains the order
and complement flag of every returned coordinate. Openings sharing a point share one row. The uncommitted RAM image uses
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Output::final_point`.
The mirror flip rows record Rust's complemented digit coordinates. -/

namespace BinaryJoltQed.Tests.Protocol.OpeningPoints

open BinaryJoltQed.Protocol BinaryJoltQed.Tests.Protocol.Samples

/-- The challenge vector containing an opening coordinate. -/
inductive PointSource where
"
    );
    for source in PointSource::ALL {
        let constructor = lean_id(&source)?;
        writeln!(out, "  | {}", &constructor[1..])?;
    }
    out.push_str(
        "  deriving DecidableEq

/-- The source, zero-based index, and whether Rust adds one to the coordinate. -/
abbrev Coordinate := PointSource × Nat × Bool

/-- A consecutive slice of tagged coordinates, built in time linear in its length. -/
private def pointSlice (source : PointSource) (start count : Nat) (complemented : Bool) :
    Array Coordinate :=
  Array.ofFn (fun i : Fin count => (source, start + i.val, complemented))

/-- The Rust maps at all sample layouts, built in time linear in the emitted IDs and coordinates. -/
def rustPointSamples : List (Nat × Layout.ChunkWidths × List (List OpeningId × Array Coordinate)) :=
",
    );
    let mut sample_terms = Vec::new();
    for sample in samples()? {
        let mut by_point = BTreeMap::<Vec<Coordinate>, Vec<OpeningId>>::new();
        for (id, point) in opening_points(sample.t, &sample.layout)?.points {
            by_point.entry(point).or_default().push(id);
        }
        let mut groups = Vec::new();
        for (point, ids) in by_point {
            groups.push(format!("({}, {})", ids_term(&ids)?, point_term(&point)?));
        }
        sample_terms.push(format!(
            "({}, {}, [\n    {}])",
            sample.trace_name(),
            sample.layout_name(),
            groups.join(",\n    ")
        ));
    }
    writeln!(
        out,
        "  [{}]

end BinaryJoltQed.Tests.Protocol.OpeningPoints",
        sample_terms.join(",\n   ")
    )?;
    Ok(out)
}
