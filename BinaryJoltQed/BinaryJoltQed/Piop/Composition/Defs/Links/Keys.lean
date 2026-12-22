import BinaryJoltQed.Piop.Composition.Defs.Links
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Straddle.Keys
import BinaryJoltQed.Piop.Router.Cycles.Defs.Join

/-!
# The epoch-1 crossing key links of the cycle batch

The link draw contains, for each occupied crossing family, loads first, a pair of coefficients
$(\alpha_K, \alpha_A)$ followed by the family's record point. The prover reports each family's
record-side target, the `LinkTable` target of its decoded table, before the joint batching draw.
Every `ReservedTable`, however it is built, carries the invariant that its record dimension is
the reserved one, so every record point reads exactly its own family's draws. `reserveTable`
builds one from a decoded table and rejects any other dimension, as the verifier does.
This model has no port link groups, as the epoch-5 model.

## Main definitions

* `crossingLinks`, `keyPhase`: the link groups and the phase.
* `keyStart`, `keyCoefficients`, `keyPoint`: the draws of one family.
* `ReservedTable`, `reserveTable`: a decoded table whose record dimension is the reserved one.
* `keyTarget`, `keyHonestTargets`: the record-side targets.
* `keyLinks`: the trace-side key links and their shared sources.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Verifier Verifier.Transcript Protocol Router.Cycles Integer.Bridge
open Reduce.Ports
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

variable {admitted : Admitted} {bundle : OracleBundle} (geometry : PortGeometry)

/-- The link groups: no port group, and each occupied crossing family with its record dimension.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def crossingLinks : Join.CrossingLinks where
  portGroups := []
  portFlags := 0
  portClasses := 0
  load := if geometry.occupied .load then some (geometry.recordBits .load) else none
  store := if geometry.occupied .store then some (geometry.recordBits .store) else none

/-- One joint draw, omitted if neither family has any records.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
def keyPhase : Option LinkPhase :=
  (crossingLinks geometry).phase

/-- The offset of a family's coefficient pair in the draw. Loads precede stores. -/
def keyStart (family : StraddleFamily) : ℕ :=
  (((occupiedFamilies geometry).takeWhile (· != family)).map fun earlier =>
    Join.crossingDraws (geometry.recordBits earlier)).sum

/-- The coefficients $(\alpha_K, \alpha_A)$ of a family. -/
def keyCoefficients (draws : List F128) (family : StraddleFamily) :
    Straddle.KeyCoefficients F128 :=
  Straddle.KeyCoefficients.ofVector fun index => draws.getD (keyStart geometry family + index.val) 0

/-- The record point immediately after the coefficients, of the reserved record dimension. -/
def keyPoint (draws : List F128) (family : StraddleFamily) :
    Fin (geometry.recordBits family) → F128 :=
  fun index => draws.getD (keyStart geometry family + 2 + index.val) 0

/-- A decoded crossing table whose record dimension is the one the geometry reserves, so its record
point is exactly the coordinates the phase draws for it. -/
structure ReservedTable (family : StraddleFamily) where
  /-- The decoded table. -/
  table : Straddle.Table family
  /-- The table's record dimension is the reserved one. -/
  dimension : table.logRecords = geometry.recordBits family

/-- Accept a decoded table only at the reserved record dimension. The verifier rejects any other
dimension as a geometry error ("u_P spans the record cube").
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def reserveTable (family : StraddleFamily) (table : Straddle.Table family) :
    Option (ReservedTable geometry family) :=
  if dimension : table.logRecords = geometry.recordBits family then some ⟨table, dimension⟩
  else none

/-- The record point of a reserved table, at the table's own record dimension. -/
def ReservedTable.point {geometry : PortGeometry} {family : StraddleFamily}
    (reserved : ReservedTable geometry family) (draws : List F128) :
    Fin reserved.table.logRecords → F128 :=
  fun index => keyPoint geometry draws family (Fin.cast reserved.dimension index)

/-- **The record-side target** of a family: the `LinkTable` target of its reserved table at the
bit point `bitPoint`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def keyTarget (bitPoint : Fin 6 → F128)
    (tables : (family : StraddleFamily) → ReservedTable geometry family)
    (draws : List F128) (family : StraddleFamily) : F128 :=
  Straddle.linkTableTarget (tables family).table (keyCoefficients geometry draws family) bitPoint
    ((tables family).point draws)

/-- The prover reports the target of each occupied family in wire order. -/
def keyHonestTargets {Data : Type} (bitPoint : Fin 6 → F128)
    (tables : Data → (family : StraddleFamily) → ReservedTable geometry family) :
    (phase : Option LinkPhase) → HonestLinkClaims Unit Data phase
  | none => ()
  | some _ => fun _ draws data index =>
    keyTarget geometry bitPoint (tables data) (List.ofFn draws)
      ((occupiedFamilies geometry).getD index.val .load)

variable (native : Memory.Bytecode.NativeConfiguration admitted)
  (trace : bundle.Data → BitTable admitted)
  (tables : bundle.Data → (family : StraddleFamily) → ReservedTable geometry family) (input : Input admitted)

/-- The key links share the bytecode kind code and the lifted address. Each family's weight
pushes the equality weight of its record point to the cycles of its live records.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def keyLinks : KeyLinks admitted bundle (LinkedStatement Unit (keyPhase geometry))
    (geometry.occupied .load) (geometry.occupied .store) where
  claim linked index := (linkTargets linked.links).getD index.val 0
  coefficients linked index := keyCoefficients geometry (List.ofFn linked.links.draws)
    ((occupiedFamilies geometry).getD index.val .load)
  shared _ data column cycle :=
    let bits := fieldTable (trace data)
    let point := EvalContext.slice input.slotPoint 0 6
    match column with
    | .code => Tables.fetch admitted.widths bits (Memory.Bytecode.straddleRowTable native) cycle
    | .address => addressValue admitted.widths point (trace data cycle)
    | .weight | .rdPre | .inc => 0
  weight linked data index cycle :=
    let family := (occupiedFamilies geometry).getD index.val .load
    let reserved := tables data family
    Straddle.pushWeight reserved.table.records
      (cubeWeight (reserved.point (List.ofFn linked.links.draws))) cycle.val

end BinaryJoltQed.Piop.Composition
