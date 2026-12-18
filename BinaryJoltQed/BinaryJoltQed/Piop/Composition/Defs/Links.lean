import BinaryJoltQed.Piop.Composition.Defs.Router

/-!
# The crossing loads and stores of the cycle batch

The link draw contains a triple of coefficients and a record point for each occupied
family. The prover gives the record-side targets before the joint batching draw.

## Main definitions

* `linkPhase` orders the coordinates by family.
* `links` constructs the two trace-side members and their shared sources.
* `routerClaims` keeps the claimed weights, counts and targets for the port members.

## Main results

The link identities are in `Proofs/Interfaces.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Verifier Verifier.Transcript Protocol Router.Cycles Integer.Bridge
open Reduce.Ports

variable {admitted : Admitted} {bundle : OracleBundle} (geometry : PortGeometry)

/-- One joint draw, omitted if neither family has any records.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def linkPhase : Option LinkPhase :=
  let families := occupiedFamilies geometry
  if families.isEmpty then none else
    some ⟨(families.map fun family => 3 + geometry.recordBits family).sum,
      false, false, 0, 0, geometry.occupied .load, geometry.occupied .store⟩

/-- The offset of the triple in the draw. Loads precede stores. -/
def linkStart (family : StraddleFamily) : ℕ :=
  (((occupiedFamilies geometry).takeWhile (· != family)).map fun earlier =>
    3 + geometry.recordBits earlier).sum

/-- The three coefficients of the kind, relative address and value. -/
def coefficients (draws : List F128) (family : StraddleFamily) : Straddle.LinkCoefficients :=
  Straddle.LinkCoefficients.ofVector fun index =>
    draws.getD (linkStart geometry family + index.val) 0

/-- The point immediately after the coefficients, empty for a single record. -/
def recordPoint (draws : List F128) (family : StraddleFamily) :
    Fin (geometry.recordBits family) → F128 :=
  fun index => draws.getD (linkStart geometry family + 3 + index.val) 0

/-- The record side of the link, weighted by the equality polynomial of the draw.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_link_table` at `9780f8d31a` -/
def linkTarget (slot : Fin 17 → F128) (tables : PortTables geometry) (draws : List F128)
    (family : StraddleFamily) : F128 :=
  let alpha := coefficients geometry draws family
  ∑ index,
    let key := recordKey (pointerReads geometry family) (EvalContext.slice slot 0 6)
      (tables family index)
    equalityWeight (recordPoint geometry draws family) (vertexPoint index) *
      (alpha.kind * key.1 + alpha.address * key.2.1 + alpha.value * key.2.2)

/-- The prover reports the target of each occupied family in wire order. -/
def honestTargets {Data : Type} (slot : Fin 17 → F128) (tables : Data → PortTables geometry) :
    (phase : Option LinkPhase) → HonestLinkClaims Unit Data phase
  | none => ()
  | some _ => fun _ draws data index =>
    linkTarget geometry slot (tables data) (List.ofFn draws)
      ((occupiedFamilies geometry).getD index.val .load)

/-- Read the claimed targets after a possibly empty link phase. -/
def linkTargets : {phase : Option LinkPhase} → LinkData phase → List F128
  | none, _ => []
  | some _, data => List.ofFn data.2

/-- The word-relative address, in bytes. The base digits start above the three offset bits.
`crates/binary-jolt-prover/src/stages/router/cycles/straddle.rs::StraddleCodes::new` -/
def addressValue (widths : Layout.ChunkWidths) (point : Fin 6 → F128)
    (row : Fin 256 → Bool) : F128 :=
  wordLift point (BitVec.ofNat 64
    (8 * Layout.ramIndex widths row + Layout.digit row (Layout.posChunkStart 0) 3))

variable (native : Memory.Bytecode.NativeConfiguration admitted)
  (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
  (tables : bundle.Data → PortTables geometry) (input : Input admitted)

/-- The two links share the bytecode tag and address. The native router supplies the
old destination and, for loads, the increment.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def links : StraddleLinks admitted bundle (LinkedStatement Unit (linkPhase geometry))
    (geometry.occupied .load) (geometry.occupied .store) where
  claim linked index := (linkTargets linked.links).getD index.val 0
  coefficients linked index := coefficients geometry (List.ofFn linked.links.draws)
    ((occupiedFamilies geometry).getD index.val .load)
  shared _ data column cycle :=
    let bits := fieldTable (trace data)
    let point := EvalContext.slice input.slotPoint 0 6
    match column with
    | .weight => 0
    | .code => Tables.fetch admitted.widths bits (Memory.Bytecode.straddleRowTable native) cycle
    | .address => addressValue admitted.widths point (trace data cycle)
    | .rdPre => EvalContext.mleAt point fun bit =>
        Tables.rdPre admitted.widths bits native.pub bit cycle
    | .inc => EvalContext.mleAt point fun bit => Tables.incTable bits bit cycle
  weight linked data index cycle :=
    let family := (occupiedFamilies geometry).getD index.val .load
    let point := recordPoint geometry (List.ofFn linked.links.draws) family
    ∑ record, let row := tables data family record
      equalityWeight point (vertexPoint record) * row.selectorSum *
        Reduce.Ports.cycleProduct (pointerReads geometry family)
          (indexPoint geometry.logCycles cycle.val) row

/-- The native configuration before the links are attached. The record-side claim uses
the same weights and targets as the trace-side member at every link point.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
def nativeRouter (advice : Bool) :
    NativeConfiguration admitted ⟨bundle, trace⟩ Unit (linkPhase geometry) where
  view _ := input
  batch := routers native trace records input (geometry.occupied .load) advice
    (geometry.occupied .store) (linkPhase geometry)
  linkClaimsAt := honestTargets geometry input.slotPoint tables _
  pendingLinks slot data witness := ∀ family ∈ occupiedFamilies geometry,
    (linkTargets data).getD ((occupiedFamilies geometry).idxOf family) 0 =
      linkTarget geometry slot (tables witness) (List.ofFn data.draws) family
  familyHolds _ witness := ∀ family ∈ occupiedFamilies geometry,
    ∀ linked : LinkedStatement Unit (linkPhase geometry),
    let draws := List.ofFn linked.links.draws
    let point := recordPoint geometry draws family
    let alpha := coefficients geometry draws family
    linkTarget geometry input.slotPoint (tables witness) draws family =
      ∑ cycle : Fin (2 ^ admitted.logT),
        let columns := fun column => (links geometry native trace tables input).shared
          linked witness column cycle
        (∑ record, let row := tables witness family record
          equalityWeight point (vertexPoint record) * row.selectorSum *
            Reduce.Ports.cycleProduct (pointerReads geometry family)
              (indexPoint geometry.logCycles cycle.val) row) *
          Straddle.linkValue (if family = .load then .load else .store) alpha
            (columns .code) (columns .address) (columns .rdPre) (columns .inc)

/-- The public link statement passed on to the memory batches.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def routerClaims {advice : Bool} (cycle : Fin admitted.logT → F128)
    (values : CycleValues advice (geometry.occupied .load) (geometry.occupied .store))
    (linked : LinkedStatement Unit (linkPhase geometry))
    (opening : StraddleOpening (geometry.occupied .load) (geometry.occupied .store)) :
    RouterClaims admitted geometry where
  slot := input.slotPoint
  cycle := cycle
  values := values.base
  advice := values.adviceValue
  increment := values.incrementValue
  cells := if (occupiedFamilies geometry).isEmpty then none else some opening.shared
  link := coefficients geometry (List.ofFn linked.links.draws)
  point := recordPoint geometry (List.ofFn linked.links.draws)
  weight family := (List.ofFn opening.weights).getD ((occupiedFamilies geometry).idxOf family) 0
  count
    | .load => if present : geometry.occupied .load then values.loadCount present else 0
    | .store => if present : geometry.occupied .store then values.storeCount present else 0
  target family := (linkTargets linked.links).getD ((occupiedFamilies geometry).idxOf family) 0

end BinaryJoltQed.Piop.Composition
