import BinaryJoltQed.Piop.Composition.Defs.Memory
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Composition

/-!
# The five routers of RV64IM_Zicclsm

The slot and cycle batches share the configured sources. Variant reads the two crossing
counts. Memory always uses two word coordinates and reads the increment for a load link.

## Main definitions

* `machineTables` supplies the same lanes to the outer and slot batches.
* `cycleMember` multiplies each configured source by its selectors and cycle weight.
* `routers` reports the additional cells once for use by the gather and straddle links.

## Main results

The terminal and opening statements are in `Proofs/Interfaces.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Verifier.Stages.Router.Cycles (Values)
open scoped Interactive.Choreo.ProtocolNotation

variable {admitted : Admitted} {bundle : OracleBundle}
  (native : Memory.Bytecode.NativeConfiguration admitted)

/-- The three selector factors, padded with ones, on the rows of the configured program.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::factor_point` -/
def selectors (slotPoint : Fin 17 → F128) (witness : BitTable admitted) :
    Tables.LaneRouter → Fin 3 → Fin (2 ^ admitted.logT) → F128
  | .variant => ![cycleFactor admitted
      (Tables.variant admitted.widths (fieldTable witness) native.pub)
      (EvalContext.slice slotPoint 10 6), fun _ => 1, fun _ => 1]
  | .shift => ![positionFactor admitted slotPoint witness 0,
      positionFactor admitted slotPoint witness 1,
      cycleFactor admitted (Tables.shiftKind admitted.widths (fieldTable witness) native.pub)
        (EvalContext.slice slotPoint 12 3)]
  | .memory => ![positionFactor admitted slotPoint witness 0,
      cycleFactor admitted (Tables.accessKind admitted.widths (fieldTable witness) native.pub)
        (EvalContext.slice slotPoint 11 4), fun _ => 1]
  | .compare => ![positionFactor admitted slotPoint witness 0,
      positionFactor admitted slotPoint witness 1,
      cycleFactor admitted (Tables.keyKind admitted.widths (fieldTable witness) native.pub)
        (EvalContext.slice slotPoint 14 3)]
  | .branch => ![Tables.branch admitted.widths (fieldTable witness) native.pub,
      Tables.sbTable (fieldTable witness), fun _ => 1]

/-- The common eighteen openings. The RAM read includes all earlier port writes.
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks::opening_values` -/
def nativeValues (records : List Rv64i.StraddleRecord) (slotPoint : Fin 17 → F128)
    (cyclePoint : Fin admitted.logT → F128) (witness : BitTable admitted) : Values :=
  let table := fieldTable witness
  let word := fun (column : Fin 64 → Fin (2 ^ admitted.logT) → F128) =>
    tableAt admitted (fun a => column a) (EvalContext.slice slotPoint 0 6) cyclePoint
  { rs1 := word (Tables.rs1 admitted.widths table native.pub)
    rs2 := word (Tables.rs2 admitted.widths table native.pub)
    rdPre := word (Tables.rdPre admitted.widths table native.pub)
    imm := word (Tables.imm admitted.widths table native.pub)
    fallThroughPC := word (Tables.ft admitted.widths table native.pub)
    pcPlusImm := word (Tables.pcImm admitted.widths table native.pub)
    pc := word (Tables.pc admitted.widths table native.pub)
    nextPC := word (Tables.nextPC admitted.widths table native.pub)
    variantBits := tableAt admitted (Tables.variantBits admitted.widths table)
      (EvalContext.slice slotPoint 0 10) cyclePoint
    variant := tableAt admitted (Tables.variant admitted.widths table native.pub)
      (EvalContext.slice slotPoint 10 6) cyclePoint
    shiftKind := tableAt admitted (Tables.shiftKind admitted.widths table native.pub)
      (EvalContext.slice slotPoint 12 3) cyclePoint
    pos0 := tableAt admitted (Tables.posTable table 0) (EvalContext.slice slotPoint 6 3) cyclePoint
    pos1 := tableAt admitted (Tables.posTable table 1) (EvalContext.slice slotPoint 9 3) cyclePoint
    ramRead := word (Constraints.Run.ramRead admitted.widths table records native.pub)
    accessKind := tableAt admitted (Tables.accessKind admitted.widths table native.pub)
      (EvalContext.slice slotPoint 11 4) cyclePoint
    keyKind := tableAt admitted (Tables.keyKind admitted.widths table native.pub)
      (EvalContext.slice slotPoint 14 3) cyclePoint
    branch := EvalContext.mleAt cyclePoint (Tables.branch admitted.widths table native.pub)
    shouldBranch := EvalContext.mleAt cyclePoint (Tables.sbTable table) }

variable (trace : bundle.Data → BitTable admitted)
  (records : bundle.Data → List Rv64i.StraddleRecord)

/-- The outer and slot batches read both the native columns and the live straddle records.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def machineTables : Router.Slots.MachineTables (domain := ⟨admitted.logT⟩) ⟨bundle, trace⟩ :=
  ⟨native.configuration, admitted.widths, native.pub, admitted.lowestAddress.toBitVec,
    admitted.protectedWords, records⟩

variable (input : Input admitted) (load : Bool)

/-- One of the five degree-five products in catalogue order. The source and selector
coordinates are the ones of the preceding slot check.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term` -/
def factors (index : Fin 5) (data : bundle.Data) : Fin 5 → Fin (2 ^ admitted.logT) → F128 :=
  let router := memberCatalogueRouter index
  let source := Constraints.Run.source admitted.widths (fieldTable (trace data)) (records data)
    native.pub native.configuration.zicclsm load router.toLane
  let point := fun bit => input.slotPoint (Router.Slots.sourceSlot native.configuration.zicclsm
    router bit)
  let selected := selectors native input.slotPoint (trace data) router.toLane
  ![equalityTable admitted input.outerCyclePoint, cycleFactor admitted source point,
    selected 0, selected 1, selected 2]

/-- The source may read any committed sheet. -/
def cycleMember (index : Fin 5) : CycleMember admitted bundle where
  poly fixed data := cycleProduct fixed (factors native trace records input load index data)
  degreeOf_le fixed data :=
    cycleProduct_degreeOf_le fixed (factors native trace records input load index data)
  partialEvalFirst_poly fixed data :=
    partialEvalFirst_cycleProduct fixed (factors native trace records input load index data)

/-- The shared native cells at the cycle point. The count of a family is its parity
on each cycle, extended to the cycle point.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::expand` -/
def routerValues (advice store : Bool) (point : Fin admitted.logT → F128) (data : bundle.Data) :
    CycleValues advice load store where
  base := nativeValues native (records data) input.slotPoint point (trace data)
  advice _ := EvalContext.mleAt point (Tables.fetch admitted.widths (fieldTable (trace data))
    (Memory.Bytecode.adviceRowTable native))
  loadCount _ := EvalContext.mleAt point (Constraints.Run.familyCount (records data) false)
  storeCount _ := EvalContext.mleAt point (Constraints.Run.familyCount (records data) true)
  increment _ := tableAt admitted (Tables.incTable (fieldTable (trace data)))
    (EvalContext.slice input.slotPoint 0 6) point

/-- The two count sources occupy words 13 and 14 of Variant. The third Memory word
carries the increment exactly when the load family is present.
`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleVariantSymbolic`,
`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleMemorySymbolic` -/
def routerTerm {advice load store : Bool} (slot : Fin 17 → F128)
    (values : CycleValues advice load store) (index : Fin 5) : F128 :=
  let base := values.base
  let word := EvalContext.eqAt (EvalContext.slice slot 9 2)
  let count := EvalContext.eqAt (EvalContext.slice slot 0 10)
  if index = 0 then
    memberOutput slot base index + base.variant *
      ((if present : load then count (64 * 13) * values.loadCount present else 0) +
       (if present : store then count (64 * 14) * values.storeCount present else 0))
  else if index = 2 then
    (word 0 * base.ramRead + word 1 * base.rdPre + word 2 * values.incrementValue) *
      base.pos0 * base.accessKind
  else memberOutput slot base index

/-- The five native members, before the optional gather and links. The exit carries
the link challenges and targets unchanged.
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks` -/
def routers (advice store : Bool) (phase : Option LinkPhase) :
    NativeBatch admitted ⟨bundle, trace⟩ Unit phase where
  count := 5
  member _ := cycleMember native trace records input load
  claim _ := input.folds
  Opening := CycleValues advice load store
  openingAt _ := routerValues native trace records input load advice store
  terminal _ point values index :=
    Protocol.eq input.outerCyclePoint point * routerTerm input.slotPoint values index
  Out := (Fin admitted.logT → F128) × CycleValues advice load store × LinkData phase
  output linked point values := (point, values, linked.links)
  outputClaims := {claim | claim.1.2.1 =
    routerValues native trace records input load advice store claim.1.1 claim.2}
  routers_le := le_rfl
  outputSlotPoint _ := input.slotPoint
  outputCyclePoint := Prod.fst
  outputLinks output := output.2.2

end BinaryJoltQed.Piop.Composition
