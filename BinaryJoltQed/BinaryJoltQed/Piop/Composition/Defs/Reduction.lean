import BinaryJoltQed.Piop.Composition.Defs.Links
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Reduction
import BinaryJoltQed.Piop.Openings.Defs.Protocol

/-!
# The last cycle reduction and the two opening checks

The native fold uses the configured bytecode rows. The joint family member takes the
pointer reads, advice and port claims in global key order. Only growth sheets defer its
terminal to the column Sum-check.

## Main definitions

* `MemoryClaims.reduction` gathers the earlier openings at their original points.
* `portTensors` reads each family's report after the preceding record members.
* `LastOpening.run` checks the original commitment and any auxiliary commitment.

## Main results

The statements about the projected claims are in `Proofs/Interfaces.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Protocol Verifier.Transcript Hosted Integer.Bridge
open Reduce.Cycles Reduce.Ports Memory.Bytecode Openings

variable {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}
  {placement : PortPlacement geometry view} {native : NativeConfiguration admitted}

/-- The original query and the auxiliary claim fixed by the outer batch, if present.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
inductive LastOpening (view : TableView admitted bundle) where
  /-- The last check reads only the original sheets. -/
  | original (access : ColumnAccess view)
  /-- A multilevel schedule also opens the 128 pending partials. -/
  | both {highBits : ℕ} (access : ColumnAccess view) (claim : AuxiliaryClaim highBits)
      (auxiliary : OracleMap bundle (auxiliarySlot highBits).bundle)

/-- Check every opening before discarding the handles. The shape selects direct openings
or the column reduction independently of the auxiliary claim. -/
def LastOpening.run (shape : BatchShape admitted) (output : CyclesOutput view shape) :
    LastOpening view → Batches bundle
  | .original access =>
    Batches.applyBatch (configuredOpening view shape access) output
      (PhaseMap.hosted .openColumns 2) fun _ => .finish
  | .both access claim auxiliary =>
    Batches.applyBatch (openingWithAuxiliary view shape access id auxiliary)
      (claim, output) (PhaseMap.hosted .openColumns 2) fun _ => .finish

/-- Read the port reports at the ends of the shared windows. The record member, when
present, occupies index zero even if it had no rounds.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
def portTensors (placement : PortPlacement geometry view) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (preceding : ℕ) {shape : NativeShape}
    {shapes : List MemberShape} (output : HostOutput shape shapes) : List (TensorClaim view) :=
  let reports := List.ofFn fun index => List.ofFn (output.2.2.2.1 index)
  portClaims placement input draws
    (fun family => tailPoint (geometry.recordBits family + 1) output.1)
    fun family index =>
      let first := familyPosition (O := bundle) geometry (pointerReads geometry) placement.tables
        input draws preceding family
      (reports.getD first []).getD index.val 0

/-- The extra column coefficients follow the five native ones. The load increment precedes
the folded bridge read and the relative address.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
def addedColumns (router : RouterClaims admitted geometry)
    (bridge : Option (AddedColumnClaim 256)) : List (AddedColumnClaim 256) :=
  let point := EvalContext.slice router.slot 0 6
  let increment : AddedColumnClaim 256 := ⟨(BridgeRead.weight point · .increment), router.increment⟩
  (if geometry.occupied .load then [increment] else []) ++ bridge.toList ++
    router.cells.toList.map fun cells =>
      ⟨fun column => addressValue admitted.widths point (fun bit => bit == column), cells.address⟩

/-- The five bytecode fold values, with the advice and straddle terms in the router group.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadCycleInputClaims` -/
def bytecodeFolds {occupancy : Occupancy} (output : ConfiguredOutput admitted native occupancy) :
    Vector F128 5 :=
  let groups : Fin 5 → Tables.BytecodeGroup := ![.router, .read, .value, .entry, .next]
  Vector.ofFn fun index => EvalContext.mleAt output.aBc
    (configuredFoldTable admitted native occupancy output.points output.coefficients (groups index))

/-- The eight native claims are evaluated at the points where they were first reported.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
def MemoryClaims.nativeInput (claims : MemoryClaims native placement) {occupancy : Occupancy}
    (output : ConfiguredOutput admitted native occupancy) : StageInput admitted :=
  let router := claims.router.values
  { claims := ⟨output.addressClaim, claims.reads.values.ramRa, claims.value.values.ramRa,
      router.variantBits, router.pos0, router.pos1, router.shouldBranch, claims.value.values.inc⟩
    x := Vector.ofFn claims.router.slot
    r₃ := Vector.ofFn claims.router.cycle
    r₄ := Vector.ofFn claims.reads.r₄
    r₅ := Vector.ofFn claims.value.r₅
    aRam := Vector.ofFn claims.reads.aRam
    aBc := Vector.ofFn output.aBc
    folds := bytecodeFolds output }

/-- An empty list of tensor claims removes the family member altogether.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::draw_admitted` -/
def reductionShape (admitted : Verifier.Admitted) (added families : ℕ) : BatchShape admitted :=
  ⟨certifiedMirrorSet admitted.widths, added, if families = 0 then none else some families⟩

/-- The integer claims precede the load and store claims. The column and family
coefficients are all drawn inside the same configured reduction.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def MemoryClaims.reduction (claims : MemoryClaims native placement) {occupancy : Occupancy}
    (output : ConfiguredOutput admitted native occupancy) (bridge : Option (AddedColumnClaim 256))
    (integer ports : List (TensorClaim view)) (opening : LastOpening view) : Batches bundle :=
  let added := addedColumns claims.router bridge
  let families := integer ++ ports
  let shape := reductionShape admitted added.length families.length
  let input : Reduce.Cycles.ConfiguredInput view shape :=
    { base := claims.nativeInput output
      added := fun index =>
        let claim := added.get index
        ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
          else 0, claim.value⟩
      family := fun index => families.get (Fin.cast (by
        simp [shape, reductionShape, familySize]; split <;> simp_all) index) }
  Batches.applyBatch (reduceCycles view shape) input (PhaseMap.hosted .reduceCycles 2) fun result =>
    LastOpening.run shape result opening

end BinaryJoltQed.Piop.Composition
