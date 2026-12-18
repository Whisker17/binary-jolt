import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Languages
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode

/-!
# The interface of the final cycle reduction

The composed protocol passes each batch only the output statement of the batch before it. Each
batch therefore reads an accumulating record of the earlier outputs, and adds its own output to
it (`docs/reader-path.md`). The record type `R` is a parameter here:
the stage reads it through a projection (`Upstream`) and keeps the whole record next to its output
(`updateOutput`), so every claim that it does not consume is passed on unchanged.

A record holds only primitive data: opening values, points and the draws that derived values
read. The five bytecode folds are derived from the record by `memory.bytecode` (batch 5a), from
the 256 public bytecode columns at $a_{\rm bc}$ and its draws. On RV64I those draws are the 17
bytecode coefficients (`Prior`, `bytecodeFoldsOf`); under mask 3 batch 5a also draws the consumer
and straddle coefficients, and supplies the folds as `Upstream.folds`.

## Main definitions

* `UpstreamValues`: the claims and points that the stage reads, grouped by the stage that
  produces them.
* `Upstream`, `projectInput`: the projection of a record to the stage's input.
* `updateOutput`: the record with the stage's output.
* `Prior`, `bytecodeFoldsOf`, `Prior.upstream`: the RV64I record and its projection.
* `protocol`: the stage's protocol, `reduceCycles`.

## Main statements

None. `Statements.lean` states that the update keeps the record (`ReduceCyclesUpdateKeeps`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle}

/-- The claims and points of the accumulated record that the final cycle reduction reads, grouped
by the stage that produces them.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
structure UpstreamValues (admitted : Admitted) where
  /-- $x$, the slot point of `router.slots`. -/
  x : Vector F128 17
  /-- $r_3$, the cycle point of `router.cycles`. -/
  r₃ : Vector F128 admitted.logT
  /-- The `VariantBits` claim of `router.cycles` at $r_3$. -/
  variantBits : F128
  /-- The $\mathrm{Pos}_0$ claim of `router.cycles` at $r_3$. -/
  posRa0 : F128
  /-- The $\mathrm{Pos}_1$ claim of `router.cycles` at $r_3$. -/
  posRa1 : F128
  /-- The `ShouldBranch` claim of `router.cycles` at $r_3$. -/
  shouldBranch : F128
  /-- $r_4$, the cycle point of `memory.read`. -/
  r₄ : Vector F128 admitted.logT
  /-- $a_{\rm ram}$, the RAM address point of `memory.read`. -/
  aRam : Vector F128 admitted.logKRam
  /-- The RAM address claim `ram_ra` of `memory.read` at $(a_{\rm ram}, r_4)$. -/
  ramRaRead : F128
  /-- $r_5$, the cycle point of `memory.value`. -/
  r₅ : Vector F128 admitted.logT
  /-- The RAM address claim `ram_ra` of `memory.value` at $(a_{\rm ram}, r_5)$. -/
  ramRaVal : F128
  /-- The `Inc` claim of `memory.value`'s registers member at $r_5$. -/
  inc : F128
  /-- $a_{\rm bc}$, the program-index point of `memory.bytecode`. -/
  aBc : Vector F128 admitted.logKBytecode
  /-- The address claim of `memory.bytecode` at $a_{\rm bc}$. -/
  addressClaim : F128

/-- **The projection of a record of type `R`** to what the final cycle reduction reads: the
upstream claims and points, the five bytecode folds that batch 5a derives from the record, the
added column claims (Inc link, bridge, straddle, in this order) and the tensor claims of the
joint family member, port straddle claims included, in the order of `FamilyClaims::ordered`.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
structure Upstream (R : Type) (view : TableView admitted O) (shape : BatchShape admitted) where
  /-- The upstream claims and points. -/
  values : R → UpstreamValues admitted
  /-- The five bytecode folds in `CycleWeight` order. Under mask 3 these are the extensions of
  `Memory.Bytecode.configuredFoldTable` at the bytecode address point. -/
  folds : R → Vector F128 5
  /-- The added column claims. -/
  added : R → Fin shape.addedCount → AddedColumnClaim view.traceColumns
  /-- The tensor claims of the joint family member. -/
  family : R → Fin (familySize shape) → TensorClaim view

/-- **The input of the final cycle reduction** projected from the record `r`: the eight claims,
the points, the folds, the added column claims and the tensor claims. -/
def projectInput {R : Type} {view : TableView admitted O} {shape : BatchShape admitted}
    (upstream : Upstream R view shape) (r : R) : ConfiguredInput view shape where
  base :=
    let values := upstream.values r
    { claims :=
        { addressClaim := values.addressClaim
          ramRaRead := values.ramRaRead
          ramRaVal := values.ramRaVal
          variantBits := values.variantBits
          posRa0 := values.posRa0
          posRa1 := values.posRa1
          shouldBranch := values.shouldBranch
          inc := values.inc }
      x := values.x
      r₃ := values.r₃
      r₄ := values.r₄
      r₅ := values.r₅
      aRam := values.aRam
      aBc := values.aBc
      folds := upstream.folds r }
  added := upstream.added r
  family := upstream.family r

/-- The record after the stage: the whole record before it, which keeps every claim that the
stage does not consume, next to the stage's output $(r_6, C, \text{endpoint})$. The column
values and the family endpoint go on to the openings. -/
def updateOutput {R : Type} {view : TableView admitted O} {shape : BatchShape admitted} (r : R)
    (output : CyclesOutput view shape) : R × CyclesOutput view shape :=
  (r, output)

/-- **The RV64I record**: the upstream values and the 17 bytecode coefficients that
`memory.bytecode` draws. -/
structure Prior (admitted : Admitted) extends UpstreamValues admitted where
  /-- The 17 bytecode coefficients that `memory.bytecode` draws. -/
  bytecodeCoefficients : Vector F128 17

/-- The five bytecode folds of the RV64I record, in `CycleWeight` order: `foldsFromColumns` of the
256 public bytecode columns at $a_{\rm bc}$ (`columnsAt`) with the stored bytecode coefficients,
as `Verifier.Stages.Memory.Bytecode.verifyPrepared` computes them.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` -/
def bytecodeFoldsOf (prior : Prior admitted) : Vector F128 5 :=
  let inputs := Stages.Memory.Bytecode.execInputs admitted prior.x.toArray prior.aRam.toArray
    prior.aBc.toArray (Stages.Memory.Bytecode.coeff prior.bytecodeCoefficients)
  let columns := Stages.Memory.Bytecode.columnsAt inputs prior.aBc.toArray
  Stages.Memory.Bytecode.foldsFromColumns inputs fun y => columns[y]

/-- **The RV64I projection**: the upstream values of the record, the folds computed from its 17
bytecode coefficients (`bytecodeFoldsOf`), no added claim and no tensor claim. -/
def Prior.upstream (admitted : Admitted) :
    Upstream (Prior admitted) (baseView admitted) (BatchShape.base admitted) where
  values := Prior.toUpstreamValues
  folds := bytecodeFoldsOf
  added _ := Fin.elim0
  family _ := Fin.elim0

/-- The protocol of the stage for the composition: `reduceCycles` for the committed table `view`
and the batch shape `shape`. -/
abbrev «protocol» (view : TableView admitted O) (shape : BatchShape admitted) :=
  reduceCycles view shape

end BinaryJoltQed.Piop.Reduce.Cycles
