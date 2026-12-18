import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured
import BinaryJoltQed.Piop.Router.Cycles.Defs.Summand

/-!
# The openings on either side of the configured bytecode lookup

The earlier batches open fetched fields at their own cycle points. The final cycle reduction
uses five folds at the bytecode address point. The verifier reconstructs these folds from the
packed columns and the public PC geometry.

## Main definitions

* `configuredOpeningsAt` and `ConfiguredClaimsHold` give the true input claims.
* `configuredFoldsFromColumns` reads the five folds from the 256 column evaluations.
* `configuredFoldsAt` evaluates the public columns and reconstructs the folds at a point.
* `ConfiguredOutput.folds` gives the cycle reduction the folds in the order it expects.

## Main results

`Statements.lean` relates these openings to the configured input identity and address claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (Claims)
open Protocol.Tables (BytecodeGroup)
open EvalContext (mleAt)
open Router.Cycles (tableAt)

/-- The fifteen fetched fields at their upstream points. The router opens words and selectors
at its slot coordinates and $r_3$. The register batches open the same destination indicator at
two different cycle points, $r_4$ for the read and $r_5$ for the write. The last cycle of
`Tables.nextPC` uses the header's final PC.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
def configuredOpeningsAt (admitted : Admitted) (native : NativeConfiguration admitted)
    (points : Points admitted) (bits : BitTable admitted) : Claims :=
  let table := fieldTable bits
  let widths := admitted.widths
  let pub := native.pub
  let context := bytecodeContext admitted points (fun _ => 0) (fun _ => 0)
  let word (column : Fin 64 → Fin (2 ^ admitted.logT) → F128) :=
    tableAt admitted column context.p points.r₃
  { imm := word (Tables.imm widths table pub)
    fallThroughPC := word (Tables.ft widths table pub)
    pcPlusImm := word (Tables.pcImm widths table pub)
    pc := word (Tables.pc widths table pub)
    nextPC := word (Tables.nextPC widths table pub)
    variant := tableAt admitted (Tables.variant widths table pub)
      (context.factorPoint .variant) points.r₃
    shiftKind := tableAt admitted (Tables.shiftKind widths table pub)
      (context.factorPoint .shiftKind) points.r₃
    accessKind := tableAt admitted (Tables.accessKind widths table pub)
      (context.factorPoint .accessKind) points.r₃
    keyKind := tableAt admitted (Tables.keyKind widths table pub)
      (context.factorPoint .keyKind) points.r₃
    branch := mleAt points.r₃ (Tables.branch widths table pub)
    rs1Ra := tableAt admitted (Tables.rs1Ra widths table pub) context.aReg points.r₄
    rs2Ra := tableAt admitted (Tables.rs2Ra widths table pub) context.aReg points.r₄
    rdWaRead := tableAt admitted (Tables.rdWa widths table pub) context.aReg points.r₄
    rdWaWrite := tableAt admitted (Tables.rdWa widths table pub) context.aReg points.r₅
    store := mleAt points.r₅ (Tables.store widths table pub) }

/-- Every input claim equals its opening on the configured rows. The router opens the added
fields at $r_3$. When M is enabled with no records, the verifier still draws the Advice
coefficient, so the fetched Advice indicator must evaluate to zero.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression` -/
def ConfiguredClaimsHold (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (record : ConfiguredInput admitted native occupancy)
    (bits : BitTable admitted) : Prop :=
  let points := record.base.points
  let fetched := Tables.fetch admitted.widths (fieldTable bits)
  record.base.claims = configuredOpeningsAt admitted native points bits ∧
    (native.configuration.adv = true →
      record.adviceClaim.value = mleAt points.r₃ (fetched (adviceRowTable native))) ∧
    (occupancy.straddle = true →
      record.straddleValue.value = mleAt points.r₃ (fetched (straddleRowTable native)))

/-- Reconstruct the five folds from the packed columns at the address point. The configured
layout determines the variant and register positions. The router weights each variant column
by its straddle tag and reads the Advice indicator from the same columns. The PC and
fall-through PC come from the address point even on invalid rows.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns` -/
def configuredFoldsFromColumns (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128)
    (aBc : Fin admitted.logKBytecode → F128) (columns : Fin 256 → F128) :
    BytecodeGroup → F128 :=
  let configuration := native.configuration
  let layout := Protocol.Configured.laneLayout configuration
  let context := bytecodeContext admitted points (nativeCoefficients coefficients) aBc
  let γ := context.γBc
  let base := admitted.program.pcBase.toBitVec
  let geometry := Exec.pcLift (fun bit => Protocol.eq context.p (Protocol.bits bit))
    (Array.ofFn aBc)
  let pc := geometry base
  let fallThroughPC := geometry (base + 4#64)
  let imm := mleAt context.p
    (SheetReading.Configured.imm configuration admitted.lowestAddress.toBitVec columns)
  let pcImm := mleAt context.p (SheetReading.Configured.pcImm configuration base columns)
  let variant := mleAt (context.factorPoint .variant)
    (SheetReading.Configured.variant configuration columns)
  let kind (factor : KindFactor) (digit : BinaryJoltQed.Bytecode.Variant → Option ℕ) :=
    mleAt (context.factorPoint factor) fun selector =>
      SheetReading.Configured.kind configuration digit columns selector.val
  let flag (predicate : BinaryJoltQed.Bytecode.Variant → Bool) :=
    SheetReading.Configured.flag configuration predicate columns
  let register (start : ℕ) := mleAt context.aReg
    (SheetReading.Configured.register configuration start columns)
  let advice := flag (fun selected => decide (selected = .ADVICE))
  let straddle := ∑ selector : Fin (Protocol.Configured.variantCount configuration),
    straddleTag configuration (Protocol.Configured.variantAt configuration selector.val) *
      SheetReading.lane columns selector.val
  fun group => match group with
    | .router =>
        γ .imm * imm + γ .fallThroughPC * fallThroughPC + γ .pcPlusImm * pcImm + γ .pc * pc +
          γ .variant * variant +
          γ .shiftKind * kind .shiftKind (Protocol.Configured.shiftDigit configuration) +
          γ .accessKind * kind .accessKind (Protocol.Configured.accessDigit configuration) +
          γ .keyKind * kind .keyKind (Protocol.Configured.keyDigit configuration) +
          γ .branch * flag (Protocol.Configured.isBranch configuration) +
          adviceCoefficient native occupancy coefficients * advice +
          straddleCoefficient native occupancy coefficients * straddle
    | .read => γ .rs1Ra * register layout.rs1 + γ .rs2Ra * register layout.rs2 +
        γ .rdWaRead * register layout.rd
    | .value => γ .rdWaWrite * register layout.rd +
        γ .store * flag (Protocol.Configured.isStore configuration)
    | .entry => γ .entry * pc
    | .next => γ .next * pc

/-- The folds that the verifier passes to the cycle reduction. For a public program the
verifier evaluates all 256 columns itself at the address point.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` -/
def configuredFoldsAt (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128)
    (aBc : Fin admitted.logKBytecode → F128) : BytecodeGroup → F128 :=
  configuredFoldsFromColumns admitted native occupancy points coefficients aBc
    (fun column => mleAt aBc (configuredColumnTable admitted native column))

/-- The five folds in the order that `Reduce.Cycles.Upstream.folds` expects. The address
claim itself plays no part in reconstructing them.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
def ConfiguredOutput.folds {admitted : Admitted} {native : NativeConfiguration admitted}
    {occupancy : Occupancy} (output : ConfiguredOutput admitted native occupancy) :
    Vector F128 5 :=
  let fold := configuredFoldsAt admitted native occupancy output.points output.coefficients output.aBc
  #v[fold .router, fold .read, fold .value, fold .entry, fold .next]

end BinaryJoltQed.Piop.Memory.Bytecode
