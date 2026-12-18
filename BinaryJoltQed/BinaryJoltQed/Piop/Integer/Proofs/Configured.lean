import BinaryJoltQed.Piop.Integer.ConfiguredStatements
import BinaryJoltQed.Piop.Integer.Records.Proofs.Records
import BinaryJoltQed.Piop.Integer.Proofs.Configured.Encoding
import BinaryJoltQed.Piop.Integer.Proofs.Configured.Trace
import BinaryJoltQed.Piop.Integer.Proofs.Configured.Weights

/-!
# Proofs of the configured integer statements

The statements cover all M operations and both placements of the logical bits.

## Main definitions

See `Piop/Integer/ConfiguredStatements.lean` for the propositions.

## Main results

* `mulDivClassEquations_sound`, `mulDivClassEquations_complete`, `integerArgument_exists`:
  the operation checks and the machine interface.
* `configured_formConstantAt`, `configured_coefficientAt`: the two weight formulas.
* `configured_integerRecords`, `configured_honestRecords`: the trace obligations.
-/

namespace BinaryJoltQed.Piop.Integer

open Records

/-- Zero-extend the low $w$ advice bits and keep the native fields unchanged. -/
private def masked (w : ℕ) (r : MRecord) : MRecord :=
  { r with advice := (r.advice.setWidth w).setWidth 64 }

/-- Every word has the same low bits before and after masking. -/
private lemma maskedWord (w : ℕ) (hw : w ≤ 64) (r : MRecord) (word : RecordWord) :
    (masked w r).word word % 2 ^ w = r.word word % 2 ^ w := by
  cases word with
  | advice =>
    simp only [masked, MRecord.word, BitVec.toNat_setWidth,
      Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 hw), Nat.mod_mod]
  | _ => rfl

/-- The sign and all complemented or split views read only committed advice bits. -/
private lemma maskedView (w : ℕ) (pos : 0 < w) (hw : w ≤ 64) (r : MRecord) (view : ViewKind) :
    view.value w (masked w r) = view.value w r := by
  have sign (word : RecordWord) : signOf w ((masked w r).word word) = signOf w (r.word word) := by
    have bits := congrArg (fun n : ℕ => n.testBit (w - 1)) (maskedWord w hw r word)
    simpa [signOf, Nat.testBit_mod_two_pow, show w - 1 < w by omega] using bits
  have advice : (masked w r).advice.toNat % 2 ^ w = r.advice.toNat % 2 ^ w :=
    maskedWord w hw r .advice
  cases view with
  | word word => exact maskedWord w hw r word
  | flag flag => rfl
  | complement word source | tagged word =>
    simp only [ViewKind.value, truncate, sign]
    split <;> simp only [Nat.xor_mod_two_pow, maskedWord w hw r]
  | quotient | gapWithZero =>
    simp only [ViewKind.value, splitPacked, truncate, advice]
    rfl

/-- Masking preserves both the class equations and the sparse comparison. -/
private lemma maskedChecks (op : MOpcode) (r : MRecord) :
    MRecordChecks op r ↔ MRecordChecks op (masked op.width r) := by
  have pos : 0 < op.width := by cases op <;> simp [MOpcode.width]
  have hw : op.width ≤ 64 := by cases op <;> simp [MOpcode.width]
  have width : op.integerClass.width = op.width := by
    unfold MOpcode.integerClass
    cases op.shape <;> rfl
  have views : op.integerClass.viewValues (masked op.width r) = op.integerClass.viewValues r := by
    funext index
    unfold IntegerClass.viewValues
    rw [width]
    split
    · exact maskedView _ pos hw _ _
    · rfl
  simp only [MRecordChecks, ClassEquationsHold, views, SparseChecksHold, Comparison.Holds,
    maskedView _ pos hw r]
  rfl

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::validate_advice restricts
-- the advice to the opcode width. The native row still supplies the position and flags.
/-- The checks depend only on the committed advice bits and the native fields. -/
private lemma committedChecks (record : Constraints.Run.MRecord) :
    recordChecks record ↔ recordChecks record.withCommittedAdvice :=
  maskedChecks record.op (classRecord record)

/-- The class checks force the destination word of every M operation. -/
theorem mulDivClassEquations_sound : MulDivClassEquationsSound := by
  intro record checks
  exact mRecordChecks_sound record.op (classRecord record) checks

/-- The encoder supplies passing advice and flags for every pair of operands. -/
theorem mulDivClassEquations_complete : MulDivClassEquationsComplete := by
  intro cycle opcode first second
  exact encodedChecks cycle opcode first second

/-- The encoder and class checks instantiate the machine's integer argument. -/
theorem integerArgument_exists : IntegerArgumentExists := by
  have result (op : MOpcode) (a b : Rv64i.Word) :
      Constraints.Run.MOp.eval op a b = op.eval a b := by cases op <;> rfl
  refine ⟨⟨encodeIntegerFields, recordChecks, ?_, ?_, committedChecks⟩, rfl, rfl⟩
  · intro cycle op a b
    rw [result]
    exact mulDivClassEquations_complete cycle op a b
  · intro record checks
    rw [result]
    exact mulDivClassEquations_sound record checks

/-- The weighted block constants equal the constant evaluated over slots. -/
theorem configured_formConstantAt : ConfiguredFormConstantAt := by
  exact configuredFormConstantProof

/-- The public bit-weight evaluation agrees with the slotwise formula. -/
theorem configured_coefficientAt : ConfiguredCoefficientAt := by
  exact configuredCoefficientProof

/-- The front's equations and the sparse and bridge identities imply every row's result. -/
theorem configured_integerRecords : ConfiguredIntegerRecords := by
  exact configuredIntegerProof mulDivClassEquations_sound

/-- Correct rows yield passing records in the placement of the public census. -/
theorem configured_honestRecords : ConfiguredHonestRecords := by
  exact configuredHonestProof mulDivClassEquations_complete

end BinaryJoltQed.Piop.Integer
