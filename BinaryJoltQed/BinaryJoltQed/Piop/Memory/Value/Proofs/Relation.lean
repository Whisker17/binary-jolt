import BinaryJoltQed.Piop.Memory.Value.Statements

/-!
# Proofs relating the value evaluation to the machine tables

## Main definitions

This file defines nothing.

## Main statements

* `inputLanguage_iff_valueClaims`: proof of `InputLanguageIffValueClaims`.
* `inputLanguage_iff_portValueClaims`: proof of `InputLanguageIffPortValueClaims`.
-/

namespace BinaryJoltQed.Piop.Memory.Value

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open EvalContext (mleAt)

section Extensions

variable {F : Type} [Field F] {n : ℕ} (point : Fin n → F)

/-- Extending a sum of two tables adds their extensions. -/
private theorem mleAt_add (f g : Fin (2 ^ n) → F) :
    mleAt point (fun k => f k + g k) = mleAt point f + mleAt point g := by
  simp only [mleAt, mul_add, Finset.sum_add_distrib]

/-- Extension commutes with summing a finite family of tables. -/
private theorem mleAt_sum {ι : Type} [Fintype ι] (f : ι → Fin (2 ^ n) → F) :
    mleAt point (fun k => ∑ i, f i k) = ∑ i, mleAt point (f i) := by
  simp only [mleAt, Finset.mul_sum]
  exact Finset.sum_comm

/-- A left factor independent of the index passes through extension. -/
private theorem mleAt_const_mul (c : F) (f : Fin (2 ^ n) → F) :
    mleAt point (fun k => c * f k) = c * mleAt point f := by
  simp only [mleAt, Finset.mul_sum, mul_left_comm]

/-- A right factor independent of the index passes through extension. -/
private theorem mleAt_mul_const (f : Fin (2 ^ n) → F) (c : F) :
    mleAt point (fun k => f k * c) = mleAt point f * c := by
  simp only [mleAt, Finset.sum_mul, mul_assoc]

variable [CharP F 2]

/-- Extending a constant table preserves its value. -/
private theorem mleAt_const (c : F) : mleAt point (fun _ => c) = c := by
  simpa only [mul_one, Exec.mleAt_one] using mleAt_const_mul point c (fun _ => 1)

/-- The low-first integer indexing of a Boolean table gives ArkLib's multilinear extension. -/
private theorem extension_eq_eval_MLE (table : BooleanTable F) (x : Fin table.arity → F) :
    Exec.BooleanTable.extension table x = MvPolynomial.eval x (MvPolynomial.MLE table.eval) := by
  rw [Exec.BooleanTable.extension, mleAt, MvPolynomial.MLE_eval, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Equiv.symm_apply_apply, ← eq_eq_eqTilde]
  congr 1
  unfold Protocol.eq
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [Exec.bits_finFunctionFinEquiv, add_right_comm]

/-- Extending the strict-prefix indicator in its upper endpoint gives the cycle weight. -/
private theorem mleAt_before (earlier : Fin (2 ^ n)) :
    mleAt point (fun cycle => if earlier < cycle then 1 else 0) =
      Protocol.lt (bits earlier) point := by
  let indicator := fun a b : Fin (2 ^ n) => if a < b then (1 : F) else 0
  have hSplit := (extension_eq_eval_MLE (BooleanTable.ofTwo n n indicator)
    (Fin.append (bits earlier) point)).symm.trans
      (Exec.BooleanTable.extension_ofTwo indicator (bits earlier) point)
  rw [lt_eq_MLE]
  refine Eq.trans ?_ hSplit.symm
  simp only [mleAt, eq_bits, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true, indicator]

end Extensions

variable (config : ValueConfig) (input : ValueInput config) (witness : config.Oracle.Data)

/-- The register history opens as the sum of writes weighted by the strict prefix. -/
private theorem register_opening :
    (mleAt input.aReg fun register => mleAt input.p fun bit => mleAt input.r₄ fun cycle =>
      Tables.regVal config.widths (config.trace witness) config.pub register bit cycle) =
    ∑ cycle, beforeTable input.r₄ cycle * writeAddressTable config witness input.aRam cycle *
      (1 + storeTable config witness cycle) * incrementTable config witness input.p cycle := by
  simp only [Tables.regVal, mleAt_sum, mleAt_mul_const, mleAt_const_mul, mleAt_before]
  rfl

/-- Protection uses the store at the current cycle, so it takes the equality weight. -/
private theorem protection_opening :
    (mleAt input.aRam fun word => mleAt input.p fun bit => mleAt input.r₄ fun cycle =>
      input.γp * Tables.protectedMask config.protectedWords word *
        Tables.store config.widths (config.trace witness) config.pub cycle *
        Tables.incTable (config.trace witness) bit cycle) =
    ∑ cycle, protectionWeightAt config input.γp input.aRam * equalityTable input.r₄ cycle *
      storeTable config witness cycle * incrementTable config witness input.p cycle := by
  change (mleAt input.aRam fun word => mleAt input.p fun bit =>
    ∑ cycle, equalityTable input.r₄ cycle *
      (input.γp * Tables.protectedMask config.protectedWords word * storeTable config witness cycle *
        Tables.incTable (config.trace witness) bit cycle)) = _
  simp only [mleAt_sum, mleAt_const_mul, mleAt_mul_const, protectionWeightAt, incrementTable]
  exact Finset.sum_congr rfl fun _ _ => by ac_rfl

/-- Extending the initial RAM bits at the bit point lifts each public word. -/
private theorem initial_opening :
    (mleAt input.aRam fun word => mleAt input.p fun bit =>
      Tables.initialRam config.widths config.pub word bit) =
      initialMemoryAt config input.aRam input.p := by
  exact congrArg (mleAt input.aRam) (funext fun word =>
    mleAt_wordBit (config.pub.initialRam word) input.p)

/-- The protected RAM opening includes earlier native and port writes and the current protection. -/
private theorem ramValue_iff_opening :
    RamValueIdentity config input witness ↔
      input.ramVal = mleAt input.aRam fun word => mleAt input.p fun bit =>
        mleAt input.r₄ fun cycle => portRamValTable config input.γp witness word bit cycle := by
  rw [RamValueIdentity, CharTwo.add_eq_iff_eq_add]
  refine iff_of_eq (congrArg (input.ramVal = ·) ?_)
  simp only [portRamValTable, Tables.protectedRamVal, Tables.ramVal, mleAt_add, mleAt_const]
  rw [initial_opening, protection_opening]
  simp only [mleAt_sum, mleAt_before, mleAt_mul_const, mleAt_const_mul, mul_add,
    Finset.sum_add_distrib, ← mul_assoc]
  rw [add_comm _ (initialMemoryAt ..), ← add_assoc, ← add_assoc, add_right_comm]
  rfl

/-- The final opening includes every native and port write, each with weight one. -/
private theorem ramFinal_iff_opening :
    RamFinalIdentity config input witness ↔
      input.ramFinal = mleAt input.aRam fun word => mleAt input.p fun bit =>
        portRamFinalTable config witness word bit := by
  rw [RamFinalIdentity, CharTwo.add_eq_iff_eq_add]
  refine iff_of_eq (congrArg (input.ramFinal = ·) ?_)
  simp only [portRamFinalTable, Tables.ramFinal, mleAt_add, mleAt_sum,
    mleAt_mul_const, mleAt_const_mul, initial_opening, Finset.sum_add_distrib]
  rw [add_comm _ (initialMemoryAt ..), ← add_assoc]
  rfl

/-- On every configuration, the input language of the value evaluation says that the three input
claims are the true openings of the register value table and of the RAM tables with the port
writes added. -/
theorem inputLanguage_iff_portValueClaims : InputLanguageIffPortValueClaims := by
  intro config input witness
  rw [register_opening, ← ramValue_iff_opening, ← ramFinal_iff_opening]
  exact Iff.rfl

/-- On the RV64I configuration, the input language of the value evaluation says that the three
input claims are the true openings of the register value, protected RAM value and final RAM
tables. -/
theorem inputLanguage_iff_valueClaims : InputLanguageIffValueClaims := by
  intro admitted input witness
  simpa only [portRamValTable, portRamFinalTable, ValueConfig.native, Finset.univ_eq_empty,
    Finset.sum_empty, mul_zero, Finset.sum_const_zero, add_zero] using
    inputLanguage_iff_portValueClaims (ValueConfig.native admitted) input witness

end BinaryJoltQed.Piop.Memory.Value
