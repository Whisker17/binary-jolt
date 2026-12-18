import BinaryJoltQed.Ext.Bigint.Proofs.Arithmetic
import BinaryJoltQed.Ext.Bigint.Proofs.Decode

/-!
# The Xbigint step

`step_mulmod_isSome_iff` and `step_invmod_isSome_iff` say when an instruction has a step. The
other theorems describe the memory after the step. The output port contains the result as a
canonical integer, and no other word changes.
-/

namespace BinaryJoltQed.Ext.Bigint

open Rv64i (Reg Word)

variable {c : Call} {m : Modulus} {regs : Reg → Word} {mem mem' : Mem}

/-- A step needs addressable ports and a result, and it writes the words of the result. -/
theorem step_eq_some_iff :
    step c regs mem = some mem' ↔ (∀ p ∈ c.ports, p.Addressable regs) ∧
      ∃ n, c.result regs mem = some n ∧
        mem' = writeWords mem (regs c.outputBase) (ofNat n) := by
  unfold step
  split <;> simp_all [eq_comm]

/-- `MULMOD` has a step exactly when every port is `Port.Addressable`. -/
theorem step_mulmod_isSome_iff :
    (step (.mulmod m) regs mem).isSome ↔ ∀ p ∈ (Call.mulmod m).ports, p.Addressable regs := by
  simp [Option.isSome_iff_exists, step_eq_some_iff, Call.result]

/-- `INVMOD` has a step exactly when every port is `Port.Addressable` and the residue of the
operand is a unit. -/
theorem step_invmod_isSome_iff :
    (step (.invmod m) regs mem).isSome ↔ (∀ p ∈ (Call.invmod m).ports, p.Addressable regs) ∧
      IsUnit (operand regs mem 10 : ZMod m.value) := by
  have h := invmod_eq_none_iff_not_isUnit (p := m.value) (b := operand regs mem 10)
  rw [← not_iff_not, not_not, ← ne_eq, Option.ne_none_iff_exists'] at h
  rw [← h]
  simp [Option.isSome_iff_exists, step_eq_some_iff, Call.result, operand]

/-- Every result is canonical, which means that it is below the modulus. -/
theorem result_lt {n : ℕ} (h : c.result regs mem = some n) :
    n < c.modulus.value := by
  cases c with
  | mulmod m =>
    cases h
    exact mulmod_lt (Nat.lt_trans Nat.zero_lt_one m.value_bounds.1)
  | invmod m => exact ((invmod_eq_some_iff m.value_bounds.1).mp h).1

/-- A step changes no word outside the port that the instruction writes. -/
theorem step_frame (h : step c regs mem = some mem') {address : Word}
    (hp : ∀ p ∈ c.ports, p.direction.writes → ¬ p.Covers regs address) :
    mem' address = mem address := by
  obtain ⟨-, n, -, rfl⟩ := step_eq_some_iff.mp h
  cases c <;> simp only [Call.ports, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq, Direction.writes, Port.Covers, not_exists, not_and, Bool.false_eq_true,
      false_implies, true_implies, true_and] at hp <;>
    exact writeWords_of_ne _ _ _ hp

/-- The words that a step leaves in the output port represent the result. -/
theorem operand_outputBase (h : step c regs mem = some mem') :
    c.result regs mem = some (operand regs mem' c.outputBase) := by
  obtain ⟨-, n, hn, rfl⟩ := step_eq_some_iff.mp h
  have hlt : n < 2 ^ 256 := by
    have := result_lt hn
    cases c <;> exact this.trans (Modulus.value_bounds _).2
  have hw : readWords (writeWords mem (regs c.outputBase) (ofNat n)) (regs c.outputBase) 4 =
      ofNat n := by
    ext1 i hi
    rw [getElem_readWords, writeWords_wordAddress _ _ _ (by decide) hi]
  rw [hn, operand, hw, toNat_ofNat hlt]

/-- After `MULMOD`, the integer at `x12` is the canonical product of the old operands. -/
theorem step_mulmod (h : step (.mulmod m) regs mem = some mem') :
    operand regs mem' 12 = operand regs mem 10 * operand regs mem 11 % m.value :=
  (Option.some.inj (operand_outputBase h)).symm

/-- After `INVMOD`, the integer at `x11` is below the modulus, and its product with the old operand
is 1 modulo `m`. -/
theorem step_invmod (h : step (.invmod m) regs mem = some mem') :
    operand regs mem' 11 < m.value ∧
      operand regs mem' 11 * operand regs mem 10 ≡ 1 [MOD m.value] :=
  (invmod_eq_some_iff m.value_bounds.1).mp (operand_outputBase h)

/-- The result depends only on the words of the ports that the instruction reads. -/
theorem result_congr
    (h : ∀ p ∈ c.ports, p.direction.reads → ∀ a, p.Covers regs a → mem a = mem' a) :
    c.result regs mem = c.result regs mem' := by
  cases c <;> simp only [Call.ports, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq, Direction.reads, Port.Covers, Bool.false_eq_true, false_implies, true_implies,
      and_true, forall_exists_index, and_imp] at h
  case mulmod =>
    simp only [Call.result, operand, readWords_congr fun i hi => h.1 _ i hi rfl,
      readWords_congr fun i hi => h.2 _ i hi rfl]
  case invmod => simp only [Call.result, operand, readWords_congr fun i hi => h _ i hi rfl]

end BinaryJoltQed.Ext.Bigint
