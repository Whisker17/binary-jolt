import BinaryJoltQed.Ext.Keccak.Defs

/-!
# The Xkeccak step

`step_isSome_iff` says when an instruction has a step. The other theorems describe the memory
after the step. `KECCAKF` and `KECCAKF_XOR` write all 25 lanes of the permuted state. The two hash
instructions write only the first four lanes. No word outside the output port changes. The result
depends only on the words of the ports that the instruction reads.
-/

namespace BinaryJoltQed.Ext.Keccak

open Rv64i (Reg Word)

variable {c : Call} {regs : Reg → Word} {mem mem' : Mem}

/-- An instruction has a step exactly when every port is `Port.Addressable`. -/
theorem step_isSome_iff : (step c regs mem).isSome ↔ ∀ p ∈ c.ports, p.Addressable regs := by
  unfold step
  split <;> simp_all

/-- The memory after a step is the old memory with the permuted input written to the output
port. -/
theorem step_eq_some (h : step c regs mem = some mem') :
    mem' = c.writeOutput regs mem (permute (c.input regs mem)) := by
  unfold step at h
  split at h
  · exact (Option.some.inj h).symm
  · cases h

/-- A step changes no word outside the ports that the instruction writes. -/
theorem step_frame (h : step c regs mem = some mem') {address : Word}
    (hp : ∀ p ∈ c.ports, p.direction.writes → ¬ p.Covers regs address) :
    mem' address = mem address := by
  rw [step_eq_some h]
  cases c <;> simp only [Call.ports, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq, Direction.writes, Port.Covers, not_exists, not_and, Bool.false_eq_true,
      false_implies, true_implies, true_and, and_true] at hp <;>
    exact writeWords_of_ne _ _ _ fun i hi => hp i (by simpa using hi)

/-- After the step, word `i` of a port that the instruction writes is lane `firstSlot + i` of the
permuted input. -/
theorem step_output (h : step c regs mem = some mem') {p : Port} (hp : p ∈ c.ports)
    (hw : p.direction.writes) {i : Nat} (hi : i < p.words) :
    some (mem' (wordAddress (regs p.base) i)) =
      (permute (c.input regs mem))[p.firstSlot + i]? := by
  rw [step_eq_some h]
  generalize permute (c.input regs mem) = out
  cases c <;> simp only [Call.ports, List.mem_cons, List.not_mem_nil, or_false] at hp
  case keccakF =>
    subst hp
    simp only [Call.writeOutput]
    rw [writeWords_wordAddress _ _ _ (by decide) hi]
    simp_all
  case keccakFXor =>
    rcases hp with rfl | rfl
    · simp only [Call.writeOutput]
      rw [writeWords_wordAddress _ _ _ (by decide) hi]
      simp_all
    · cases hw
  all_goals
    rcases hp with rfl | rfl | rfl
    · cases hw
    · cases hw
    · simp only [Call.writeOutput]
      rw [writeWords_wordAddress _ _ _ (by decide) hi]
      have : i < 25 := Nat.lt_trans hi (by decide)
      simp [this]

/-- Lane `slot` of the input is the constant of the instruction plus the matching word of every port
that the instruction reads. Rust computes the input in this way in
`crates/binary-jolt-arith/src/records.rs::KeccakRecord::input`. -/
theorem input_eq_ports {slot : Nat} (hs : slot < 25) :
    (c.input regs mem)[slot] = (c.ports.filter (·.direction.reads)).foldl
      (fun sum p =>
        if p.firstSlot ≤ slot ∧ slot < p.firstSlot + p.words then
          sum ^^^ mem (wordAddress (regs p.base) (slot - p.firstSlot))
        else sum)
      (c.initConstant slot) := by
  cases c
  case keccakF => simp [Call.ports, Call.input, Call.initConstant, Direction.reads, hs]
  case keccakFXor =>
    simp only [Call.ports, Call.input, Call.initConstant, Direction.reads, List.filter, List.foldl]
    by_cases h : slot < 17 <;> simp [h, hs]
  all_goals
    simp only [Call.ports, Call.input, Direction.reads, List.filter, List.foldl]
    by_cases h : slot < 4
    · have h8 : ¬ 4 ≤ slot := by omega
      have hc : slot ≠ 8 ∧ slot ≠ 16 := by omega
      simp [h, h8, Call.initConstant, hc]
    · by_cases h8 : slot < 8
      · have hc : slot ≠ 8 ∧ slot ≠ 16 := by omega
        have h4 : 4 ≤ slot := by omega
        simp [h, h8, h4, Call.initConstant, hc]
      · simp [h, h8]

/-- The input depends only on the words of the ports that the instruction reads. -/
theorem input_congr
    (h : ∀ p ∈ c.ports, p.direction.reads → ∀ a, p.Covers regs a → mem a = mem' a) :
    c.input regs mem = c.input regs mem' := by
  cases c <;> simp only [Call.ports, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq, Direction.reads, Port.Covers, Bool.false_eq_true, false_implies, true_implies,
      and_true, forall_exists_index, and_imp] at h
  case keccakF => exact readWords_congr fun i hi => h _ i hi rfl
  case keccakFXor =>
    simp only [Call.input, readWords_congr fun i hi => h.1 _ i hi rfl,
      readWords_congr fun i hi => h.2 _ i hi rfl]
  all_goals
    simp only [Call.input, readWords_congr fun i hi => h.1 _ i hi rfl,
      readWords_congr fun i hi => h.2 _ i hi rfl]

end BinaryJoltQed.Ext.Keccak
