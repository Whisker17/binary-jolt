import BinaryJoltQed.Cycle.Ecall
import BinaryJoltQed.Run.Extract

/-!
# Completeness: the honest witness of one step

`honestCycle_spec`: on a successful machine step that fetches an RV64I instruction
(`Instr.inM i = false`), `honestCycle` (`Run/Extract.lean`) returns the row of the fetched
instruction with base words and source parts that satisfy `HonestStep`. They
satisfy the obligations and the lane relation, their update `post` is the step's result, their
history fields are zero, and a non-store row with destination `x0` has increment zero. The
per-class witnesses come from `cycle_complete_honest`, `cycle_complete_shift_honest`,
`load_complete_honest` and `store_complete_honest`. On an M instruction `honestCycle` falls back
to `honestParts`, which lacks the integer-record fields; supplying them is open work.

`run_prefix` and `run_step` give the states and steps of a run's prefixes.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts stores)

variable {K : ℕ}

/-! ## Prefixes of a run -/

/-- Every prefix of a successful run succeeds. -/
theorem run_prefix (prog : Program) (w : Window K) (σ₀ σ : State K) {n : ℕ}
    (h : run prog w n σ₀ = some σ) {m : ℕ} (hm : m ≤ n) :
    ∃ σm, run prog w m σ₀ = some σm := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hm
  rw [run_add_cycles] at h
  cases hr : run prog w m σ₀ with
  | none => rw [hr] at h; exact absurd h (by simp)
  | some σm => exact ⟨σm, rfl⟩

/-- Consecutive prefixes of a run differ by one step. -/
theorem run_step (prog : Program) (w : Window K) (σ₀ σ σ' : State K) {m : ℕ}
    (h : run prog w m σ₀ = some σ) (h' : run prog w (m + 1) σ₀ = some σ') :
    step prog w σ = some σ' := by
  rw [run_add_cycles, h] at h'
  simpa [run] using h'

/-! ## The honest witness -/

/-- What the honest witness of a step from `σ` to `σ'` satisfies: the obligations, the lane
relation and `post σ … = σ'`, zero history fields as `Protocol.laneBase` has them, and
increment zero for a non-store row with destination `x0`, which keeps `RegVal[0]` at zero. -/
structure HonestStep (prog : Program) (w : Window K) (σ σ' : State K) (row : BytecodeRow)
    (base : BaseWords) (parts : SourceParts) : Prop where
  /-- The obligations hold. -/
  ob : Obligations prog w σ row base parts
  /-- The lane relation holds. -/
  rel : Lane.CycleRelation (laneWords w.lowestAddress row base parts)
  /-- The authenticated update is the step. -/
  post_eq : post σ row base parts ob.ramIndex = σ'
  /-- The history field `prevAddress` is zero. -/
  prevAddress : base.prevAddress = 0
  /-- The history field `prevFT2` is zero. -/
  prevFT2 : base.prevFT2 = 0
  /-- A non-store row writing `x0` has increment zero. -/
  inc_x0 : stores row = false → row.rd.setWidth 5 = 0 → parts.inc = 0

/-- `honestCycle` on an instruction other than a load or store: the shift witness when the
instruction has a shift route, and `honestBase` with `honestParts` otherwise. -/
theorem honestCycle_of_not_access (prog : Program) (w : Window K) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hi : i.isAccess = false) (hf : prog σ.pc = some i)
    (hs : step prog w σ = some σ') :
    honestCycle prog w hK σ =
      match shiftRoute i with
      | some (k, a, b, rd, imm) =>
        some (rowOf w.lowestAddress σ.pc i, shiftBase σ σ' a b rd hK,
          shiftParts (shiftBase σ σ' a b rd hK) (shiftPosition rd (k.amount (σ.read a ^^^ imm))))
      | none =>
        some (rowOf w.lowestAddress σ.pc i, honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK,
          honestParts w.lowestAddress i σ (rowOf w.lowestAddress σ.pc i)
            (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)) := by
  simp only [honestCycle, hf, hs]
  cases i with
  | load | store => cases hi
  | _ => rfl

/-- **The honest witness of one step.** On a successful step from `σ` that fetches an RV64I
instruction `i`, `honestCycle` returns the row of `i` with base words and source parts satisfying
`HonestStep`. An M instruction is excluded: `honestCycle` does not build its integer record.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
theorem honestCycle_spec (prog : Program) (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hf : prog σ.pc = some i) (hm : i.inM = false)
    (hs : step prog w σ = some σ') :
    ∃ base parts, honestCycle prog w hK σ = some (rowOf w.lowestAddress σ.pc i, base, parts) ∧
      HonestStep prog w σ σ' (rowOf w.lowestAddress σ.pc i) base parts := by
  obtain ⟨-, j, hj, hexec, -, hsucc⟩ := (step_eq_some_iff prog w σ σ').mp hs
  rw [hf, Option.some.injEq] at hj
  subst hj
  cases hacc : i.isAccess with
  | true =>
    cases i with
    | load op rd rs1 imm =>
      cases hl : w.locate (σ.read rs1 + sext imm) op.width with
      | none => simp [exec, hl] at hexec
      | some p =>
        obtain ⟨idx, off⟩ := p
        obtain ⟨hob, hrel, hpost⟩ := load_complete_honest prog w hRequiresAlignment σ σ' op rd rs1 imm hsucc hexec hl
        refine ⟨_, _, by simp [honestCycle, hf, hs, hl], hob, hrel, hpost, rfl, rfl, ?_⟩
        intro _ hrd
        rw [rowOf_load_rd] at hrd
        subst hrd
        simp [accessParts, accessBase]
    | store op rs2 rs1 imm =>
      cases hl : w.locate (σ.read rs1 + sext imm) op.width with
      | none => simp [exec, hl] at hexec
      | some p =>
        obtain ⟨idx, off⟩ := p
        obtain ⟨hob, hrel, hpost⟩ :=
          store_complete_honest prog w hRequiresAlignment σ σ' op rs2 rs1 imm hsucc hexec hl
        refine ⟨_, _, by simp [honestCycle, hf, hs, hl], hob, hrel, hpost, rfl, rfl, ?_⟩
        intro hst
        rw [rowOf_store_stores] at hst
        exact absurd hst (by simp)
    | _ => simp [Instr.isAccess] at hacc
  | false =>
    rw [honestCycle_of_not_access prog w hK σ σ' i hacc hf hs]
    cases hr : shiftRoute i with
    | some route =>
      obtain ⟨k, a, b, rd, imm⟩ := route
      obtain ⟨hob, hrel, hpost⟩ := cycle_complete_shift_honest prog w hK σ σ' i hr hf hs
      refine ⟨_, _, rfl, hob, hrel, hpost, rfl, rfl, ?_⟩
      intro _ hrd
      rw [rowOf_shiftRoute hr, sourceRow_rd] at hrd
      subst hrd
      simp [shiftParts, shiftBase]
    | none =>
      have hi : i.inS1 = true := by
        rcases Instr.inS1_or_inS2_or_isAccess i hm with h | h | h
        · exact h
        · obtain ⟨_, _, _, _, _, h'⟩ := shiftRoute_of_inS2 i h
          rw [hr] at h'
          exact absurd h' (by simp)
        · rw [hacc] at h
          exact absurd h (by simp)
      obtain ⟨hob, hrel, hpost⟩ := cycle_complete_honest prog w hK σ σ' i hi hf hs
      refine ⟨_, _, rfl, hob, hrel, hpost, rfl, rfl, ?_⟩
      intro _ hrd
      rw [honestParts_inc]
      simp [honestBase, hrd]

end BinaryJoltQed.Run
