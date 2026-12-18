import BinaryJoltQed.Cycle.Shift.Decode

/-!
# Completeness of one shift cycle

For a nonempty RAM window, `cycle_complete_shift` constructs an honest witness for every
successful step of one of the twelve shift instructions (`Instr.inS2`). The witness satisfies
the obligations and the lane relation, and `post` is the machine's next state.
The honest position uses the low six bits of the amount operand for a doubleword shift
and the low five bits for a word shift. A shift whose destination is
`x0` is the exception: its row is a `NOOP`, and the position stays 0, as in Rust's witness
(`shiftPosition`).
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-- The honest base words of a shift cycle from `σ` to `σ'`: the routed register reads of `σ`,
the destination value of `σ'`, RAM word 0 as the unused RAM read, and the successor PC of
`σ'`. -/
def shiftBase (σ σ' : State K) (a b rd : Reg) (hK : 0 < K) : BaseWords :=
  { rs1Value := σ.read a, rs2Value := σ.read b, rdPreValue := σ.read rd
    rdWriteValue := σ'.read rd, ramReadValue := σ.ram ⟨0, hK⟩
    nextPc := σ'.pc, prevAddress := 0, prevFT2 := 0 }

/-- The honest source parts of a shift cycle: the increment that turns the old destination
value into the new one, RAM index 0, the shift amount `n` as the position byte, and cleared
comparison and jump flags. -/
def shiftParts (base : BaseWords) (n : Nat) : SourceParts :=
  { inc := base.rdPreValue ^^^ base.rdWriteValue, ramIndex := 0, pos := BitVec.ofNat 8 n
    keysDiffer := false, shouldBranch := false, jalrLowBit := false }

/-- The honest position of a shift cycle with destination `rd` and shift amount `n`. It is the
shift amount, except that a shift to `x0` keeps position 0. `BytecodeRow::from_source` lowers
such a row to `NOOP` (`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`, through
`Variant::with_rd_x0`, `crates/binary-jolt-arith/src/variant.rs::with_rd_x0`). The cycle witness
starts from position 0 (`crates/binary-jolt-arith/src/cycle.rs::sheet_row_with_parts`), writes it
only for a memory access, a shift (the masked amount) or a comparison
(`cycle.rs::sheet_row_with_parts`), and so leaves it at 0 for `NOOP`, whose line has no rails,
shift, access or branch (`crates/binary-jolt-arith/src/decode.rs::NOOP`). -/
def shiftPosition (rd : Reg) (n : Nat) : Nat := if rd = 0 then 0 else n

/-- The honest position is below 64 when the shift amount is. -/
theorem shiftPosition_lt (rd : Reg) {n : Nat} (hn : n < 64) : shiftPosition rd n < 64 := by
  unfold shiftPosition
  split <;> omega

/-- The position byte holds every shift amount below 64. -/
theorem shiftParts_pos (base : BaseWords) {n : Nat} (hn : n < 64) :
    (shiftParts base n).pos.toNat = n := by
  simp only [shiftParts, BitVec.toNat_ofNat]
  omega

/-- A register read after `State.next` sees the register write. -/
theorem read_next (σ : State K) (rd r : Reg) (v : Word) :
    (σ.next rd v).read r = (σ.write rd v).read r := rfl

/-- The honest witness of a machine step of a shift instruction with route
`shiftRoute i = some (k, a, b, rd, imm)`: `shiftBase` and `shiftParts` at position
`shiftPosition rd n`, for the shift amount `n`, satisfy the obligations and the lane relation,
and their update `post` is the step's result. `cycle_complete_shift` forgets the witness. -/
theorem cycle_complete_shift_honest (prog : Program) (w : Window K) (hK : 0 < K)
    (σ σ' : State K) (i : Instr) {k : ShiftKind} {a b rd : Reg} {imm : Word}
    (hr : shiftRoute i = some (k, a, b, rd, imm)) (hfetch : prog σ.pc = some i)
    (hstep : step prog w σ = some σ') :
    ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) (shiftBase σ σ' a b rd hK)
        (shiftParts (shiftBase σ σ' a b rd hK) (shiftPosition rd (k.amount (σ.read a ^^^ imm)))),
      Lane.CycleRelation
        (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) (shiftBase σ σ' a b rd hK)
          (shiftParts (shiftBase σ σ' a b rd hK)
            (shiftPosition rd (k.amount (σ.read a ^^^ imm))))) ∧
      post σ (rowOf w.lowestAddress σ.pc i) (shiftBase σ σ' a b rd hK)
        (shiftParts (shiftBase σ σ' a b rd hK) (shiftPosition rd (k.amount (σ.read a ^^^ imm))))
        hob.ramIndex = σ' := by
  obtain ⟨_, j, hj, he, _, hsucc⟩ := (step_eq_some_iff prog w σ σ').mp hstep
  have hji : j = i := Option.some.inj (hj.symm.trans hfetch)
  subst j
  rw [exec_shiftRoute hr, Option.some.injEq] at he
  subst he
  rw [rowOf_shiftRoute hr]
  have hlt := k.amount_lt_64 (σ.read a ^^^ imm)
  set n := k.amount (σ.read a ^^^ imm) with hn
  set τ := σ.next rd (k.eval (σ.read b) n)
  set base := shiftBase σ τ a b rd hK
  set p := shiftPosition rd n
  have hplt : p < 64 := shiftPosition_lt rd hlt
  set parts := shiftParts base p
  have hpos : parts.pos.toNat = p := shiftParts_pos base hplt
  have hst := stores_shift σ.pc imm k a b rd
  have hob : Obligations prog w σ (sourceRow σ.pc imm k.variant a b rd) base parts :=
    { rs1 := by simp [base, shiftBase]
      rs2 := by simp [base, shiftBase]
      rdPre := by simp [base, shiftBase]
      rdWrite := by simp [base, parts, shiftParts, hst]
      ramIndex := by simpa [parts, shiftParts] using hK
      ramRead := rfl
      succ := hsucc
      pos := hpos ▸ hplt }
  refine ⟨hob, ?_, ?_⟩
  · rw [laneWords_relation _ _ _ _ hob.pos]
    by_cases hz : rd = 0
    · subst hz
      rw [decoded_noop_iff _ _ _ _ (sourceRow_shift_zero _ _ _ _ _)]
      simp [base, shiftBase, τ, State.next]
    · rw [decoded_shift_iff _ _ _ _ k (sourceRow_shift_variant _ _ _ _ _ _ hz) hob.pos]
      have hpn : p = n := by simp only [p, shiftPosition, hz, ↓reduceIte]
      refine ⟨by rw [hpos, hpn]; rfl, ?_, rfl⟩
      have hz' : rd ≠ 0#5 := hz
      simp [base, shiftBase, τ, read_next, read_write, hz', hpos, hpn]
  · rw [post_of_not_stores _ _ _ _ _ hst]
    simp only [sourceRow_rd]
    by_cases hz : rd = 0
    · subst hz
      simp [base, shiftBase, τ, State.next]
    · simp only [base, shiftBase, τ, read_next, read_write, hz, ↓reduceIte]
      rfl

/-- Every machine step of a shift instruction (`Instr.inS2`) is the authenticated update of
some lane cycle: some base words and source parts satisfy the obligations and the lane
relation, and `post` sends `σ` to the next state `σ'`. -/
theorem cycle_complete_shift (prog : Program) (w : Window K) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hi : i.inS2 = true) (hfetch : prog σ.pc = some i)
    (hstep : step prog w σ = some σ') :
    ∃ base parts, ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts,
      Lane.CycleRelation (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) ∧
      post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex = σ' := by
  obtain ⟨k, a, b, rd, imm, hr⟩ := shiftRoute_of_inS2 i hi
  exact ⟨_, _, cycle_complete_shift_honest prog w hK σ σ' i hr hfetch hstep⟩

end BinaryJoltQed.Rv64i
