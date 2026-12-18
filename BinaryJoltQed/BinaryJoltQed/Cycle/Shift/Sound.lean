import BinaryJoltQed.Cycle.Shift.Decode

/-!
# Soundness of one shift cycle

For a listed shift in an aligned program, `cycle_sound_shift` proves that `post` is the
machine's next state given the lane relation and the cycle obligations. The result covers
all twelve shifts (`Instr.inS2`). The decoded shift equations of
`Cycle/Shift/Decode.lean` fix the position, the written word and the successor, and
`exec_shiftRoute` shows that the machine computes the same values.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-- Under the obligations, the decoded relation of a shift row says that the machine executes
the shift and lands in the post-state of a row that does not store. -/
theorem exec_of_decoded_shift (prog : Program) (w : Window K) (σ : State K) (i : Instr)
    {k : ShiftKind} {a b rd : Reg} {imm : Word} (hr : shiftRoute i = some (k, a, b, rd, imm))
    (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (hd : DecodedRelation w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) :
    exec w i σ =
      some { σ.write ((rowOf w.lowestAddress σ.pc i).rd.setWidth 5) base.rdWriteValue with
        pc := base.nextPc } := by
  have h1 := hob.rs1
  have h2 := hob.rs2
  have hp := hob.pos
  rw [exec_shiftRoute hr]
  rw [rowOf_shiftRoute hr] at hd h1 h2 ⊢
  simp only [sourceRow_rs1, sourceRow_rs2, sourceRow_rd] at h1 h2 ⊢
  by_cases hz : rd = 0
  · subst hz
    obtain ⟨-, hn⟩ := (decoded_noop_iff _ _ _ _ (sourceRow_shift_zero _ _ _ _ _)).mp hd
    simp only [sourceRow_fallThroughPc] at hn
    simp [State.next, hn]
  · obtain ⟨hc, hw, hn⟩ :=
      (decoded_shift_iff _ _ _ _ k (sourceRow_shift_variant _ _ _ _ _ _ hz) hp).mp hd
    simp only [sourceRow_fallThroughPc, sourceRow_imm] at hc hn
    rw [hw, hc, h1, h2, hn]
    rfl

/-- Every authenticated lane cycle of a shift instruction (`Instr.inS2`) is one machine step:
the step from `σ` exists and equals the update `post` that the obligations authenticate. -/
theorem cycle_sound_shift (prog : Program) (hprog : prog.Aligned) (w : Window K) (σ : State K)
    (i : Instr) (hi : i.inS2 = true) (hfetch : prog σ.pc = some i)
    (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (hrel : Lane.CycleRelation
      (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts)) :
    step prog w σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex) := by
  obtain ⟨k, a, b, rd, imm, hr⟩ := shiftRoute_of_inS2 i hi
  have hst : stores (rowOf w.lowestAddress σ.pc i) = false := by
    rw [rowOf_shiftRoute hr]; exact stores_shift _ _ _ _ _ _
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hob.succ
  have he := exec_of_decoded_shift prog w σ i hr base parts hob
    ((laneWords_relation _ _ _ _ hob.pos).mp hrel)
  rw [post_of_not_stores _ _ _ _ _ hst]
  exact (step_eq_some_iff prog w σ _).mpr
    ⟨(hprog _ i hfetch).1, i, hfetch, he, (hprog _ j hj).1, hob.succ⟩

end BinaryJoltQed.Rv64i
