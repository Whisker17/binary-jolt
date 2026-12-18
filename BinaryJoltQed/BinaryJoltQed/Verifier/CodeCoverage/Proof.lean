import BinaryJoltQed.Verifier.CodeCoverage.Ranges

/-!
`admitCoversCode` proves that the admitted mask protects the word holding each byte of
each valid instruction. The word index bounds put the byte inside the clipping window.
-/

namespace BinaryJoltQed.Verifier

open Protocol

/-- The extent scan ends strictly above any valid index in the scanned prefix. -/
private theorem valid_before_extent (rows : BytecodeRows) (k : ℕ)
    (hk : k < rows.flags.size) (hv : (rows.flags.getD k 0).toBitVec.getLsbD 2 = true) :
    k < rows.extent := by
  unfold BytecodeRows.extent
  generalize rows.flags.size = n at hk ⊢
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    split
    · exact hk
    · have hne : k ≠ n := by rintro rfl; contradiction
      exact ih (by omega)

/-- Every word containing a code byte in the window is in the clipped code interval.
Rounding the upper endpoint up includes the last partial word. -/
private theorem code_interval {n : ℕ} (m : Transcript.MemoryLayout) (pc extent : ℕ)
    (ws : List (ℕ × ℕ)) (hp : protectedWordsOf m pc extent (2 ^ n) = .ok ws)
    (k : Fin (2 ^ n)) (a : ℕ) (hlo : pc ≤ a) (hhi : a < pc + 4 * extent)
    (hword : m.lowestAddress + 8 * k.val ≤ a ∧ a < m.lowestAddress + 8 * k.val + 8) :
    ProtectedWord ws k := by
  unfold protectedWordsOf at hp
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at hp
  split at hp
  · cases hp
  split at hp
  · cases hp
  split at hp
  · cases hp
  cases hp
  apply protected_merge
  · intro r hr
    obtain ⟨x, _, hx⟩ := List.mem_filterMap.mp hr
    split at hx
    · cases hx
      simp only
      omega
    · cases hx
  · let s := max pc m.lowestAddress
    let e := min (pc + 4 * extent) (m.lowestAddress + 8 * 2 ^ n)
    have hs : s ≤ a := by dsimp [s]; omega
    have he : a < e := by dsimp [e]; omega
    refine ⟨((s - m.lowestAddress) / 8, (e - m.lowestAddress + 7) / 8), ?_, ?_⟩
    · exact List.mem_filterMap.mpr ⟨(pc, pc + 4 * extent), List.mem_cons_self,
        ite_eq_left (hs.trans_lt he)⟩
    · simp only
      omega

/-- The memory check equates the program and layout origins used to index RAM. -/
private theorem memory_origin (s : Statement) (n : ℕ) (h : checkMemoryBounds s n = .ok ()) :
    s.program.lowestAddress.toNat = s.memoryLayout.lowestAddress := by
  by_contra hne
  unfold checkMemoryBounds at h
  cases hc : s.memoryLayout.canonical <;>
    simp [hc, Except.mapError, bind, Except.bind, hne, throw, throwThe, MonadExceptOf.throw] at h
  split at h <;> cases h

/-- A successful admission used the memory bounds check on the returned statement. -/
private theorem checked_origin (s : Statement) (h : Decode.Header) (adm : Admitted)
    (ha : admitChecks s h = .ok adm) :
    adm.lowestAddress.toNat = adm.statement.memoryLayout.lowestAddress := by
  obtain ⟨_, rfl, memory⟩ := admitChecks_fields ha
  exact memory_origin adm.statement _ memory

/-- Admission protects the word holding each byte of a valid row. The extent bounds
the row index, and the PC range check rules out wraparound. -/
theorem admitCoversCode : AdmitCoversCode := by
  intro s h adm ha k b word hv hb hw
  change (admitChecks s h).mapError VerifierError.admission = .ok adm at ha
  have hok : admitChecks s h = .ok adm := by
    cases he : admitChecks s h <;> rw [he] at ha <;> cases ha
    rfl
  have ho := checked_origin s h adm hok
  have size : adm.program.rows.flags.size = 2 ^ adm.logKBytecode := by
    rw [Admitted.logKBytecode, adm.bytecode]
    exact adm.program.sized.2.2.2.2.2.2.2.2.2
  have he := valid_before_extent adm.program.rows k.val (by rw [size]; exact k.isLt) hv
  have hfit := adm.pcRange.fits
  have heq : (adm.pub.pc k).toNat = adm.program.pcBase.toNat + 4 * k.val := by
    rw [Tables.PublicRows.pc, BitVec.toNat_add, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    rfl
  refine code_interval _ _ _ _ adm.protectedOf word ((adm.pub.pc k).toNat + b) ?_ ?_ ?_
  · change adm.program.pcBase.toNat ≤ _
    omega
  · change _ < adm.program.pcBase.toNat + 4 * adm.program.rows.extent
    omega
  · rw [← ho]
    exact hw

end BinaryJoltQed.Verifier
