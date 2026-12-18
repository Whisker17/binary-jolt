import BinaryJoltQed.Run.Complete.History

/-!
# Completeness: the constraint entries on the honest table

Every entry of `Protocol.ConstraintEquations` other than `RoutedWitnessMatches` holds on the honest
table of a run that satisfies `HonestPremises`. `honestComplete_of_routes` assembles them into
`HonestComplete`, taking `RoutedWitnessMatches` as a hypothesis.

* The entries that hold for every table: `PcSuccessor`, `InitialMemory` and
  `ColumnClaimsCorrect` (by the definition of `columnRow`).
* The entry that holds because every entry is a 0/1 embedding: `BitsBoolean`.
* The entries of the committed row at one cycle (`CycleFacts`): `ChunksOneHot`,
  `PositionSelected`, `BytecodeRowSelected`, `RamWordSelected` and `RegisterReads`.
* The entries of the run: `LaneRowsHold`, from the lane relation of the honest witness and
  `laneBase_honest`; `RegisterWrite` and `RamAccess`, from the histories of `History.lean`;
  `OutputsAgree`, `EntryPc` and `FinalRowHalts`, from the premises on the first and last state.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts stores)
open BinaryJoltQed.Protocol (StoresRow)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-! ## The final row -/

/-- When the PC range fits, the checked final row is the row whose PC is the final PC. -/
theorem finalRow_of_pc {a b : ℕ} {pub : PublicRows a b} (hpc : pub.PcRangeFits) {k : Fin (2 ^ b)}
    (hk : pub.pc k = pub.final) : pub.finalRow = some k := by
  have h₁ := hpc.aligned
  have h₂ := hpc.fits
  have hkl := k.isLt
  have h₃ : 4 * k.val < 2 ^ 64 := by omega
  have h₄ : pub.pcBase.toNat + 4 * k.val < 2 ^ 64 := by omega
  have hf : pub.final.toNat = pub.pcBase.toNat + 4 * k.val := by
    rw [← hk]
    simp only [PublicRows.pc, BitVec.toNat_add, BitVec.toNat_ofNat, Nat.mod_eq_of_lt h₃,
      Nat.mod_eq_of_lt h₄]
  have hc : pub.final.toNat % 4 = 0 ∧ pub.pcBase.toNat ≤ pub.final.toNat ∧
      (pub.final.toNat - pub.pcBase.toNat) / 4 < 2 ^ b := by
    refine ⟨by omega, by omega, by omega⟩
  unfold PublicRows.finalRow
  simp only [hc, and_self, ↓reduceDIte, Option.some.injEq]
  apply Fin.ext
  simp only
  omega

section Entries

variable {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {σf : State (2 ^ logKRam widths)}
  (F : Type*) [Field F] [CharP F 2]

namespace CycleFacts

variable {n : ℕ} {hn : n < 2 ^ logT} {σ σ' : State (2 ^ logKRam widths)} {i : Instr}
  {k : Fin (2 ^ logKBytecode widths)} {base : BaseWords} {parts : SourceParts}

/-- `laneRow` reads the row of the fetched instruction from the honest table at `n`. -/
theorem laneRow_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    Protocol.laneRow (honestTableOf widths pub prog w logT) widths pub ⟨n, hn⟩ =
      rowOf w.lowestAddress σ.pc i :=
  laneRow_of_row hP hn h.row h.pc h.storesRow

/-- `laneParts` reads the witness's source parts from the honest table at `n`. -/
theorem laneParts_eq (hP : HonestPremises (logT := logT) widths pub prog w panic σf)
    (h : CycleFacts widths pub prog w logT n hn σ σ' i k base parts) :
    Protocol.laneParts (honestTableOf widths pub prog w logT) widths ⟨n, hn⟩ = parts :=
  laneParts_committedRow widths hP.admissible _ _ _ _ h.row h.step.ob.ramIndex h.step.ob.pos

end CycleFacts

/-! ## The entries of one cycle -/

omit [CharP F 2] in
/-- **Lane rows.** Every cycle of the honest table satisfies the lane relation. -/
theorem laneRowsHold_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.LaneRowsHold widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub
      w.lowestAddress := by
  rw [honestBits_eq, Protocol.laneRowsHold_iff_cycleRelation]
  rintro ⟨n, hn⟩
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  rw [h.laneRow_eq hP, laneBase_honest hP h, h.laneParts_eq hP]
  exact h.step.rel

/-- **Chunks one-hot.** Every restored chunk vector of the honest table is the indicator of one
digit. -/
theorem chunksOneHot_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.ChunksOneHot widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) := by
  rintro c ⟨n, hn⟩
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  have hot := h.oneHot hP _ (List.getElem_mem c.isLt)
  refine ⟨⟨_, Protocol.Tables.digit_lt _ _ _ hot⟩, fun v => ?_⟩
  unfold Protocol.Tables.mirrorChunk
  refine (Protocol.Tables.restoredEntry_oneHot _ _ _ (Protocol.Tables.column_ofBool _ _) _ _ _ hot
    v.isLt).trans ?_
  simp [Fin.ext_iff]

/-- **Position selected.** The position chunks of the honest table select one position. -/
theorem positionSelected_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.PositionSelected
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) := by
  refine Protocol.positionSelected_of_oneHot _ fun ⟨n, hn⟩ d => ?_
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  exact h.oneHot hP (Protocol.Layout.posChunkStart d, 3)
    (by fin_cases d <;> simp [Protocol.Layout.constraintChunks])

/-- **Bytecode row selected.** The honest table fetches row `k` at a cycle whose PC is row
`k`'s. -/
theorem bytecodeRowSelected_honest
    (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.BytecodeRowSelected widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) := by
  rintro ⟨n, hn⟩
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  exact ⟨k, h.fetch_eq F hP⟩

/-- **RAM word selected.** The RAM chunks of the honest table select one word. -/
theorem ramWordSelected_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.RamWordSelected widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) := by
  rintro ⟨n, hn⟩
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  obtain ⟨hlt, hra⟩ := Protocol.ramWordSelected_ramIndex (R := F) widths
    (honestTableOf widths pub prog w logT) ⟨n, hn⟩ (h.oneHot_ram hP)
  exact ⟨_, hra⟩

/-- **Register reads.** The fetched register indicators of the honest table are one-hot. -/
theorem registerReads_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.RegisterReads widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub := by
  rw [Protocol.registerReads_iff_oneHot]
  rintro ⟨n, hn⟩
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  refine ⟨⟨_, h.storesRow.rs1_lt⟩, ⟨_, h.storesRow.rs2_lt⟩, ⟨_, h.storesRow.rd_lt⟩,
    fun u => ?_, fun u => ?_, fun u => ?_⟩
  · rw [h.rs1Ra_eq F hP]
    simp [Fin.ext_iff]
  · rw [h.rs2Ra_eq F hP]
    simp [Fin.ext_iff]
  · rw [h.rdWa_eq F hP]
    simp [Fin.ext_iff]

omit [CharP F 2] in
/-- **Bits Boolean.** Every entry of the honest table is 0 or 1. -/
theorem bitsBoolean_honest :
    Protocol.BitsBoolean
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) := by
  intro j c
  rw [honestBits_eq]
  unfold Protocol.Tables.ofBool
  dsimp only
  split <;> simp

/-! ## The entries of the run -/

/-- **Register write.** Register zero of the honest table holds zero, and the destination
register takes the write word. -/
theorem registerWrite_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.RegisterWrite widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub := by
  rintro ⟨n, hn⟩
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  refine ⟨fun b => ?_, fun hs b => ?_⟩
  · rw [regVal_honest F hP 0 b ⟨n, hn⟩ h.before]
    simp [Protocol.Tables.ofBool]
  · have e := fun u => Protocol.Tables.regVal_succ widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub u b
      ⟨n, hn⟩ hs
    unfold Protocol.Tables.rdPre
    simp only [e, mul_add, Finset.sum_add_distrib]
    congr 1
    simp only [h.rdWa_eq F hP]
    rw [sum_indicator _ _ h.storesRow.rd_lt]
    simp

/-- **RAM access.** The honest table reads and updates the witness's RAM word. -/
theorem ramAccess_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.RamAccess widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub := by
  rintro ⟨n, hn⟩
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP hn
  have hra := h.ramRa_eq F hP
  refine ⟨⟨_, h.step.ob.ramIndex⟩, fun k' => by rw [hra]; simp [Fin.ext_iff], fun b => ⟨?_, ?_⟩⟩
  · unfold Protocol.Tables.ramRead
    simp only [hra]
    exact sum_indicator _ _ h.step.ob.ramIndex
  · intro hs k'
    rw [Sound.ramVal_eq_ramAt, Sound.ramVal_eq_ramAt,
      Sound.ramAt_succ (h := hn), hra]
    by_cases hk : k' = ⟨_, h.step.ob.ramIndex⟩
    · subst hk
      simp
    · have hk' : ¬ k'.val = parts.ramIndex.toNat := fun e => hk (Fin.ext e)
      simp [hk, hk']

/-- **Outputs agree.** The final RAM of the honest table agrees with the public I/O words. -/
theorem outputsAgree_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.OutputsAgree widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub := by
  intro k b
  rw [ramFinal_honest F hP]
  unfold Protocol.Tables.ioMask Protocol.Tables.valIo Protocol.Tables.wordBit
  cases hm : pub.ioMask k
  · simp [Protocol.Tables.ofBool]
  · rw [hP.outputs k hm, CharTwo.add_self_eq_zero, mul_zero]

/-- **Entry PC.** The honest table fetches the entry PC at cycle zero. -/
theorem entryPc_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.EntryPc widths
      (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub := by
  intro b
  obtain ⟨σ, σ', i, k, base, parts, h⟩ := cycleFacts hP (Nat.two_pow_pos logT)
  unfold Protocol.Tables.pc
  rw [h.fetch_eq F hP, h.pc]
  have h0 := h.before
  simp only [run, Option.some.injEq] at h0
  subst h0
  rfl

/-- The row of a halt has the halt's variant, immediate zero and register names zero. -/
theorem rowOf_haltInstr (lowestAddress pc : Word) (panic : Bool) :
    (rowOf lowestAddress pc (haltInstr panic)).variant = some (Protocol.haltVariant panic) ∧
      (rowOf lowestAddress pc (haltInstr panic)).imm = 0 ∧
      (rowOf lowestAddress pc (haltInstr panic)).rs1 = 0 ∧ (rowOf lowestAddress pc (haltInstr panic)).rs2 = 0 := by
  cases panic <;> exact ⟨rfl, rfl, rfl, rfl⟩

/-- **Final row halts.** The final PC of the honest run names a valid row of the selected
halt. -/
theorem finalRowHalts_honest (hP : HonestPremises (logT := logT) widths pub prog w panic σf) :
    Protocol.FinalRowHalts widths pub panic := by
  obtain ⟨k, hpk, hst⟩ := hP.rows σf.pc (haltInstr panic) hP.halts
  obtain ⟨hv, himm, hrs1, hrs2⟩ := rowOf_haltInstr w.lowestAddress σf.pc panic
  obtain ⟨q, v, hq, hrv, hsel⟩ := hst.variant
  rw [hv, Option.some.injEq] at hrv
  subst hrv
  refine ⟨hP.pcRange, k, finalRow_of_pc hP.pcRange (hpk.trans hP.final.symm), hst.valid,
    ⟨q, by simp [hsel], hq⟩, by rw [hst.imm, himm]; rfl, ?_⟩
  congr 1
  funext u
  rw [hst.rs1, hst.rs2, hrs1, hrs2]

/-! ## Assembly -/

/-- **Completeness up to the routed witness.** If `RoutedWitnessMatches` holds on the honest
table of every run that satisfies `HonestPremises`, then `HonestComplete` holds. -/
theorem honestComplete_of_routes
    (hroutes : ∀ (F : Type) [Field F] [CharP F 2] (logT : ℕ) (widths : ChunkWidths)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
      (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths)),
      HonestPremises (logT := logT) widths pub prog w panic σ →
        Protocol.RoutedWitnessMatches widths
          (honestBits F (logT := logT) widths pub.pcBase prog w (initialState pub)) pub
            w.lowestAddress) :
    HonestComplete := by
  intro F _ _ logT widths pub prog w panic σ hP _ r₆
  exact
    { spartanOuter := ⟨laneRowsHold_honest F hP⟩
      routerSlots := ⟨hroutes F logT widths pub prog w panic σ hP⟩
      routerCycles :=
        { position := positionSelected_honest F hP
          bytecodeRow := bytecodeRowSelected_honest F hP
          registerReads := registerReads_honest F hP
          registerWrite := registerWrite_honest F hP
          ramAccess := ramAccess_honest F hP
          pcSuccessor := Protocol.pcSuccessor_holds widths _ pub
          columnClaims := fun _ => rfl }
      memoryRead := ⟨outputsAgree_honest F hP⟩
      memoryValue := ⟨Protocol.initialMemory_holds widths _ pub⟩
      memoryBytecode := ⟨entryPc_honest F hP, finalRowHalts_honest hP⟩
      reduceCycles := ⟨chunksOneHot_honest F hP, ramWordSelected_honest F hP⟩
      commitment := bitsBoolean_honest F }

end Entries

end BinaryJoltQed.Run
