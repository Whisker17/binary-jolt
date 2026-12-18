import BinaryJoltQed.Run.Sound.Transfer

/-!
# Soundness of the extractor: one cycle

Under `BoolPremises` (`Run/Sound/Transfer.lean`), one cycle of `extract` is one machine step.
The argument has three parts: the fetched row (`selRow`, `selRow_valid`, `fetched`), the
invariant `Inv`, and one cycle under the invariant (`obligations`, `stateBase_eq`,
`cycle_step`). This file proves the facts about the fetched row and the update;
`Run/Sound/Step.lean` defines `Inv` and proves `obligations` and `cycle_step`.

* **The fetched row.** At every cycle the bytecode chunks select a row (`selRow`), which is
  valid: an invalid row has no variant (`RowsEncoded.invalid`), and the lane relation rejects a
  row without a variant (`selRow_valid`). The row lists an instruction of the program, and the
  lane row is that instruction's `rowOf` (`fetched`).
* **The invariant.** `Inv n σ` says that the state `σ` before cycle `n` is the state that the
  tables record: its PC is the fetched PC (the final PC after the last cycle, `pcAt`), its
  nonzero registers are the register history `regAt` and its RAM is the RAM history `ramAt`.
* **One cycle.** Under `Inv j σ`, the table's base words `laneBase` satisfy the cycle
  obligations against `σ` (`obligations`), so `Rv64i.cycle_sound_all` makes the authenticated
  update `post` the machine step. `extract` computes the same update, because its base words
  `stateBase` equal `laneBase` under the obligations (`stateBase_eq`), and the update keeps the
  invariant (`cycle_step`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Run.Sound

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts Configuration Variant)
open BinaryJoltQed.Protocol (boolTable laneRow laneBase laneParts laneWitness wordOf StoresRow
  RegisterReads)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode wordBit)

/-! ## Small facts -/

/-- A register name below 32, as eight bits and truncated to five, is its five-bit name. -/
theorem setWidth_ofNat_reg (r : Fin 32) :
    (BitVec.ofNat 8 r.val).setWidth 5 = BitVec.ofNat 5 r.val := by
  apply BitVec.eq_of_toNat_eq
  have := r.isLt
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat]
  omega

/-- Distinct register names below 32 have distinct five-bit names. -/
theorem ofNat_reg_inj {r s : Fin 32} (h : BitVec.ofNat 5 r.val = BitVec.ofNat 5 s.val) : r = s := by
  have := congrArg BitVec.toNat h
  have hr := r.isLt
  have hs := s.isLt
  simp only [BitVec.toNat_ofNat] at this
  exact Fin.ext (by omega)

/-- Only register name zero has five-bit name zero. -/
theorem ofNat_reg_eq_zero {r : Fin 32} (h : BitVec.ofNat 5 r.val = 0) : r = 0 :=
  ofNat_reg_inj (s := 0) (by simpa using h)

/-! ## The authenticated update -/

variable {K : ℕ}

/-- The PC after `post` is the successor word. -/
theorem post_pc (σ : State K) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (h : parts.ramIndex.toNat < K) : (post σ row base parts h).pc = base.nextPc := by
  unfold post
  split <;> simp

/-- Register reads after `post`: the destination takes the write word. -/
theorem post_read (σ : State K) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (h : parts.ramIndex.toNat < K) (s : Reg) :
    (post σ row base parts h).read s =
      if s = 0 then 0 else if s = row.rd.setWidth 5 then base.rdWriteValue else σ.read s := by
  have e : (({ σ with pc := base.nextPc } : State K).write (row.rd.setWidth 5)
      base.rdWriteValue).read s =
      if s = 0 then 0 else if s = row.rd.setWidth 5 then base.rdWriteValue else σ.read s :=
    read_write _ _ _ _
  unfold post
  split
  · exact e
  · exact e

/-- RAM after `post`: a store writes the read word XOR the increment at the RAM index. -/
theorem post_ram (σ : State K) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (h : parts.ramIndex.toNat < K) (k : Fin K) :
    (post σ row base parts h).ram k =
      if Bytecode.stores row = true ∧ k = ⟨parts.ramIndex.toNat, h⟩ then
        base.ramReadValue ^^^ parts.inc
      else σ.ram k := by
  unfold post
  split
  · rename_i hs
    by_cases hk : k = ⟨parts.ramIndex.toNat, h⟩
    · subst hk; simp [hs]
    · simp [hs, hk]
  · rename_i hs
    simp [hs]

/-- Under the obligations, `extract`'s base words `stateBase` are the base words `base`, when
`base` has the successor `nextPc` and zero delayed words. -/
theorem stateBase_eq {prog : Program} {w : Window K} {σ : State K} {row : BytecodeRow}
    {base : BaseWords} {parts : SourceParts} (hob : Obligations prog w σ row base parts)
    (nextPc : Word) (hnext : base.nextPc = nextPc) (ha : base.prevAddress = 0)
    (hb : base.prevFT2 = 0) : stateBase σ row parts nextPc = base := by
  obtain ⟨r1, r2, rw, rp, rr, np, pa, pb⟩ := base
  have h1 := hob.rs1
  have h2 := hob.rs2
  have h3 := hob.rdPre
  have h4 := hob.rdWrite
  have h5 := hob.ramRead
  simp only at h1 h2 h3 h4 h5 hnext ha hb
  subst hnext ha hb
  unfold stateBase
  simp only [hob.ramIndex, ↓reduceDIte, BaseWords.mk.injEq]
  refine ⟨h1.symm, h2.symm, ?_, h3.symm, h5.symm, trivial, trivial, trivial⟩
  rw [h4, h3]

/-- Under the obligations, `postTotal` with the base words `stateBase` is `post`. -/
theorem postTotal_eq {prog : Program} {w : Window K} {σ : State K} {row : BytecodeRow}
    {base : BaseWords} {parts : SourceParts} (hob : Obligations prog w σ row base parts)
    (ha : base.prevAddress = 0) (hb : base.prevFT2 = 0) :
    postTotal σ row (stateBase σ row parts base.nextPc) parts = post σ row base parts hob.ramIndex := by
  rw [stateBase_eq hob base.nextPc rfl ha hb]
  unfold postTotal
  simp only [hob.ramIndex, ↓reduceDIte]

/-! ## The fetched row -/

section Fetched

variable {T : ℕ} {widths : ChunkWidths} {B : Fin T → Fin 256 → Bool}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {lowestAddress : Word} {panic : Bool}
  {prog : Program}

/-- The bytecode chunks are one-hot at every cycle. -/
theorem bytecodeHot (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    ∀ c ∈ Protocol.Layout.bytecodeChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2 :=
  fun c hc => hp.oneHot j c (by simp [Protocol.Layout.constraintChunks, hc])

/-- The RAM chunks are one-hot at every cycle. -/
theorem ramHot (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    ∀ c ∈ Protocol.Layout.ramChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2 :=
  fun c hc => hp.oneHot j c (by simp [Protocol.Layout.constraintChunks, hc])

/-- The bytecode row that the chunks select at cycle `j`. -/
def selRow (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    Fin (2 ^ logKBytecode widths) :=
  ⟨_, Protocol.Tables.bytecodeIndex_lt widths (B j) (bytecodeHot hp j)⟩

/-- Every fetched field is the public row function at the selected row. -/
theorem fetch_eq (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T)
    (f : Fin (2 ^ logKBytecode widths) → ZMod 2) :
    Protocol.Tables.fetch widths (boolTable B) f j = f (selRow hp j) := by
  obtain ⟨_, hf⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
    (bytecodeHot hp j)
  exact hf f

/-- The lane relation of cycle `j`. -/
theorem cycleRelation (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    Lane.CycleRelation (laneWords lowestAddress (laneRow B widths pub j) (laneBase B widths pub j)
      (laneParts B widths j)) :=
  (Lane.holds_witness_iff _).mp (hp.holds j)

/-- The selected row is valid: an invalid row has no variant, which the lane relation rejects. -/
theorem selRow_valid (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    pub.valid (selRow hp j) = true := by
  by_contra hv
  have hv' : pub.valid (selRow hp j) = false := by simpa using hv
  have hq := (hp.encoded.invalid _ hv').1
  have hnone : (laneRow B widths pub j).variant = none := by
    have hz : (fun q => Protocol.Tables.variant widths (boolTable B) pub q j) = fun _ => 0 := by
      funext q
      simp only [Protocol.Tables.variant, fetch_eq hp, hq q]
      rfl
    simp only [laneRow, hz]
    have : Protocol.selected (fun _ : Fin (2 ^ 6) => (0 : ZMod 2)) = none := by decide
    rw [this]
    rfl
  have h := (laneWords_relation lowestAddress _ _ _ (Protocol.laneParts_pos_lt B widths j)).mp
    (cycleRelation hp j)
  unfold DecodedRelation Configured.DecodedRelation at h
  rw [hnone] at h
  exact h

/-- **The fetched row.** At cycle `j` the selected row lists an instruction `i` of the program
at its PC, stores `rowOf` of it, and the lane row is that `rowOf`. -/
theorem fetched (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    ∃ i, prog (pub.pc (selRow hp j)) = some i ∧
      StoresRow pub (selRow hp j) (rowOf lowestAddress (pub.pc (selRow hp j)) i) ∧
      laneRow B widths pub j = rowOf lowestAddress (pub.pc (selRow hp j)) i := by
  obtain ⟨i, hi, hs⟩ := hp.lists _ (selRow_valid hp j)
  exact ⟨i, hi, hs, Protocol.laneRow_rowOf B widths pub lowestAddress j (bytecodeHot hp j) _ i hs⟩

/-- The fetched PC of cycle `j` is the PC of the selected row. -/
theorem pcWord (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    wordOf (fun i => Protocol.Tables.pc widths (boolTable B) pub i j) = pub.pc (selRow hp j) := by
  simp only [Protocol.Tables.pc, fetch_eq hp]
  exact Protocol.wordOf_wordBit _

/-- The fetched store flag of cycle `j` is the lane row's store selector. -/
theorem storeFlag (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T) :
    Protocol.Tables.store widths (boolTable B) pub j =
      Protocol.Tables.ofBool (Bytecode.stores (laneRow B widths pub j)) := by
  obtain ⟨i, -, hs, hrow⟩ := fetched hp j
  simp only [Protocol.Tables.store, fetch_eq hp, hs.store, ← hrow]
  congr 1
  cases hv : (laneRow B widths pub j).variant with
  | none => simp [Bytecode.stores, hv]
  | some v =>
    simp only [Option.any_some]
    exact (Protocol.stores_eq_isStore _ v hv (Protocol.laneRow_variant_mem B widths pub j v hv)).symm

/-- The increment word of cycle `j` is the source part `inc`. -/
theorem incWord (j : Fin T) :
    wordOf (fun i => Protocol.Tables.incTable (boolTable B) i j) = (laneParts B widths j).inc := by
  have : (fun i => Protocol.Tables.incTable (boolTable B) i j) =
      fun i => (Protocol.Tables.ofBool
        (Protocol.Layout.readColumn (B j) (Protocol.Layout.incColumn i)) : ZMod 2) :=
    funext fun i => Protocol.Tables.column_ofBool (R := ZMod 2) B j _
  rw [this, wordOf_ofBool]
  rfl

/-- The RAM word selected at cycle `j` is the source part `ramIndex`. -/
theorem ramSel (hp : BoolPremises widths B pub lowestAddress panic prog) (j : Fin T)
    (k : Fin (2 ^ logKRam widths))
    (hk : ∀ k', Protocol.Tables.ramRa widths (boolTable B) k' j = if k' = k then 1 else 0) :
    k = ⟨(laneParts B widths j).ramIndex.toNat, Protocol.laneParts_ramIndex_lt B widths j⟩ := by
  have e := Protocol.ramRa_laneParts (R := ZMod 2) B widths j (ramHot hp j) hp.ramExp k
  have e' := hk k
  simp only [↓reduceIte] at e'
  change Protocol.Tables.ramRa widths (boolTable B) k j = _ at e
  rw [e'] at e
  apply Fin.ext
  by_contra hne
  simp only [hne, ↓reduceIte] at e
  exact one_ne_zero e

end Fetched

end BinaryJoltQed.Run.Sound
