import BinaryJoltQed.Run.Sound.Cycle

/-!
# Soundness of the extractor: the invariant and one step

`Inv n σ` relates the state `σ` before cycle `n` to the tables: its PC is `pcAt n` (the fetched
PC, or the final PC after the last cycle), its nonzero registers are the register history
`regAt` and its RAM is the RAM history `ramAt`. Under `BoolPremises` and the invariant at cycle
`j`, the table's base words satisfy the cycle obligations (`obligations`), and the cycle of
`extract` is one machine step that keeps the invariant (`cycle_step`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Run.Sound

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts)
open BinaryJoltQed.Protocol (boolTable laneRow laneBase laneParts wordOf)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode wordBit)

section Inv

variable {T : ℕ} (widths : ChunkWidths) (B : Fin T → Fin 256 → Bool)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The PC before cycle `n`: the fetched PC for `n < T`, and the declared final PC after the last
cycle. -/
def pcAt (n : ℕ) : Word :=
  if h : n < T then wordOf (fun i => Protocol.Tables.pc widths (boolTable B) pub i ⟨n, h⟩)
  else pub.final

/-- The state `σ` before cycle `n` is the state the tables record: the PC `pcAt n`, the register
history on the nonzero registers, and the RAM history. -/
structure Inv (n : ℕ) (σ : State (2 ^ logKRam widths)) : Prop where
  /-- The PC is `pcAt n`. -/
  pc : σ.pc = pcAt widths B pub n
  /-- Every nonzero register holds its history. -/
  regs : ∀ r : Fin 32, r ≠ 0 →
    σ.read (BitVec.ofNat 5 r.val) = wordOf (fun i => regAt widths (boolTable B) pub r i n)
  /-- Every RAM word holds its history. -/
  ram : ∀ k, σ.ram k = wordOf (fun i => ramAt widths (boolTable B) pub k i n)

/-- The successor word of cycle `j` is the PC before cycle `j + 1`. -/
theorem nextPc_eq (j : Fin T) :
    (laneBase B widths pub j).nextPc = pcAt widths B pub (j.val + 1) := by
  change wordOf (fun i => Protocol.Tables.nextPC widths (boolTable B) pub i j) = _
  unfold pcAt Protocol.Tables.nextPC
  by_cases h : j.val + 1 < T
  · simp only [h, ↓reduceDIte]
  · simp only [h, ↓reduceDIte]
    exact Protocol.wordOf_wordBit _

end Inv

section Step

variable {T : ℕ} {widths : ChunkWidths} {B : Fin T → Fin 256 → Bool}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {w : Window (2 ^ logKRam widths)}
  {panic : Bool} {prog : Program}

/-- The PC before cycle `j < T` is the PC of the row selected at `j`. -/
theorem pcAt_selRow (hp : BoolPremises widths B pub w.lowestAddress panic prog) (j : Fin T) :
    pcAt widths B pub j.val = pub.pc (selRow hp j) := by
  unfold pcAt
  simp only [j.isLt, ↓reduceDIte, Fin.eta]
  exact pcWord hp j

/-- Every PC `pcAt n` lists an instruction. -/
theorem pcAt_listed (hp : BoolPremises widths B pub w.lowestAddress panic prog) (n : ℕ) :
    (prog (pcAt widths B pub n)).isSome := by
  by_cases h : n < T
  · obtain ⟨i, hi, -⟩ := fetched hp ⟨n, h⟩
    rw [show n = (⟨n, h⟩ : Fin T).val from rfl, pcAt_selRow hp, hi]
    rfl
  · have hfin : pcAt widths B pub n = pub.final := by
      unfold pcAt
      simp only [h, ↓reduceDIte]
    obtain ⟨hfits, f, hf, hvalid, -⟩ := hp.final
    obtain ⟨i, hi, -⟩ := hp.lists f hvalid
    rw [PublicRows.pc_finalRow hfits hf] at hi
    rw [hfin, hi]
    rfl

/-- Under the invariant, register `r` before cycle `j` holds the register history at `j`. -/
theorem read_eq (hp : BoolPremises widths B pub w.lowestAddress panic prog) {σ : State (2 ^ logKRam widths)}
    (j : Fin T) (hinv : Inv widths B pub j.val σ) (r : Fin 32) :
    σ.read (BitVec.ofNat 5 r.val) =
      wordOf (fun i => Protocol.Tables.regVal widths (boolTable B) pub r i j) := by
  by_cases hr : r = 0
  · subst hr
    simp only [hp.regZero j, wordOf_zero]
    exact read_zero σ
  · rw [hinv.regs r hr]
    simp only [regVal_eq_regAt]

/-- **The cycle obligations.** Under the invariant at cycle `j`, the table's base words and
source parts satisfy `Obligations` against `σ` for the lane row. -/
theorem obligations (hp : BoolPremises widths B pub w.lowestAddress panic prog) (j : Fin T)
    (σ : State (2 ^ logKRam widths)) (hinv : Inv widths B pub j.val σ) :
    Obligations prog w σ (laneRow B widths pub j) (laneBase B widths pub j) (laneParts B widths j) := by
  obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, hreads⟩ := hp.regReads j
  obtain ⟨e₁, e₂, e₃⟩ := Protocol.laneRow_registers B widths pub j r₁ r₂ rd h₁ h₂ h₃
  obtain ⟨k, hk, hread⟩ := hp.ramAccess j
  have hkk := ramSel hp j k hk
  refine
    { rs1 := ?_, rs2 := ?_, rdPre := ?_, rdWrite := ?_
      ramIndex := Protocol.laneParts_ramIndex_lt B widths j
      ramRead := ?_, succ := ?_, pos := Protocol.laneParts_pos_lt B widths j }
  · rw [e₁, setWidth_ofNat_reg, read_eq hp j hinv]
    exact congrArg wordOf (funext fun i => (hreads i).1)
  · rw [e₂, setWidth_ofNat_reg, read_eq hp j hinv]
    exact congrArg wordOf (funext fun i => (hreads i).2.1)
  · rw [e₃, setWidth_ofNat_reg, read_eq hp j hinv]
    exact congrArg wordOf (funext fun i => (hreads i).2.2)
  · change wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j +
        (1 + Protocol.Tables.store widths (boolTable B) pub j) *
          Protocol.Tables.incTable (boolTable B) i j) =
      wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j) ^^^ _
    rw [wordOf_add, wordOf_mul, storeFlag hp j, incWord (widths := widths)]
    cases Bytecode.stores (laneRow B widths pub j)
    · simp [Protocol.Tables.ofBool]
    · have : ¬ ((1 : ZMod 2) + 1 = 1) := by decide
      simp [Protocol.Tables.ofBool, this]
  · change wordOf (fun i => Protocol.Tables.ramRead widths (boolTable B) pub i j) = _
    rw [← hkk, hinv.ram k]
    exact congrArg wordOf (funext fun i => (hread i).trans (ramVal_eq_ramAt widths (boolTable B) pub k i j))
  · rw [nextPc_eq widths B pub j]
    exact pcAt_listed hp _

/-- **One cycle.** Under the invariant at cycle `j`, the machine steps from `σ` to the state
`cycleState` that `extract` computes, and the invariant holds at `j + 1`. -/
theorem cycle_step (hp : BoolPremises widths B pub w.lowestAddress panic prog) (j : Fin T)
    (σ : State (2 ^ logKRam widths)) (hinv : Inv widths B pub j.val σ) :
    step prog w σ = some (cycleState widths B pub j σ) ∧
      Inv widths B pub (j.val + 1) (cycleState widths B pub j σ) := by
  have hob := obligations hp j σ hinv
  obtain ⟨i, hi, -, hrow⟩ := fetched hp j
  have hpc : σ.pc = pub.pc (selRow hp j) := hinv.pc.trans (pcAt_selRow hp j)
  have hrow' : laneRow B widths pub j = rowOf w.lowestAddress σ.pc i := by rw [hpc]; exact hrow
  have hcyc : cycleState widths B pub j σ =
      post σ (laneRow B widths pub j) (laneBase B widths pub j) (laneParts B widths j)
        hob.ramIndex :=
    postTotal_eq hob rfl rfl
  rw [hcyc]
  refine ⟨?_, ?_⟩
  · have hob' : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) (laneBase B widths pub j)
        (laneParts B widths j) := by
      rw [← hrow']; exact hob
    have hrel := cycleRelation hp j
    rw [hrow'] at hrel
    have hfetch : prog σ.pc = some i := by rw [hpc]; exact hi
    have := cycle_sound_all prog hp.aligned w σ i hfetch (hp.admits.inM_eq_false hfetch) _ _
      hob' hrel
    rw [this]
    simp only [hrow']
  obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, hreads⟩ := hp.regReads j
  obtain ⟨-, -, e₃⟩ := Protocol.laneRow_registers B widths pub j r₁ r₂ rd h₁ h₂ h₃
  refine ⟨?_, ?_, ?_⟩
  · rw [post_pc, nextPc_eq]
  · intro r hr
    have hreg : ∀ i, regAt widths (boolTable B) pub r i (j.val + 1) =
        regAt widths (boolTable B) pub r i j.val +
          (if r = rd then 1 else 0) * (1 + Protocol.Tables.store widths (boolTable B) pub j) *
            Protocol.Tables.incTable (boolTable B) i j := by
      intro i
      rw [regAt_succ _ _ _ _ _ _ j.isLt]
      simp only [Fin.eta, h₃ r]
    rw [post_read, ite_eq_right (fun h => hr (ofNat_reg_eq_zero h)), e₃, setWidth_ofNat_reg]
    by_cases hrd : r = rd
    · subst hrd
      simp only [↓reduceIte]
      change wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j +
          (1 + Protocol.Tables.store widths (boolTable B) pub j) *
            Protocol.Tables.incTable (boolTable B) i j) = _
      refine congrArg wordOf (funext fun i => ?_)
      rw [hreg i, (hreads i).2.2, regVal_eq_regAt]
      simp
    · rw [ite_eq_right (fun h => hrd (ofNat_reg_inj h)), hinv.regs r hr]
      refine congrArg wordOf (funext fun i => ?_)
      rw [hreg i]
      simp [hrd]
  · intro k
    obtain ⟨kk, hk, -⟩ := hp.ramAccess j
    have hkk := ramSel hp j kk hk
    have hsucc : ∀ i, ramAt widths (boolTable B) pub k i (j.val + 1) =
        ramAt widths (boolTable B) pub k i j.val +
          (if k = kk then 1 else 0) *
            Protocol.Tables.ofBool (Bytecode.stores (laneRow B widths pub j)) *
              Protocol.Tables.incTable (boolTable B) i j := by
      intro i
      rw [ramAt_succ _ _ _ _ _ _ j.isLt]
      simp only [Fin.eta, hk k, storeFlag hp j]
    rw [post_ram]
    by_cases hs : Bytecode.stores (laneRow B widths pub j) = true
    · by_cases hkx : k = ⟨(laneParts B widths j).ramIndex.toNat, hob.ramIndex⟩
      · rw [ite_eq_left ⟨hs, hkx⟩, hob.ramRead, ← hkx, hinv.ram, ← incWord (widths := widths), ← wordOf_add]
        refine congrArg wordOf (funext fun i => ?_)
        rw [hsucc i, hkk, hkx, hs]
        simp [Protocol.Tables.ofBool]
      · rw [ite_eq_right (fun h => hkx h.2), hinv.ram]
        refine congrArg wordOf (funext fun i => ?_)
        rw [hsucc i, hkk]
        simp [hkx]
    · rw [ite_eq_right (fun h => hs h.1), hinv.ram]
      refine congrArg wordOf (funext fun i => ?_)
      rw [hsucc i]
      simp [Protocol.Tables.ofBool, hs]

end Step

end BinaryJoltQed.Run.Sound
