import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Proofs.Machine.Replay

/-!
# Base steps and replay for the configured machine

The register history uses the lane equations on all cycles. A base instruction needs
no integer result and admits no crossing record. Once all the steps are supplied,
the RAM scan and the public final row suffice to lift the trace to Sail.
-/

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Constraints.Run
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Bytecode (BytecodeRow Configuration stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool bitHom mapTable)
open BinaryJoltQed.Run.Sound (regAt regAt_zero regAt_succ regVal_eq_regAt pcAt nextPc_eq
  post_read ofNat_reg_eq_zero ofNat_reg_inj setWidth_ofNat_reg wordOf_zero
  wordOf_add wordOf_mul wordOf_eq_of_bits bitHom_injective)

variable {cfg : Configuration} {logT : ℕ} {widths : ChunkWidths}
  {B : Fin (2 ^ logT) → Fin 256 → Bool} {records : List StraddleRecord}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {w : Window (2 ^ logKRam widths)}
  {prog : Program} {panic : Bool}

open private lower_of_base_instruction from BinaryJoltQed.Cycle.M

/-- The store selector and RAM index of the extracted step reproduce the record-aware scan. -/
private theorem baseScan {low : Word} (valid : ValidInstance cfg logT widths pub low prog)
    (hot : Hot widths B) (n : ℕ) :
    (stateAt cfg widths B records pub n).ram = scanRam B widths records pub n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    funext k
    rw [stateAt, scanRam]
    by_cases hn : n < 2 ^ logT
    · let t : Fin (2 ^ logT) := ⟨n, hn⟩
      have idx := Protocol.laneParts_ramIndex_toNat B widths t
        (fun c hc => hot t c (by simp [Protocol.Layout.constraintChunks, hc]))
        (by have := valid.dims.ram.2; omega)
      have flag := storesAt_eq B widths pub valid.encoded valid.lists t (hot t)
      simp only [dite_eq_left hn, cycleState, stepWithRecords]
      rw [postTotal_ram _ _ _ _ (Protocol.laneParts_ramIndex_lt B widths t), ih,
        flag, idx, incWord_eq B widths]
    · simp [hn, ih]

/-- The extractor uses the public final PC as the last successor, regardless of record updates. -/
private theorem baseFinalPc (cfg : Configuration) (widths : ChunkWidths)
    (B : Fin (2 ^ logT) → Fin 256 → Bool) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    (stateAt cfg widths B records pub (2 ^ logT)).pc = pub.final := by
  have successor (j : Fin (2 ^ logT)) :
      (stateAt cfg widths B records pub (j.val + 1)).pc = pcAt widths B pub (j.val + 1) := by
    rw [stateAt, dite_eq_left j.isLt]
    simp only [cycleState, stepWithRecords, Run.postTotal,
      dite_eq_left (Protocol.laneParts_ramIndex_lt B widths j), post_pc]
    exact nextPc_eq widths B pub j
  let j : Fin (2 ^ logT) := ⟨2 ^ logT - 1, by have := Nat.two_pow_pos logT; omega⟩
  have last : j.val + 1 = 2 ^ logT := Nat.sub_add_cancel (Nat.two_pow_pos _)
  have pc := successor j
  rw [last] at pc
  simpa only [pcAt, lt_self_iff_false, ↓reduceDIte] using pc

/-- The final selector recovers the unique halt instruction even in the M catalogue. -/
private theorem baseHalt {low : Word} (lists : ListsProgram cfg prog low pub)
    (final : FinalRowHalts cfg widths pub panic) : prog pub.final = some (BinaryJoltQed.Run.haltInstr panic) := by
  obtain ⟨fits, f, hf, valid, ⟨q₀, hq₀, hv₀⟩, _⟩ := final
  obtain ⟨i, bc, hi, lower, stored⟩ := lists f valid
  obtain ⟨q, v, hq, hv, sel⟩ := stored.variant
  have eq : q₀ = q := by simpa using (sel q₀).symm.trans hq₀
  subst q₀
  have variant : bc.variant = some (Protocol.haltVariant panic) := hv.trans (hq.symm.trans hv₀)
  have same : (rowOf low (pub.pc f) i).variant = bc.variant := by
    unfold Configured.lower at lower
    split at lower
    · contradiction
    cases i <;> cases lower <;> rfl
  rw [← PublicRows.pc_finalRow fits hf, hi, Run.Sound.eq_haltInstr_of_variant (same.trans variant)]

/-- The Boolean rows used for base steps need no hypothesis about integer records. -/
private structure BaseRows (cfg : Configuration) (widths : ChunkWidths)
    (B : Fin (2 ^ logT) → Fin 256 → Bool) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (w : Window (2 ^ logKRam widths))
    (prog : Program) (panic : Bool) : Prop where
  ordinary : cfg.ap = false
  aligned : prog.Aligned
  ramBound : logKRam widths ≤ 64
  hot : Hot widths B
  encoded : Protocol.Configured.RowsEncoded cfg w.lowestAddress pub
  lists : ListsProgram cfg prog w.lowestAddress pub
  reads : Protocol.RegisterReads widths (boolTable B) pub
  zero : ∀ j i, Protocol.Tables.regVal widths (boolTable B) pub 0 i j = 0
  entry : Protocol.EntryPc widths (boolTable B) pub
  final : FinalRowHalts cfg widths pub panic
  lane : ∀ j, Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress
    (laneRow cfg B widths pub j) (laneBase records B widths pub j) (laneParts B widths j))
  checked : ∀ j, StraddleObligations cfg (tableState records B widths pub j)
    (laneRow cfg B widths pub j) (laneBase records B widths pub j) (laneParts B widths j) records j.val
  ram : ∀ n ≤ 2 ^ logT, (stateAt cfg widths B records pub n).ram = scanRam B widths records pub n

namespace BaseRows

variable (h : BaseRows cfg widths B records pub w prog panic)

include h

/-- Invalid rows have no variant, which contradicts the lane relation. -/
private theorem fetch (j : Fin (2 ^ logT)) :
    ∃ i, prog (pcAt widths B pub j.val) = some i ∧
      Configured.lower cfg w.lowestAddress (pcAt widths B pub j.val) i =
        some (laneRow cfg B widths pub j) ∧
      Protocol.Tables.store widths (boolTable B) pub j = ofBool (stores (laneRow cfg B widths pub j)) := by
  obtain ⟨bound, read⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
    (fun c hc => h.hot j c (by simp [constraintChunks, hc]))
  let k : Fin (2 ^ logKBytecode widths) := ⟨_, bound⟩
  change ∀ f, Protocol.Tables.fetch widths (boolTable B) f j = f k at read
  have valid : pub.valid k = true := by
    by_contra ne
    have bad : pub.valid k = false := by simpa using ne
    have zero : (fun q => Protocol.Tables.variant widths (boolTable B) pub q j) = fun _ => 0 := by
      funext q
      simp only [Protocol.Tables.variant, read, (h.encoded.invalid k bad).1]
      rfl
    have none : (laneRow cfg B widths pub j).variant = Option.none := by
      simp only [laneRow, zero, show Protocol.selected (fun _ : Fin (2 ^ 6) => (0 : ZMod 2)) =
        Option.none by decide]
      rfl
    have rel := (Configured.laneWords_relation _ _ _ _ _ (Protocol.laneParts_pos_lt B widths j)).mp
      (h.lane j)
    unfold Configured.DecodedRelation at rel
    rw [none] at rel
    exact rel
  obtain ⟨i, bc, hf, lower, stored⟩ := h.lists k valid
  have pc : pcAt widths B pub j.val = pub.pc k := by
    simp only [pcAt, dite_eq_left j.isLt, Protocol.Tables.pc, read]
    exact Protocol.wordOf_wordBit _
  rw [pc, laneRow_of_storesRow cfg B widths pub _ k i bc j lower stored read]
  refine ⟨i, hf, lower, ?_⟩
  unfold Protocol.Tables.store
  rw [read, stored.store, store_digit]

/-- The public listing and final-row selector give a halt at the end of the trace. -/
private theorem halt : prog pub.final = some (BinaryJoltQed.Run.haltInstr panic) :=
  baseHalt h.lists h.final

/-- The extractor advances the PC and register history independently of the record deltas. -/
private theorem history (n : ℕ) (bound : n ≤ 2 ^ logT) :
    let σ := stateAt cfg widths B records pub n
    σ.pc = pcAt widths B pub n ∧ ∀ r : Fin 32, r ≠ 0 →
      σ.read (BitVec.ofNat 5 r.val) = wordOf (fun i => regAt widths (boolTable B) pub r i n) := by
  induction n with
  | zero =>
    constructor
    · simp only [pcAt, dite_eq_left (Nat.two_pow_pos logT)]
      exact (wordOf_eq_of_bits h.entry).symm
    · intro r _
      simp only [regAt_zero, wordOf_zero, stateAt, State.read, Run.initialState, ite_self]
  | succ n ih =>
    have lt : n < 2 ^ logT := bound
    let j : Fin (2 ^ logT) := ⟨n, lt⟩
    let σ := stateAt cfg widths B records pub n
    let row := laneRow cfg B widths pub j
    let parts := laneParts B widths j
    let base := Run.stateBase σ row parts (pcAt widths B pub (j.val + 1))
    have idx := Protocol.laneParts_ramIndex_lt B widths j
    have native : stateAt cfg widths B records pub (n + 1) =
        stepWithRecords σ row base parts records n := by
      rw [stateAt, dite_eq_left lt]
      unfold base
      rw [← nextPc_eq]
      rfl
    obtain ⟨_, _, rd, h₁, h₂, h₃, _⟩ := h.reads j
    have dest : row.rd = BitVec.ofNat 8 rd.val :=
      (Protocol.laneRow_registers B widths pub j _ _ _ h₁ h₂ h₃).2.2
    have store := (h.fetch j).choose_spec.2.2
    have read (r : Fin 32) :
        σ.read (BitVec.ofNat 5 r.val) = wordOf fun i => regAt widths (boolTable B) pub r i n := by
      by_cases hr : r = 0
      · subst r
        have zero (i : Fin 64) : regAt widths (boolTable B) pub 0 i n = 0 :=
          (regVal_eq_regAt widths (boolTable B) pub 0 i j).symm.trans (h.zero j i)
        simp [zero, wordOf_zero]
      · exact (ih lt.le).2 r hr
    have postEq : Run.postTotal σ row base parts = post σ row base parts idx := by
      rw [Run.postTotal, dite_eq_left idx]
    rw [native]
    constructor
    · change (Run.postTotal σ row base parts).pc = _
      rw [postEq, post_pc]
      rfl
    intro r hr
    change (Run.postTotal σ row base parts).read _ = _
    have update (i : Fin 64) : regAt widths (boolTable B) pub r i (n + 1) =
        regAt widths (boolTable B) pub r i n +
          (if r = rd then 1 else 0) * (1 + ofBool (stores row)) *
            Protocol.Tables.incTable (boolTable B) i j := by
      rw [regAt_succ _ _ _ _ _ _ lt, h₃, store]
    rw [postEq, post_read, ite_eq_right (fun e => hr (ofNat_reg_eq_zero e)), dest,
      setWidth_ofNat_reg]
    simp only [update]
    by_cases e : r = rd
    · subst r
      rw [ite_eq_left rfl]
      change σ.read (row.rd.setWidth 5) ^^^ (if stores row then 0 else parts.inc) = _
      rw [dest, setWidth_ofNat_reg, read, wordOf_add]
      cases hs : stores row <;>
        simp [ofBool, CharTwo.add_self_eq_zero, wordOf_zero, Run.Sound.incWord (widths := widths),
          parts]
    · rw [ite_eq_right (fun eq => e (ofNat_reg_inj eq)), read]
      simp [e]

/-- Register reads, the selected RAM word and the next listed PC discharge the cycle obligations. -/
private theorem obligations (j : Fin (2 ^ logT)) :
    Obligations prog w (stateAt cfg widths B records pub j.val) (laneRow cfg B widths pub j)
      (laneBase records B widths pub j) (laneParts B widths j) := by
  let σ := stateAt cfg widths B records pub j.val
  have read (r : Fin 32) : σ.read (BitVec.ofNat 5 r.val) =
      wordOf (fun i => Protocol.Tables.regVal widths (boolTable B) pub r i j) := by
    by_cases hr : r = 0
    · subst r
      simp only [h.zero j, wordOf_zero]
      exact read_zero σ
    · rw [(h.history j.val j.isLt.le).2 r hr]
      simp only [regVal_eq_regAt]
  obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, reads⟩ := h.reads j
  have regs : (laneRow cfg B widths pub j).rs1 = BitVec.ofNat 8 r₁.val ∧
      (laneRow cfg B widths pub j).rs2 = BitVec.ofNat 8 r₂.val ∧
      (laneRow cfg B widths pub j).rd = BitVec.ofNat 8 rd.val :=
    Protocol.laneRow_registers B widths pub j r₁ r₂ rd h₁ h₂ h₃
  obtain ⟨e₁, e₂, e₃⟩ := regs
  refine ⟨?_, ?_, ?_, ?_, Protocol.laneParts_ramIndex_lt B widths j, ?_, ?_,
    Protocol.laneParts_pos_lt B widths j⟩
  · rw [e₁, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).1)
  · rw [e₂, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).2.1)
  · rw [e₃, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).2.2)
  · change wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j +
        (1 + Protocol.Tables.store widths (boolTable B) pub j) *
          Protocol.Tables.incTable (boolTable B) i j) =
      wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j) ^^^ _
    rw [wordOf_add, wordOf_mul, (h.fetch j).choose_spec.2.2, Run.Sound.incWord (widths := widths)]
    cases stores (laneRow cfg B widths pub j) <;> simp [ofBool, CharTwo.add_self_eq_zero]
  · have scan := (scan_agrees_with_history B widths records pub h.hot).2.1 j
    have idx := Protocol.laneParts_ramIndex_toNat B widths j
      (fun c hc => h.hot j c (by simp [constraintChunks, hc])) h.ramBound
    rw [h.ram j.val j.isLt.le]
    refine scan.trans ?_
    unfold scanRead
    rw [dite_eq_left (by rw [← idx]; exact Protocol.laneParts_ramIndex_lt B widths j)]
    exact congrArg _ (Fin.ext idx.symm)
  · change (prog (Protocol.laneBase B widths pub j).nextPc).isSome
    rw [nextPc_eq]
    by_cases lt : j.val + 1 < 2 ^ logT
    · obtain ⟨_, hf, _⟩ := h.fetch ⟨_, lt⟩
      exact Option.isSome_iff_exists.mpr ⟨_, hf⟩
    · simp [pcAt, lt, h.halt]

/-- With neither an access nor an M instruction the ordinary cycle theorem determines the post-state. -/
private theorem step_eq (j : Fin (2 ^ logT))
    (ordinary : ∀ i, prog (stateAt cfg widths B records pub j.val).pc = some i →
      i.inM = false ∧ i.isAccess = false) :
    step prog w (stateAt cfg widths B records pub j.val) =
      some (stateAt cfg widths B records pub (j.val + 1)) := by
  obtain ⟨i, hf, lower, _⟩ := h.fetch j
  rw [← (h.history _ j.isLt.le).1] at hf lower
  have ob := h.obligations j
  obtain ⟨base, noAccess⟩ := ordinary i hf
  have width := Configured.access_width_eq_none_of_lower_of_no_access lower noAccess
  have absent := Configured.records_eq_nil_of_no_access width (h.checked j)
  have eq : laneRow cfg B widths pub j =
      rowOf w.lowestAddress (stateAt cfg widths B records pub j.val).pc i :=
    Option.some.inj (lower.symm.trans (lower_of_base_instruction _ _ _ _ base).1)
  have lane := h.lane j
  rw [Configured.lane_words_of_no_access h.ordinary width, eq] at lane
  have index := ob.ramIndex
  have postEq : step prog w (stateAt cfg widths B records pub j.val) =
      some (post (stateAt cfg widths B records pub j.val) (laneRow cfg B widths pub j)
        (laneBase records B widths pub j) (laneParts B widths j) index) := by
    rw [eq]
    rw [eq] at ob
    exact cycle_sound_all prog h.aligned w _ _ hf base _ _ ob lane
  rw [postEq, stateAt, dite_eq_left j.isLt]
  simp [cycleState, Run.Sound.stateBase_eq ob
    (wordOf fun b => Protocol.Tables.nextPC widths (boolTable B) pub b j) rfl rfl rfl,
    stepWithRecords, recordDelta, absent, Run.postTotal, ob.ramIndex]

end BaseRows

/-- A stepping trace inherits its final PC, outputs and protected words from the base equations. -/
private theorem baseTrace {F : Type} [Field F] [CharP F 2] {ws : List (ℕ × ℕ)}
    {low : Word} (valid : ValidInstance cfg logT widths pub low prog)
    (hot : Hot widths B)
    (outputs : OutputsAgree widths (fun t c => (ofBool (B t c) : F)) records pub)
    (protect : ProtectionHolds widths (fun t c => (ofBool (B t c) : F)) records pub ws)
    (final : FinalRowHalts cfg widths pub panic)
    (steps : ∀ j : Fin (2 ^ logT), step prog w (stateAt cfg widths B records pub j.val) =
      some (stateAt cfg widths B records pub (j.val + 1))) :
    let states := fun i : Fin (2 ^ logT + 1) => stateAt cfg widths B records pub i.val
    BinaryJoltQed.Run.TraceRuns prog w pub panic states ∧
      (states (Fin.last _)).pc = pub.final ∧
      RunKeeps prog w (2 ^ logT) (Run.initialState pub) (Protocol.ProtectedWord ws) := by
  intro states
  have last := baseFinalPc cfg widths B records pub
  have ram := baseScan (records := records) valid hot
  have trace : BinaryJoltQed.Run.TraceRuns prog w pub panic states := by
    refine ⟨rfl, steps, ?_, ?_⟩
    · dsimp only [states, Fin.val_last]
      rw [last, baseHalt valid.lists final]
    intro k hk
    dsimp only [states, Fin.val_last]
    rw [ram, ← Protocol.wordOf_wordBit (scanRam B widths records pub (2 ^ logT) k)]
    apply wordOf_eq_of_bits
    intro i
    apply bitHom_injective (F := F)
    have out := outputs k i
    rw [scan_final_bits hot] at out
    simp only [Protocol.Tables.map_wordBit]
    simpa [Protocol.Tables.ioMask, hk, Protocol.Tables.valIo, Protocol.Tables.ofBool,
      CharTwo.add_eq_zero] using out
  refine ⟨trace, last, ?_⟩
  have zero := (protection_iff F hot ws).mp protect
  intro m hm u v before hs k hk
  let j : Fin (2 ^ logT) := ⟨m, hm⟩
  have reached := Run.Sail.run_prefix trace j.castSucc
  rw [trace.initial] at reached
  obtain rfl := Option.some.inj (reached.symm.trans before)
  obtain rfl := Option.some.inj ((trace.steps j).symm.trans hs)
  dsimp only [states, Fin.val_succ, Fin.val_castSucc]
  rw [ram, ram, scan_step, (zero j k hk).1, (zero j k hk).2]
  simp

end BinaryJoltQed.Machine.Run

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec Protocol Verifier.Transcript Constraints.Run Machine.Run MachineProof
open Rv64i (Instr Word StraddleRecord rowOf Halted)
open Bytecode (Configuration BytecodeRow BaseWords SourceParts stores)
open Tables (logKRam logKBytecode PublicRows ofBool)
open private discard_result from BinaryJoltQed.Constraints.Run.Proofs.Registers
open private lower_of_base_instruction cycleRelation_m_iff from BinaryJoltQed.Cycle.M
open private validSelection loadsAdmitted from
  BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries

/-- On a non-store row the decoded destination equation enforces a discarded write. -/
private theorem discard {cfg : Configuration} (ordinary : cfg.ap = false)
    {low pc : Word} {i : Instr} {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    (lower : Rv64i.Configured.lower cfg low pc i = some row)
    (pos : parts.pos.toNat < 64)
    (lane : Lane.CycleRelation (Rv64i.Configured.laneWords cfg low row base parts))
    (dest : row.rd.setWidth 5 = 0) (notStore : stores row = false) :
    base.rdWriteValue = 0 := by
  cases access : i.isAccess with
  | false =>
    cases mul : i.inM with
    | true =>
      unfold Rv64i.Configured.lower at lower
      split at lower
      · contradiction
      cases i <;> try contradiction
      all_goals
        cases lower
        simp only [rowOf, Rv64i.sourceRow_rd] at dest
        exact ((cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ pos).mp lane).2 dest
    | false =>
      have width := Rv64i.Configured.access_width_eq_none_of_lower_of_no_access lower access
      rw [Rv64i.Configured.lane_words_of_no_access ordinary width] at lane
      rw [(lower_of_base_instruction _ _ _ _ mul).1] at lower
      cases lower
      have decoded := (Rv64i.laneWords_relation _ _ _ _ pos).mp lane
      unfold Rv64i.DecodedRelation Rv64i.Configured.DecodedRelation at decoded
      split at decoded
      · contradiction
      · exact decoded.2.1.trans (discard_result _ _ _ access dest _)
  | true =>
    have mul : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ mul).1] at lower
    cases lower
    have decoded := (Rv64i.Configured.laneWords_relation _ _ _ _ _ pos).mp lane
    cases i with
    | load op rd a imm =>
      rw [Rv64i.rowOf_load_rd] at dest
      cases enabled : cfg.zicclsm with
      | true =>
        rw [((Rv64i.Configured.load_decoded_zicclsm ⟨enabled, ordinary⟩ _ _ _ _ _ _ _ _).mp
          decoded).2.1, ite_eq_left dest]
      | false =>
        rw [Rv64i.Configured.decodedRelation_of_baseLines ⟨enabled, ordinary⟩] at decoded
        rw [((Rv64i.load_decoded _ _ _ _ _ _ _ _).mp decoded).2.1, ite_eq_left dest]
    | store => simp at notStore
    | _ => contradiction

section Registers

open Run.Sound (regAt regAt_succ regAt_zero regVal_eq_regAt)
variable {T : ℕ} {w : Layout.ChunkWidths} {pub : PublicRows (logKRam w) (logKBytecode w)}
  {cfg : Configuration} {low : Word} {rs : List StraddleRecord}
  {B : Fin T → Fin 256 → Bool}

/-- The register scan starts at zero. Each write to x0 is gated off or has zero result. -/
private theorem zeroRegister (ordinary : cfg.ap = false) (hot : Machine.Run.Hot w B)
    (selected : Selected cfg low w B pub)
    (lanes : ∀ j, Lane.Holds (Constraints.Run.laneWitness rs B w pub cfg low j))
    (b : Fin 64) (n : ℕ) (hn : n ≤ T) :
    regAt w (boolTable B) pub 0 b n = 0 := by
  induction n with
  | zero => exact regAt_zero ..
  | succ n ih =>
    have lt : n < T := hn
    let j : Fin T := ⟨n, lt⟩
    obtain ⟨k, i, row, addr, lower, stored⟩ := selected j
    obtain ⟨_, read⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) w B j
      (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
    have fetch (f : Fin (2 ^ logKBytecode w) → ZMod 2) :
        Tables.fetch w (boolTable B) f j = f k := (read f).trans (congrArg f (Fin.ext addr))
    have rd (u : Fin 32) : Tables.rdWa w (boolTable B) pub u j =
        if u.val = row.rd.toNat then 1 else 0 := by
      rw [Tables.rdWa, fetch, stored.rd]
      simp [ofBool]
    rw [regAt_succ _ _ _ _ _ _ lt, rd]
    by_cases dest : (0 : Fin 32).val = row.rd.toNat
    · rw [ite_eq_left dest, one_mul]
      cases store : stores row with
      | true =>
        have gate : Tables.store w (boolTable B) pub j = 1 := by
          rw [Tables.store, fetch, stored.store, store_digit, store]
          rfl
        rw [gate, CharTwo.add_self_eq_zero, zero_mul, add_zero, ih lt.le]
      | false =>
        have lane := (Lane.holds_witness_iff _).mp (lanes j)
        rw [laneRow_of_storesRow _ _ _ _ _ _ _ _ _ lower stored fetch] at lane
        have value := discard ordinary lower (laneParts_pos_lt B w j) lane
          ((Run.regOf_eq stored.rd_lt 0).mp dest).symm store
        have bits := congrArg (fun x : Word => x.getLsbD b) value
        change (wordOf (fun t => Tables.rdPre w (boolTable B) pub t j +
          (1 + Tables.store w (boolTable B) pub j) * Tables.incTable (boolTable B) t j)).getLsbD b =
            (0 : Word).getLsbD b at bits
        have pre : Tables.rdPre w (boolTable B) pub b j = regAt w (boolTable B) pub 0 b n := by
          simp only [Tables.rdPre, rd, ← dest, ← Fin.ext_iff]
          simp [regVal_eq_regAt, j]
        rw [Run.Sound.getLsbD_wordOf, pre] at bits
        exact (by decide : ∀ x : ZMod 2, decide (x = 1) = false → x = 0) _
          (bits.trans (by simp [BitVec.getLsbD]))
    · rw [ite_eq_right dest, zero_mul, zero_mul, add_zero, ih lt.le]

/-- The one-hot bytecode digits select the three register addresses. -/
private theorem baseReads (hot : Machine.Run.Hot w B) (selected : Selected cfg low w B pub) :
    RegisterReads w (boolTable B) pub := by
  rw [registerReads_iff_oneHot]
  intro j
  obtain ⟨k, _, row, addr, _, stored⟩ := selected j
  obtain ⟨_, fetch⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) w B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  have read (f : Fin (2 ^ logKBytecode w) → ZMod 2) :
      Tables.fetch w (boolTable B) f j = f k := (fetch f).trans (congrArg f (Fin.ext addr))
  refine ⟨⟨_, stored.rs1_lt⟩, ⟨_, stored.rs2_lt⟩, ⟨_, stored.rd_lt⟩, ?_, ?_, ?_⟩ <;> intro u
  · rw [Tables.rs1Ra, read, stored.rs1]
    simp [Fin.ext_iff, ofBool]
  · rw [Tables.rs2Ra, read, stored.rs2]
    simp [Fin.ext_iff, ofBool]
  · rw [Tables.rdWa, read, stored.rd]
    simp [Fin.ext_iff, ofBool]

end Registers

variable {shape : Shape} (inst : Instance shape) (sheets : Witness shape)

/-- A disabled alignment extension makes the crossing bit zero at every cycle. -/
private theorem baseLoads (ordinary : shape.configuration.ap = false)
    (records : StraddleIdentities inst sheets) :
    CrossingLoadsAdmitted shape.configuration (routes inst).straddleLoad
      (sheets ⟨0, Nat.two_pow_pos _⟩) inst.admitted.widths (publicRows inst) := by
  cases enabled : shape.configuration.zicclsm with
  | true => exact loadsAdmitted inst sheets ⟨enabled, ordinary⟩ records
  | false =>
    intro _ j crossing
    have disabled (row : BytecodeRow) (offset : ℕ) :
        row.crossesWord shape.configuration offset = false := by
      rw [BytecodeRow.crosses_word_eq]
      cases row.accessWidth <;> simp [enabled]
    unfold crossingBit at crossing
    rw [disabled] at crossing
    contradiction

/-- Recover the fetched rows and their Boolean register and RAM histories from routed lanes. -/
private theorem baseRows (base : BaseIdentities inst sheets) (records : StraddleIdentities inst sheets) :
    BaseRows shape.configuration inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩)
      (inst.decodeStraddle sheets) (publicRows inst) (machineWindow inst) inst.source
      inst.statement.panic := by
  obtain ⟨zero, chunks, entry, _, _, final⟩ := base
  have ordinary : shape.configuration.ap = false :=
    Router.Slots.Routing.no_expansion _ inst.admitted.validRegistration.1
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let w := inst.admitted.widths
  have hot : Machine.Run.Hot w B := hot_of_embed B w (fun _ _ => rfl) chunks
  have valid := (selectedRows inst).2
  have selected : Selected shape.configuration inst.base.lowestAddress.toBitVec w B
      (publicRows inst) := by
    intro j
    obtain ⟨bound, read⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) w B j
      (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
    have hv := validSelection valid.encoded B (inst.decodeStraddle sheets) (routes inst)
      j ⟨_, bound⟩ read (zero 1 j)
    obtain ⟨i, bc, _, lower, stored⟩ := valid.lists _ hv
    exact ⟨_, i, bc, rfl, lower, stored⟩
  have routing := realizes inst F128 _ B (inst.decodeStraddle sheets) hot
    (fun j => by obtain ⟨k, _, bc, addr, _, stored⟩ := selected j; exact ⟨k, bc, addr, stored⟩)
    (baseLoads inst sheets ordinary records)
  have lanes := (residualsIff routing records).mp zero
  obtain ⟨C, embed, holds⟩ := lanes
  cases boolBits_eq_of_embed (b₁ := B) embed
  obtain ⟨_, _, es, checked⟩ := records
  cases boolBits_eq_of_embed (b₁ := B) es
  have low := (windowFields inst).1
  refine ⟨ordinary, valid.programAligned, by have := valid.dims.ram.2; omega,
    hot, low.symm ▸ valid.encoded, low.symm ▸ valid.lists, baseReads hot selected, ?_, ?_,
    final, ?_, checked, fun n _ => baseScan valid hot n⟩
  · intro j b
    rw [Run.Sound.regVal_eq_regAt]
    exact zeroRegister ordinary hot selected holds b j.val j.isLt.le
  · intro b
    have mapped : traceBits (shape := shape) sheets = Tables.mapTable Tables.bitHom (boolTable B) :=
      Tables.embed_eq_mapTable B
    apply Run.Sound.bitHom_injective (F := F128)
    rw [← Tables.pc_map, ← mapped, Tables.map_wordBit, entry]
  · intro j
    rw [low]
    exact (Lane.holds_witness_iff _).mp (holds j)

/-- The lifted Sail prefix ends exactly at the least halted state used by replay. -/
private theorem firstPrefix
    (trace : Run.TraceRuns inst.source (machineWindow inst) (publicRows inst) inst.statement.panic
      (extractedTrace inst sheets))
    (last : (extractedTrace inst sheets (Fin.last _)).pc = (publicRows inst).final)
    (kept : Rv64i.RunKeeps inst.source (machineWindow inst) (2 ^ shape.logT)
      (Run.initialState (publicRows inst)) (ProtectedWord inst.base.protectedWords)) :
    replay inst sheets ≤ 2 ^ shape.logT ∧
    haltPc inst (replay inst sheets) = inst.finalPc ∧
    ∃ states, ReplayedBy inst sheets states ∧ AdmissibleRun inst (replay inst sheets) states := by
  classical
  have rep := (atDimensions inst (fun window rows =>
    Rv64i.Represents inst.source (ramImage inst.base) window (Run.initialState rows)
      (sailInit inst))).mpr (represents_sailInit shape inst)
  rw [← trace.initial] at rep
  have cover := (atDimensions inst (fun window _ =>
    ∀ k, Rv64i.CodeWord inst.source window k → ProtectedWord inst.base.protectedWords k)).mpr
    (source_rows_and_code_protected shape inst).2.2.2
  obtain ⟨n, hn, states, start, sail, reps, before⟩ :=
    lift_trace trace (Nat.two_pow_pos _) last cover kept rep
  have lifted := (atDimensions inst (fun window rows => AdmissibleSailRun inst.source
    (ramImage inst.base) window rows inst.statement.panic (ProtectedWord inst.base.protectedWords)
      n states)).mp sail
  have execution := (admissibleRun_iff_machine shape inst n states).mpr ⟨start, lifted⟩
  have halted : Halted inst.source (extractedTrace inst sheets ⟨n, Nat.lt_succ_of_le hn⟩) := by
    have pc := Option.some.inj ((reps (Fin.last n)).pc.symm.trans sail.halts.1)
    change (extractedTrace inst sheets ⟨n, Nat.lt_succ_of_le hn⟩).pc =
      (publicRows inst).final at pc
    rw [Halted, pc]
    exact ⟨sail.halts.2.1, _, sail.halts.2.2, by cases inst.statement.panic <;> rfl⟩
  have found : ∃ m, ∃ hm : m < 2 ^ shape.logT + 1,
      Halted inst.source (extractedTrace inst sheets ⟨m, hm⟩) :=
    ⟨n, Nat.lt_succ_of_le hn, halted⟩
  have same : replay inst sheets = n := by
    rw [replay, dite_eq_left found]
    refine le_antisymm (Nat.find_min' found ⟨_, halted⟩) (le_of_not_gt fun lt => ?_)
    exact before ⟨_, Nat.lt_succ_of_lt lt⟩ lt (Nat.find_spec found).2
  subst n
  exact ⟨hn, execution.2, states, fun i _ => reps i, execution.1⟩

/-- Base cycles implement ordinary steps, and any stepping trace lifts to its first Sail halt. -/
theorem baseExtraction : FamilyExtracts .base := by
  intro shape inst sheets
  constructor
  · intro base records _ j family
    have rows := baseRows inst sheets base records
    unfold cycleFamily extractedTrace Constraints.Run.extract traceBits at family
    unfold StepsAt extractedTrace Constraints.Run.extract traceBits
    rw [Run.Sound.boolOf_embed] at family ⊢
    apply rows.step_eq j
    intro i fetch
    simp only [Fin.val_castSucc, fetch, Option.map_some, Option.getD_some] at family
    cases mul : i.inM <;> cases access : i.isAccess <;>
      simp [Family.ofInstr, mul, access] at family ⊢
  · intro base _ steps
    obtain ⟨_, chunks, _, outputs, protect, final⟩ := base
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    have hot := hot_of_embed B _ (fun _ _ => rfl) chunks
    unfold StepsAt extractedTrace Constraints.Run.extract traceBits at steps
    rw [Run.Sound.boolOf_embed] at steps
    have facts := baseTrace (w := machineWindow inst) (F := F128) (selectedRows inst).2 hot
      outputs protect final steps
    refine firstPrefix inst sheets ?_ ?_ facts.2.2
    · unfold extractedTrace Constraints.Run.extract traceBits
      rw [Run.Sound.boolOf_embed]
      exact facts.1
    · unfold extractedTrace Constraints.Run.extract traceBits
      rw [Run.Sound.boolOf_embed]
      exact facts.2.1

end BinaryJoltQed.Piop.Composition.Configured
