import BinaryJoltQed.Machine.Run.Proofs.History
import BinaryJoltQed.Machine.Run.Proofs.Traces

/-!
# Configured extraction from the Boolean rows and the record-aware RAM scan

The Boolean rows determine a machine trace whose protected words stay constant throughout
the RAM scan.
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

/-- The fields needed for execution, transferred to the same Boolean table. -/
private structure Checked (cfg : Configuration) (widths : ChunkWidths)
    (B : Fin (2 ^ logT) → Fin 256 → Bool) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (w : Window (2 ^ logKRam widths))
    (prog : Program) (panic : Bool) : Prop where
  lines : cfg.ZicclsmLines
  misaligned : w.zicclsm = true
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
  integer : ∀ j, Configured.IntegerRecord (laneRow cfg B widths pub j) (laneBase records B widths pub j)
  checked : ∀ j, StraddleObligations cfg (tableState records B widths pub j)
    (laneRow cfg B widths pub j) (laneBase records B widths pub j) (laneParts B widths j) records j.val
  ram : ∀ n ≤ 2 ^ logT, (stateAt cfg widths B records pub n).ram = scanRam B widths records pub n

namespace Checked

variable (h : Checked cfg widths B records pub w prog panic)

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

/-- The final selector recovers the unique halt instruction even in the M catalogue. -/
private theorem halt : prog pub.final = some (BinaryJoltQed.Run.haltInstr panic) := by
  obtain ⟨fits, f, hf, valid, ⟨q₀, hq₀, hv₀⟩, _⟩ := h.final
  obtain ⟨i, bc, hi, lower, stored⟩ := h.lists f valid
  obtain ⟨q, v, hq, hv, sel⟩ := stored.variant
  have eq : q₀ = q := by simpa using (sel q₀).symm.trans hq₀
  subst q₀
  have variant : bc.variant = some (Protocol.haltVariant panic) := hv.trans (hq.symm.trans hv₀)
  have same : (rowOf w.lowestAddress (pub.pc f) i).variant = bc.variant := by
    unfold Configured.lower at lower
    split at lower
    · contradiction
    cases i <;> cases lower <;> rfl
  rw [← PublicRows.pc_finalRow fits hf, hi, Run.Sound.eq_haltInstr_of_variant (same.trans variant)]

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

/-- The configured cycle theorem and the record fold identify the very same successor. -/
private theorem step_eq (j : Fin (2 ^ logT)) :
    step prog w (stateAt cfg widths B records pub j.val) =
      some (stateAt cfg widths B records pub (j.val + 1)) := by
  obtain ⟨i, hf, lower, _⟩ := h.fetch j
  rw [← (h.history _ j.isLt.le).1] at hf lower
  have ob := h.obligations j
  have mem : (tableState records B widths pub j).ram = (stateAt cfg widths B records pub j.val).ram := by
    rw [h.ram _ j.isLt.le]
    exact funext fun k => (scan_agrees_with_history B widths records pub h.hot).1 k j
  have checked := move_records (h.checked j) mem (next := laneBase records B widths pub j) rfl
  have machine := Configured.cycle_sound_zicclsm cfg h.lines.2 prog h.aligned w h.misaligned
    _ i hf _ lower _ _ ob (h.lane j) (h.integer j) records j.val checked
  have eq := extraction_step_eq cfg h.lines.2 prog w _ i hf _ lower _ _ ob (h.lane j) records j.val checked
  rw [machine, ← eq, stateAt, dite_eq_left j.isLt]
  simp only [cycleState, Run.Sound.stateBase_eq ob
    (wordOf fun b => Protocol.Tables.nextPC widths (boolTable B) pub b j) rfl rfl rfl]

end Checked

variable {F : Type} [Field F] [CharP F 2] [DecidableEq F]
  {bits : Fin (2 ^ logT) → Fin 256 → F} {routes : ConfiguredRoutes cfg}

/-- The common Boolean embedding supplies the execution invariant and the masked final RAM. -/
theorem extract_trace (mask : cfg.mask = 3) (flag : w.zicclsm = cfg.zicclsm)
    (sound : SoundPremises cfg widths bits records pub w.lowestAddress routes panic prog) :
    BinaryJoltQed.Run.TraceRuns prog w pub panic (extract cfg widths bits records pub) ∧
      (extract cfg widths bits records pub (Fin.last _)).pc = pub.final := by
  obtain ⟨_, _, eq⟩ := sound.constraints
  obtain ⟨B, embed, lanes⟩ := eq.laneRows
  obtain ⟨C, ec, integer⟩ := eq.integerRecords
  obtain ⟨_, D, ed, checked⟩ := eq.straddleRecords
  cases embedded_unique embed ec
  cases embedded_unique embed ed
  have hot := hot_of_embed B widths embed eq.chunksOneHot
  have embedded : bits = fun j c => ofBool (B j c) := funext fun j => funext (embed j)
  have mapped : bits = mapTable bitHom (boolTable B) :=
    embedded.trans (Protocol.Tables.embed_eq_mapTable B)
  have reads : Protocol.RegisterReads widths (boolTable B) pub := by
    rw [Protocol.registerReads_iff_oneHot]
    intro j
    obtain ⟨a, b, d, ha, hb, hd, _⟩ := eq.registerReads j
    refine ⟨a, b, d, fun u => bitHom_injective (F := F) ?_,
      fun u => bitHom_injective (F := F) ?_, fun u => bitHom_injective (F := F) ?_⟩
    · rw [← Protocol.Tables.rs1Ra_map, ← mapped, ha, Protocol.Tables.map_indicator]
    · rw [← Protocol.Tables.rs2Ra_map, ← mapped, hb, Protocol.Tables.map_indicator]
    · rw [← Protocol.Tables.rdWa_map, ← mapped, hd, Protocol.Tables.map_indicator]
  have back : BinaryJoltQed.Run.boolOf bits = B := by rw [embedded, Run.Sound.boolOf_embed]
  have lines := lines_of_three mask
  have h : Checked cfg widths B records pub w prog panic := by
    refine ⟨lines, flag.trans lines.1, sound.aligned, by have := sound.dims.ram.2; omega,
      hot, sound.encoded, sound.lists, reads, ?_, ?_, eq.finalRow,
      fun j => (Lane.holds_witness_iff _).mp (lanes j), integer, checked, ?_⟩
    · intro j i
      apply bitHom_injective (F := F)
      rw [← Protocol.Tables.regVal_map, ← mapped, (eq.registerWrite j).1, map_zero]
    · intro i
      apply bitHom_injective (F := F)
      rw [← Protocol.Tables.pc_map, ← mapped, Protocol.Tables.map_wordBit, eq.entryPc]
    · intro n hn
      have scan := scan_agrees_with_extract F cfg logT widths bits B records pub _ routes panic prog
        sound embed ⟨n, Nat.lt_succ_of_le hn⟩
      simpa only [extract, back] using scan
  have last : (stateAt cfg widths B records pub (2 ^ logT)).pc = pub.final := by
    rw [(h.history _ le_rfl).1]
    simp [pcAt]
  unfold extract
  rw [back]
  refine ⟨⟨rfl, h.step_eq, ?_, ?_⟩, last⟩
  · rw [Fin.val_last, last, h.halt]
  intro k hk
  rw [Fin.val_last, h.ram _ le_rfl, ← Protocol.wordOf_wordBit (scanRam B widths records pub (2 ^ logT) k)]
  apply wordOf_eq_of_bits
  intro i
  apply bitHom_injective (F := F)
  have out := eq.outputs k i
  rw [embedded, scan_final_bits hot] at out
  simp only [Protocol.Tables.map_wordBit]
  simpa [Protocol.Tables.ioMask, hk, Protocol.Tables.valIo, Protocol.Tables.ofBool,
    CharTwo.add_eq_zero] using out

/-- Each protected word is constant along the extracted scan. -/
theorem extract_keeps (trace : BinaryJoltQed.Run.TraceRuns prog w pub panic
    (extract cfg widths bits records pub)) {ws : List (ℕ × ℕ)}
    (sound : SoundPremises cfg widths bits records pub w.lowestAddress routes panic prog)
    (protect : ProtectionHolds widths bits records pub ws) :
    RunKeeps prog w (2 ^ logT) (Run.initialState pub) (Protocol.ProtectedWord ws) := by
  obtain ⟨_, _, eq⟩ := sound.constraints
  obtain ⟨B, embed, _⟩ := eq.laneRows
  have hot := hot_of_embed B widths embed eq.chunksOneHot
  rw [show bits = fun j c => ofBool (B j c) from funext fun j => funext (embed j)] at protect
  have zero := (protection_iff F hot ws).mp protect
  have ram := scan_agrees_with_extract F cfg logT widths bits B records pub _ routes panic prog
    sound embed
  intro m hm u v before hs k hk
  let j : Fin (2 ^ logT) := ⟨m, hm⟩
  have reached := Run.Sail.run_prefix trace j.castSucc
  rw [trace.initial] at reached
  obtain rfl := Option.some.inj (reached.symm.trans before)
  obtain rfl := Option.some.inj ((trace.steps j).symm.trans hs)
  rw [ram, ram, Fin.val_succ, Fin.val_castSucc, scan_step, (zero j k hk).1, (zero j k hk).2]
  simp

end BinaryJoltQed.Machine.Run
