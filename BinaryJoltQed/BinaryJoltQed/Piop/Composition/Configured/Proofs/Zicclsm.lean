import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Parity
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
import BinaryJoltQed.Spec.Proofs.Statements

/-!
# Obligations of the Zicclsm family

The Zicclsm family covers the alignment policy, crossing parity, the load and store links,
two-word reads and protection of crossing writes. Without Zicclsm every access is aligned and
no crossing family has slots.

## Main results

* `zicclsm_encodes` and `zicclsm_extracts` relate accesses and crossing records.
* `zicclsm_disabled` removes the records from RV64I and RV64IM.
* `zicclsm_placed` fits the honest crossing records in their slots.
* `zicclsm_batches_sound` covers the port batches.
* `zicclsm_ledger` identifies the crossing rows of the ledger and removes them without Zicclsm.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec Protocol Verifier.Transcript Ledger MachineProof

variable {shape : Shape}

/-- Admission rules out the expansion rows in both alignment modes. -/
private theorem noExpansion (inst : Instance shape) : shape.configuration.ap = false := by
  have scope : shape.configuration.InScope = true := inst.admitted.validRegistration.1
  simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
  simp [Bytecode.Configuration.ap_eq, scope.1.1.2, scope.1.2, scope.2]

-- CHECK: crates/binary-jolt-verifier/src/statement/straddle.rs::straddle_geometry
/-- Without Zicclsm an admitted shape has no crossing slots and no port batches. -/
theorem zicclsm_disabled : FamilyDisabled .zicclsm := by
  intro shape inst off
  have absent (f : Reduce.Ports.StraddleFamily) :
      (Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied f = false := by
    cases h : (Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied f with
    | false => rfl
    | true => exact False.elim (Bool.false_ne_true (off.symm.trans (straddle_enabled inst f h)))
  have zero (f : Spec.StraddleFamily) : inst.header.familySlots f = 0 := by
    have h := absent f.port
    unfold Reduce.Ports.PortGeometry.ofAdmitted at h
    rw [(acceptedFields inst).1] at h
    change (inst.header.familySlots f.port.headerFamily != 0) = false at h
    rw [show f.port.headerFamily = f by cases f <;> rfl] at h
    simpa using h
  refine ⟨?_, zero, ?_, ?_⟩
  · have empty (f : Spec.StraddleFamily) : shape.records.capacityOf f.recordType = 0 := zero f
    simp [occupiedStraddles, empty]
  · simp [Reduce.Ports.occupiedFamilies, absent]
  · intro sheets
    simp [Instance.decodeStraddle, Spec.StraddleFamily.all, zero]

/-- With no slots the decoded list is empty and the configured crossing bit is clear. -/
private theorem disabledChecks (inst : Instance shape) (sheets : Witness shape)
    (off : shape.configuration.zicclsm = false) : StraddleIdentities inst sheets := by
  unfold StraddleIdentities
  rw [(zicclsm_disabled shape inst off).2.2.2 sheets]
  refine ⟨by simp, sheets ⟨0, Nat.two_pow_pos _⟩, fun _ _ => rfl, fun j => ⟨?_, ?_⟩⟩
  · simp only [Bytecode.BytecodeRow.crosses_word_eq, Rv64i.StraddleRecord.recordsAt]
    cases (Constraints.Run.laneRow shape.configuration (sheets ⟨0, Nat.two_pow_pos _⟩)
      inst.admitted.widths (publicRows inst) j).accessWidth <;> simp [off]
  · simp [Rv64i.StraddleRecord.recordsAt]

-- CHECK: crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records
/-- On every honest table of a run, the crossing records agree with the native rows at their
cycles. -/
theorem zicclsm_encodes : FamilyEncodes .zicclsm := by
  intro shape inst steps sheets run header table
  cases enabled : shape.configuration.zicclsm with
  | false => exact disabledChecks inst sheets enabled
  | true =>
    have input : HonestProverInput inst sheets :=
      ⟨steps, run, header, traceExponent_of_witness inst sheets, table⟩
    obtain ⟨_, _, capacity, _, prem, _⟩ := input.padded
    obtain ⟨_, _, encoding, agree⟩ := input.projected
    have realize := realizes inst
    rw [← (windowFields inst).1] at realize
    have absent : (routes inst).straddleLoad = false →
        Constraints.Run.crossingCount inst.source (machineWindow inst)
          (Run.initialState (publicRows inst)) (2 ^ shape.logT) .load = 0 := by
      intro off
      have empty : ¬0 < inst.header.familySlots .load := of_decide_eq_false off
      exact Nat.eq_zero_of_le_zero ((capacity .load).trans (Nat.le_of_not_gt empty))
    have checks := Machine.Run.Replay.equations ⟨enabled, noExpansion inst⟩ prem encoding
      F128 realize absent 0
    exact (agree.equations checks).straddleRecords

namespace AccessProof

open Constraints.Run
open Rv64i (Instr Word StraddleRecord rowOf)
open Bytecode (Configuration BytecodeRow BaseWords SourceParts stores)
open Tables (logKRam logKBytecode PublicRows ofBool)
open private discard_result from BinaryJoltQed.Constraints.Run.Proofs.Registers
open private lower_of_base_instruction cycleRelation_m_iff from BinaryJoltQed.Cycle.M
open private validSelection loadsAdmitted from BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries

/-- On a non-store row the decoded destination equation enforces a discarded write. -/
private theorem discardedWrite {cfg : Configuration} (ordinary : cfg.ap = false)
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
        rw [((Rv64i.load_decoded ..).mp decoded).2.1, ite_eq_left dest]
    | store => simp at notStore
    | _ => contradiction

section Registers

open Run.Sound (regAt regAt_succ regAt_zero regVal_eq_regAt)
variable {T : ℕ} {w : Layout.ChunkWidths} {pub : PublicRows (logKRam w) (logKBytecode w)}
  {cfg : Configuration} {low : Word} {rs : List StraddleRecord}
  {B : Fin T → Fin 256 → Bool}

/-- The register scan starts at zero. Each write to x0 is gated off or has zero result. -/
private theorem zeroHistory (ordinary : cfg.ap = false) (hot : Machine.Run.Hot w B)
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
        have value := discardedWrite ordinary lower (laneParts_pos_lt B w j) lane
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

end Registers

open Machine.Run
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

/-- History and routing facts shared by all accesses, independent of the M records. -/
private structure AccessTrace (cfg : Configuration) (widths : ChunkWidths)
    (B : Fin (2 ^ logT) → Fin 256 → Bool) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (w : Window (2 ^ logKRam widths))
    (prog : Program) (panic : Bool) : Prop where
  ordinary : cfg.ap = false
  flag : w.zicclsm = cfg.zicclsm
  aligned : prog.Aligned
  ramBound : logKRam widths ≤ 64
  hot : Hot widths B
  encoded : Protocol.Configured.RowsEncoded cfg w.lowestAddress pub
  lists : ListsProgram cfg prog w.lowestAddress pub
  reads : Protocol.RegisterReads widths (boolTable B) pub
  zero : ∀ j i, Protocol.Tables.regVal widths (boolTable B) pub 0 i j = 0
  entry : Protocol.EntryPc widths (boolTable B) pub
  final : FinalRowHalts cfg widths pub panic
  lane : ∀ j, Lane.CycleRelation (Rv64i.Configured.laneWords cfg w.lowestAddress
    (laneRow cfg B widths pub j) (laneBase records B widths pub j) (laneParts B widths j))
  checked : ∀ j, StraddleObligations cfg (tableState records B widths pub j)
    (laneRow cfg B widths pub j) (laneBase records B widths pub j) (laneParts B widths j) records j.val
  ram : ∀ n ≤ 2 ^ logT, (stateAt cfg widths B records pub n).ram = scanRam B widths records pub n

namespace AccessTrace

variable (h : AccessTrace cfg widths B records pub w prog panic)

include h

/-- Invalid rows have no variant, which contradicts the lane relation. -/
private theorem fetch (j : Fin (2 ^ logT)) :
    ∃ i, prog (pcAt widths B pub j.val) = some i ∧
      Rv64i.Configured.lower cfg w.lowestAddress (pcAt widths B pub j.val) i =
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
      simp only [Constraints.Run.laneRow, zero, show Protocol.selected (fun _ : Fin (2 ^ 6) => (0 : ZMod 2)) =
        Option.none by decide]
      rfl
    have rel := (Rv64i.Configured.laneWords_relation _ _ _ _ _ (Protocol.laneParts_pos_lt B widths j)).mp
      (h.lane j)
    unfold Rv64i.Configured.DecodedRelation at rel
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
    unfold Rv64i.Configured.lower at lower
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
private theorem accessStep (j : Fin (2 ^ logT))
    (access : ((prog (stateAt cfg widths B records pub j.val).pc).map Family.ofInstr).getD
      .base = .zicclsm) :
    step prog w (stateAt cfg widths B records pub j.val) =
      some (stateAt cfg widths B records pub (j.val + 1)) := by
  obtain ⟨i, hf, lower, _⟩ := h.fetch j
  rw [← (h.history _ j.isLt.le).1] at hf lower
  have ob := h.obligations j
  have mem : (tableState records B widths pub j).ram = (stateAt cfg widths B records pub j.val).ram := by
    rw [h.ram _ j.isLt.le]
    exact funext fun k => (scan_agrees_with_history B widths records pub h.hot).1 k j
  have checked := move_records (h.checked j) mem (next := laneBase records B widths pub j) rfl
  have base : i.inM = false := by
    cases mul : i.inM
    · rfl
    · simp [hf, Family.ofInstr, mul] at access
  have mode := lower_of_base_instruction cfg w.lowestAddress
    (stateAt cfg widths B records pub j.val).pc i base
  have integer : Rv64i.Configured.IntegerRecord (laneRow cfg B widths pub j)
      (laneBase records B widths pub j) := by
    rw [Option.some.inj (lower.symm.trans mode.1)]
    simp [Rv64i.Configured.IntegerRecord, mode.2]
  have eq := extraction_step_eq cfg h.ordinary prog w _ i hf _ lower _ _ ob (h.lane j) records j.val checked
  have machine : step prog w (stateAt cfg widths B records pub j.val) =
      some (Rv64i.Configured.postWithRecord (stateAt cfg widths B records pub j.val)
        (laneRow cfg B widths pub j) (laneBase records B widths pub j) (laneParts B widths j) ob.ramIndex
        (StraddleRecord.recordsAt records j.val).head?) := by
    cases enabled : cfg.zicclsm with
    | true =>
      exact Rv64i.Configured.cycle_sound_zicclsm cfg h.ordinary prog h.aligned w
        (h.flag.trans enabled) _ i hf _ lower _ _ ob (h.lane j) integer records j.val checked
    | false =>
      have accessRow : i.isAccess = true := by simpa [hf, Family.ofInstr, base] using access
      have empty := Rv64i.Configured.records_eq_nil_of_base_access
        (state := stateAt cfg widths B records pub j.val) (records := records) (cycle := j.val)
        (base := laneBase records B widths pub j) (parts := laneParts B widths j)
        ⟨enabled, h.ordinary⟩
        w.lowestAddress (stateAt cfg widths B records pub j.val).pc i accessRow
      rw [Option.some.inj (mode.1.symm.trans lower)] at empty
      rw [empty ((Rv64i.Configured.laneWords_relation _ _ _ _ _ ob.pos).mp (h.lane j)) checked]
      exact Rv64i.Configured.cycle_sound_rv64im cfg ⟨enabled, h.ordinary⟩ prog h.aligned w
        _ i hf _ lower _ _ ob (h.lane j) integer
  rw [machine, ← eq, stateAt, dite_eq_left j.isLt]
  simp only [cycleState, Run.Sound.stateBase_eq ob
    (wordOf fun b => Protocol.Tables.nextPC widths (boolTable B) pub b j) rfl rfl rfl]

end AccessTrace

/-- The RAM scan and extraction apply the same native and record increments at each step. -/
private theorem ramHistory (valid : ValidInstance cfg logT widths pub w.lowestAddress prog)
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

variable {inst : Instance shape} {sheets : Witness shape}

/-- The one-hot chunks and the first control equation select a stored program row. -/
private theorem selectedProgram (base : BaseIdentities inst sheets) :
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let w := inst.admitted.widths
    Selected shape.configuration inst.base.lowestAddress.toBitVec w B (publicRows inst) := by
  exact selectedByLanes base.1 base.2.1

/-- Bit four of the packed lane equation is the crossing control column. -/
private theorem crossingZero {T : ℕ} (Z : Fin 448 → Fin T → F128) (j : Fin T)
    (bits : ∀ c, Tables.IsBit (Z c j))
    (zero : Tables.laneResidual Encoding.theta Z 4 j = 0) :
    Z ⟨crossingColumn, by decide⟩ j = 0 := by
  exact packedCrossing Z j bits zero

/-- The link and comparison checks must certify each live record, even at repeated cycles. -/
private def RecordsAgree (inst : Instance shape) (sheets : Witness shape) : Prop :=
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let w := inst.admitted.widths
  let rs := inst.decodeStraddle sheets
  let pub := publicRows inst
  ∀ r ∈ rs, ∃ j : Fin (2 ^ shape.logT), r.cycle = j.val ∧
    r.Agrees shape.configuration (tableState rs B w pub j)
      (Constraints.Run.laneRow shape.configuration B w pub j)
      (laneBase rs B w pub j) (laneParts B w j)

/-- The base residuals give parity independently of record agreement or load occupancy. -/
private theorem checksOfAgreement (base : BaseIdentities inst sheets)
    (on : shape.configuration.zicclsm = true) (linked : RecordsAgree inst sheets) :
    StraddleIdentities inst sheets := by
  exact checksOfCrossing ⟨base.1, base.2.1, linked⟩ on

/-- The base and crossing checks give the Boolean trace used by both alignment modes. -/
private theorem accessTrace (base : BaseIdentities inst sheets)
    (records : StraddleIdentities inst sheets) :
    AccessTrace shape.configuration inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩)
      (inst.decodeStraddle sheets) (publicRows inst) (machineWindow inst) inst.source
      inst.statement.panic := by
  have selected := selectedProgram base
  obtain ⟨zero, chunks, entry, _, _, final⟩ := base
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let w := inst.admitted.widths
  have hot : Machine.Run.Hot w B := hot_of_embed B w (fun _ _ => rfl) chunks
  have valid := (selectedRows inst).2
  have loads : CrossingLoadsAdmitted shape.configuration (routes inst).straddleLoad B
      w (publicRows inst) := by
    cases enabled : shape.configuration.zicclsm with
    | true => exact loadsAdmitted inst sheets ⟨enabled, noExpansion inst⟩ records
    | false =>
      intro _ j cross
      unfold crossingBit at cross
      rw [BytecodeRow.crosses_word_eq] at cross
      cases width : (Constraints.Run.laneRow shape.configuration B w (publicRows inst) j).accessWidth <;>
        simp [enabled, width] at cross
  have routing := realizes inst F128 _ B (inst.decodeStraddle sheets) hot
    (fun j => by obtain ⟨k, _, bc, addr, _, stored⟩ := selected j; exact ⟨k, bc, addr, stored⟩)
    loads
  obtain ⟨_, embed, holds⟩ := (residualsIff routing records).mp zero
  cases boolBits_eq_of_embed (b₁ := B) embed
  obtain ⟨_, _, embed, checked⟩ := records
  cases boolBits_eq_of_embed (b₁ := B) embed
  obtain ⟨low, flag⟩ := windowFields inst
  have indexed : ValidInstance shape.configuration shape.logT w (publicRows inst)
      (machineWindow inst).lowestAddress inst.source := by rw [low]; exact valid
  refine ⟨noExpansion inst, flag, valid.programAligned, by have := valid.dims.ram.2; omega,
    hot, indexed.encoded, indexed.lists, ?_, ?_, ?_, final, ?_, checked,
    fun n _ => ramHistory indexed hot n⟩
  · rw [registerReads_iff_oneHot]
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
  · intro j b
    rw [regVal_eq_regAt]
    exact zeroHistory (noExpansion inst) hot selected holds b j.val j.isLt.le
  · intro b
    apply Run.Sound.bitHom_injective (F := F128)
    rw [← Tables.pc_map, ← Tables.embed_eq_mapTable, Tables.map_wordBit]
    exact entry b
  · intro j
    rw [low]
    exact (Lane.holds_witness_iff _).mp (holds j)

open private countCovered from BinaryJoltQed.Piop.Composition.Proofs.Machine.Replay
open private record_family from BinaryJoltQed.Machine.Run.Proofs.Witness

/-- Every crossing of the extracted execution has a record with the right pointer and family. -/
private theorem covered (base : BaseIdentities inst sheets) (records : StraddleIdentities inst sheets)
    (steps : ∀ cycle, StepsAt inst sheets cycle) (enabled : shape.configuration.zicclsm = true)
    (fam : Constraints.Run.StraddleFamily) :
    crossingCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
      (2 ^ shape.logT) fam ≤ inst.header.familySlots (headerFamily fam) := by
  have h := accessTrace base records
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let state := stateAt shape.configuration inst.admitted.widths B
    (inst.decodeStraddle sheets) (publicRows inst)
  have transitions (j : Fin (2 ^ shape.logT)) :
      step inst.source (machineWindow inst) (state j.val) = some (state (j.val + 1)) := by
    have next := steps j
    unfold StepsAt extractedTrace Constraints.Run.extract traceBits at next
    rw [Run.Sound.boolOf_embed] at next
    exact next
  have reached (n : ℕ) (hn : n ≤ 2 ^ shape.logT) :
      run inst.source (machineWindow inst) n (Run.initialState (publicRows inst)) =
        some (state n) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [run_add_cycles, ih (Nat.le_of_succ_le hn), Option.bind_eq_bind, Option.bind_some,
        Rv64i.run, transitions ⟨n, hn⟩, Option.bind_eq_bind, Option.bind_some, Rv64i.run]
  refine le_trans ?_ (straddleBound inst sheets fam)
  unfold crossingCount
  apply countCovered _ _ StraddleRecord.cycle
  intro j hit
  obtain ⟨i, fetch, lower, _⟩ := h.fetch j
  rw [← (h.history _ j.isLt.le).1] at fetch lower
  obtain ⟨_, _, other, executed, _⟩ := (step_eq_some_iff ..).mp (transitions j)
  cases Option.some.inj (other.symm.trans fetch)
  have lines : shape.configuration.ZicclsmLines := ⟨enabled, h.ordinary⟩
  have cross := (crossing_spec lines lower (h.obligations j) (h.lane j) executed).1
  rw [reached _ j.isLt.le, Option.bind_some, fetch, Option.bind_some, cross,
    decide_eq_true_eq] at hit
  split at hit
  · rename_i crossing
    have parity := (h.checked j).parity
    rw [crossing] at parity
    obtain ⟨r, mem, ptr⟩ := recordOfOdd StraddleRecord.cycle
      (xs := inst.decodeStraddle sheets) (j := j.val) parity
    have agree := (h.checked j).agrees r (List.mem_filter.mpr ⟨mem, beq_iff_eq.mpr ptr⟩)
    have family := (record_family lines agree).trans (Option.some.inj hit)
    exact ⟨r, List.mem_filter.mpr ⟨mem, decide_eq_true family⟩, ptr⟩
  · contradiction

/-- All Sail representations of a replay have the same PCs and address registers. -/
private theorem replayCounts {a b : Fin (replay inst sheets + 1) → SailState}
    (bound : replay inst sheets ≤ 2 ^ shape.logT)
    (first : ReplayedBy inst sheets a) (second : ReplayedBy inst sheets b)
    (family : Spec.StraddleFamily) :
    straddleCount inst.source a family = straddleCount inst.source b family := by
  have same (j : Fin (replay inst sheets + 1)) :
      straddleFamilyOf inst.source (a j) = straddleFamilyOf inst.source (b j) := by
    have within := Nat.lt_of_lt_of_le j.isLt (Nat.succ_le_succ bound)
    have ha := first j within
    have hb := second j within
    have reads : accessOf (a j) = accessOf (b j) := by
      funext i
      cases i <;> simp [accessOf, registerValue ha, registerValue hb]
    simp only [straddleFamilyOf, fetchedInstruction, sailPc, ha.pc, hb.pc, reads]
  simp only [straddleCount, same]

end AccessProof

open AccessProof

-- CHECK: crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits
/-- The base and crossing claims make every load and store cycle of the extracted trace a
machine step under the configured alignment policy. On the replayed Sail states each crossing
family then fits its header slots. -/
theorem zicclsm_extracts : FamilyExtracts .zicclsm := by
  intro shape inst sheets
  constructor
  · intro base records _ cycle access
    unfold cycleFamily extractedTrace Constraints.Run.extract traceBits at access
    unfold StepsAt extractedTrace Constraints.Run.extract traceBits
    rw [Run.Sound.boolOf_embed] at access ⊢
    exact (accessTrace base records).accessStep cycle access
  · intro base records steps states represented family
    obtain ⟨bound, _, other, same, execution⟩ := (base_extracts shape inst sheets).2 base base steps
    obtain ⟨fam, rfl⟩ : ∃ fam, headerFamily fam = family := by
      cases family
      · exact ⟨.load, rfl⟩
      · exact ⟨.store, rfl⟩
    rw [replayCounts bound represented same]
    cases enabled : shape.configuration.zicclsm with
    | false =>
      rw [(crossingCensus execution bound fam).2.2 (by simp [enabled])]
      exact Nat.zero_le _
    | true =>
      rw [← (census inst execution bound).2 fam, (acceptedFields inst).1]
      exact covered base records steps enabled fam

section Placement

open Rv64i Bytecode Constraints.Run
open private clipped from BinaryJoltQed.Piop.Composition.Proofs.Machine.Cycles
open private Rv64i.Configured.lower_of_base_instruction from BinaryJoltQed.Cycle.M

/-- A produced record has the width of the fetched access and crosses at its byte offset. -/
private theorem producedAccess {K j : ℕ} {cfg : Configuration} {σ : State K}
    {row : BytecodeRow} {base : BaseWords} {parts : SourceParts} {r : StraddleRecord}
    (made : (straddleAt cfg j σ row base parts).map Subtype.val = some r) :
    row.accessKind cfg = some r.kind ∧ 8 < parts.pos.toNat % 8 + r.kind.width := by
  unfold straddleAt at made
  simp only [Option.bind_eq_bind] at made
  obtain ⟨value, found, rfl⟩ := Option.map_eq_some_iff.mp made
  obtain ⟨kind, selected, written⟩ := Option.bind_eq_some_iff.mp found
  split at written
  · rename_i crossing
    split at written
    · cases written
      exact ⟨selected, (of_decide_eq_true crossing).2⟩
    · contradiction
  · contradiction

/-- The crossing test in the record writer implies the machine's crossing test. -/
private theorem producedFamily {K j : ℕ} {cfg : Configuration} {w : Window K}
    {σ τ : State K} {instr : Instr} {row : BytecodeRow} {base : BaseWords} {raw : SourceParts}
    {r : StraddleRecord} (nonempty : 0 < K) (flag : w.zicclsm = cfg.zicclsm)
    (lower : Rv64i.Configured.lower cfg w.lowestAddress σ.pc instr = some row)
    (words : cycleWords nonempty w σ τ instr row = some (base, raw))
    (made : (straddleAt cfg j σ row base (match integerAt j instr base with
      | some recd => recd.val.fields.writeTo raw
      | none => raw)).map Subtype.val = some r) :
    crossingFamily w σ instr = some r.family := by
  obtain ⟨kind, cross⟩ := producedAccess made
  have width := BytecodeRow.width_of_access_kind kind
  cases access : instr.isAccess with
  | false =>
    rw [Rv64i.Configured.access_width_eq_none_of_lower_of_no_access lower access] at width
    contradiction
  | true =>
    have ordinary : instr.inM = false := by cases instr <;> first | rfl | contradiction
    rw [(Rv64i.Configured.lower_of_base_instruction _ _ _ _ ordinary).1] at lower
    cases lower
    cases instr with
    | load op rd a imm =>
      rw [load_access_width] at width
      have size : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
        cases op <;> simp [LoadOp.width]
      cases loc : w.locate (σ.read a + sext imm) op.width with
      | none => simp [cycleWords, loc] at words
      | some pair =>
        obtain ⟨idx, off⟩ := pair
        have lt := ((locate_spec w _ _ _ _ size).mp loc).2.1
        simp only [cycleWords, loc, Option.bind_eq_bind, Option.bind_some] at words
        cases words
        simp only [integerAt, activeMOp, Option.map_none, accessParts, BitVec.toNat_ofNat,
          ← Option.some.inj width] at cross
        have hit : 8 < off + op.width := by omega
        have on : cfg.zicclsm = true := by
          cases enabled : cfg.zicclsm with
          | true => rfl
          | false => exact False.elim (hit.not_ge
              (locate_contained w _ _ _ _ size (flag.trans enabled) loc).1)
        obtain ⟨k, eq, load, _⟩ := load_kind_of_crossing on w.lowestAddress σ.pc op rd a imm
          (offset := off) (by simp [straddles, lt, hit])
        rw [Option.some.inj (eq.symm.trans kind)] at load
        simp [crossingFamily, loc, hit, StraddleRecord.family, load]
    | store op src a imm =>
      rw [store_access_width] at width
      have size : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
        cases op <;> simp [StoreOp.width]
      cases loc : w.locate (σ.read a + sext imm) op.width with
      | none => simp [cycleWords, loc] at words
      | some pair =>
        obtain ⟨idx, off⟩ := pair
        have lt := ((locate_spec w _ _ _ _ size).mp loc).2.1
        simp only [cycleWords, loc, Option.bind_eq_bind, Option.bind_some] at words
        cases words
        simp only [integerAt, activeMOp, Option.map_none, accessParts, BitVec.toNat_ofNat,
          ← Option.some.inj width] at cross
        have hit : 8 < off + op.width := by omega
        rw [store_access_kind] at kind
        have store : r.kind.isStore = true := by rw [← Option.some.inj kind]; cases op <;> rfl
        simp [crossingFamily, loc, hit, StraddleRecord.family, store]
    | _ => contradiction

/-- Each record in the ordered list points to a distinct crossing in the padded execution. -/
private theorem honestCrossings (inst : Instance shape) (steps : ℕ) (relation : SailRelation inst steps)
    (fam : Constraints.Run.StraddleFamily) :
    ((honestStraddleRecords inst steps).filter fun r => r.family = fam).length ≤
      crossingCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) fam := by
  obtain ⟨_, reached, halt⟩ := machine_halt_of_sail_relation inst steps relation
  have aligned := (selectedRows inst).2.programAligned
  have order := straddle_family_order inst steps (headerFamily fam)
  have same (r : StraddleRecord) : (headerFamily r.family = headerFamily fam) ↔ r.family = fam := by
    cases fam <;> cases r.family <;> simp [headerFamily]
  simp only [same] at order
  have unique := (List.pairwise_map.mpr order : List.Pairwise (· < ·) _).imp Nat.ne_of_lt
  unfold crossingCount
  rw [← List.length_map (f := StraddleRecord.cycle), ← List.toFinset_card_of_nodup unique]
  refine (Finset.card_le_card ?_).trans (List.toFinset_card_le _)
  intro j member
  obtain ⟨r, mem, rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp member)
  obtain ⟨produced, family⟩ := List.mem_filter.mp mem
  obtain ⟨n, within, found⟩ := List.mem_filterMap.mp produced
  obtain ⟨recd, stepRecord, rfl⟩ := Option.map_eq_some_iff.mp found
  rw [recd.property]
  refine List.mem_toFinset.mpr (List.mem_filter.mpr ⟨within, decide_eq_true ?_⟩)
  obtain ⟨cycle, made, ports⟩ := Option.bind_eq_some_iff.mp stepRecord
  simp only [honestCycle, clipped aligned reached halt, Option.bind_eq_bind,
    Option.bind_eq_some_iff] at made
  obtain ⟨σ, before, instr, fetch, τ, _, row, lower, ⟨base, raw⟩, words, returned⟩ := made
  cases returned
  rw [before, Option.bind_some, fetch, Option.bind_some, ← of_decide_eq_true family]
  apply producedFamily (j := n) (Nat.two_pow_pos _) (windowFields inst).2 lower words
  exact congrArg (Option.map Subtype.val) ports

end Placement

-- CHECK: crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_counts
-- CHECK: crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round
/-- The honest header gives each crossing family enough slots for its honest records. -/
theorem zicclsm_placed : FamilyPlaced .zicclsm := by
  intro shape inst steps run header family
  obtain ⟨states, execution, _⟩ := run.run
  have counts := (census inst execution run.withinTrace).2 family
  have capacity := (counts_of_honestHeader shape inst steps states run.withinTrace
    execution header).2 family
  exact (honestCrossings inst steps run family).trans
    (counts.trans_le (capacity.1.symm.trans_le capacity.2))

open Interactive Interaction

/-- Follow the state for the first failed input condition, keeping the same local error. -/
private theorem soundByCases {spec : OracleProtocolSpec} {X : Type} {A B C : Set X}
    {accepts : X → OracleTranscript spec → Prop}
    {draw : QueryImpl (challengeSpec oracleRoles spec) ProbComp}
    {error : ChallengeNode oracleRoles spec → ENNReal}
    (left : rbrSoundnessUsing oracleRoles spec A accepts draw error)
    (right : rbrSoundnessUsing oracleRoles spec B accepts draw error)
    (combine : ∀ x ∈ A, x ∈ B → x ∈ C) :
    rbrSoundnessUsing oracleRoles spec C accepts draw error := by
  classical
  obtain ⟨first, firstBound⟩ := left
  obtain ⟨second, secondBound⟩ := right
  refine ⟨{
    toFun := fun path history x =>
      if x ∈ A then second.toFun path history x else first.toFun path history x
    emptyTranscript := ?_, proverMove := ?_, fullTranscript := ?_
  }, ?_⟩
  · intro x initial
    split at initial
    · exact combine x ‹x ∈ A› (second.emptyTranscript x initial)
    · exact False.elim (‹x ∉ A› (first.emptyTranscript x initial))
  · intro a next path history x
    by_cases h : x ∈ A
    · simpa only [h, ↓reduceIte] using second.proverMove path history x
    · simpa only [h, ↓reduceIte] using first.proverMove path history x
  · intro path history x
    by_cases h : x ∈ A
    · simpa only [h, ↓reduceIte] using second.fullTranscript path history x
    · simpa only [h, ↓reduceIte] using first.fullTranscript path history x
  · intro x outside
    by_cases h : x ∈ A
    · simpa only [h, ↓reduceIte] using secondBound x (fun b => outside (combine x h b))
    · simpa only [h, ↓reduceIte] using firstBound x h

-- CHECK: crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::set_straddle_presence
/-- The batches after the commitment check the crossing records. -/
theorem zicclsm_batches_sound : BatchesSound .zicclsm := by
  intro shape scope _
  refine sound_of_suffix shape scope (fun inst d => StraddleIdentities inst d) ?_
  intro inst d
  refine (crossing_facts inst scope d).mono fun facts => ?_
  cases on : shape.configuration.zicclsm with
  | false => exact disabledChecks inst d on
  | true => exact checksOfCrossing facts on

section LedgerRows

/-- This predicate selects exactly the crossing rows in the full ledger. -/
private def crossingRow (p : Phase) : Bool := decide (phaseFamily p = .zicclsm)

/-- No integer draw can be a crossing draw, regardless of its name or position. -/
private theorem dropInteger (b : Ledger.Batch) (l : ℕ) (ds : List Draw) (n : ℕ)
    (integer : b ∈ integerBatches) : (drawPhases b l ds n).filter crossingRow = [] := by
  simp [drawPhases, List.filter_map, Function.comp_def, crossingRow, phaseFamily, integer]

/-- Every Sum-check round has a name outside the crossing draw catalogue. -/
private theorem dropRounds (b : Ledger.Batch) (l : ℕ) (name : String) (ps : List Price)
    (other : name ∉ crossingDrawNames) :
    (roundPhases b l name ps).filter crossingRow = [] := by
  by_cases integer : b ∈ integerBatches <;>
    simp [roundPhases, List.filter_map, Function.comp_def, crossingRow, phaseFamily, other, integer]

/-- A batch with no selected phases contributes nothing for any list of layers. -/
private theorem emptyProjection {α β : Type} (xs : List α) :
    xs.flatMap (fun _ => ([] : List β)) = [] :=
  List.flatMap_eq_nil_iff.mpr fun _ _ => rfl

/-- Neither the arithmetic draws nor the exponent layers contribute any crossing rows. -/
private theorem dropFront (shape : Shape) :
    ((shape.bitzPlan.map fun plan =>
      arithmeticPhases (shape.header 0).integerCapacity plan ++ exponentPhases plan).getD []).filter
        crossingRow = [] := by
  cases shape.bitzPlan with
  | none => rfl
  | some plan =>
    simp (disch := decide) only [Option.map_some, Option.getD_some, arithmeticPhases,
      exponentPhases, List.filter_append, List.filter_flatMap,
      dropInteger, dropRounds, List.append_nil, emptyProjection]

/-- Native and bridge phases drop out, leaving only the three batches with port draws. -/
private theorem sharedRows (shape : Shape) (inputs : ScheduleInputs) :
    (ledger shape inputs).filter crossingRow =
      (drawPhases .routerCycles 0
        ((if inputs.link.isEmpty then [] else [groupDraw "router.cycles link" inputs.link]) ++
          [binaryDraw "router.cycles batching" 1])).filter crossingRow ++
      (drawPhases .memoryRead 0
        (memoryReadDraws (BaseParameters.ofShape shape) inputs.reads ++
          [binaryDraw "memory.read batching" 1])).filter crossingRow ++
      (drawPhases .memoryBytecode 0
        ([binaryDraw "memory.bytecode folding" 1] ++
          (if inputs.ports.isEmpty then [] else [groupDraw "reduce.ports parameters" inputs.ports]) ++
          [binaryDraw "memory.bytecode batching" 1])).filter crossingRow := by
  have sparse : (sparseProloguePhases inputs).filter crossingRow = [] := by
    unfold sparseProloguePhases
    split
    · rfl
    · exact dropInteger _ _ _ _ (by decide)
  have coverage (bridge : BridgePlan) : (coveragePhases bridge).filter crossingRow = [] := by
    unfold coveragePhases
    split <;> simp (disch := decide) only [List.filter_append, dropInteger, List.filter_nil,
      List.append_nil]
  have columns : ((inputs.openColumnRounds.map openColumnsPhases).getD []).filter
      crossingRow = [] := by
    cases inputs.openColumnRounds with
    | none => rfl
    | some n =>
      simp (disch := decide) only [Option.map_some, Option.getD_some, openColumnsPhases,
        List.filter_append, dropRounds, List.append_nil]
      rfl
  simp (disch := decide) only [ledger, List.filter_append, dropFront, sparse, columns,
    List.filter_flatMap, coverage, pointerCertificatePhases,
    spartanOuterPhases, routerSlotsPhases, routerCyclesPhases, memoryReadPhases,
    memoryValuePhases, memoryBytecodePhases, reduceCyclesPhases, hostedRoundPhases,
    dropInteger, dropRounds, emptyProjection, List.append_nil, List.nil_append]
  have value : (drawPhases .memoryValue 0
      [binaryDraw "memory.value coefficients" 1, binaryDraw "memory.value batching" 1]).filter
        crossingRow = [] := rfl
  have reduce : (drawPhases .reduceCycles 0
      [binaryDraw "reduce.cycles folding" 1, binaryDraw "reduce.cycles batching" 1]).filter
        crossingRow = [] := rfl
  rw [value, List.append_nil, reduce, List.append_nil]
  rfl

/-- Each comparison keeps its original index, and only the final batching draw drops out. -/
private theorem readRows (comparisons : List (List ChallengeGroup)) (n : ℕ)
    (tail : List Draw) (last : (drawPhases .memoryRead 0
      (tail ++ [binaryDraw "memory.read batching" 1]) (n + comparisons.length)).filter crossingRow =
        drawPhases .memoryRead 0 tail (n + comparisons.length)) :
    (drawPhases .memoryRead 0 (comparisons.map (groupDraw "memory.read comparison") ++
      tail ++ [binaryDraw "memory.read batching" 1]) n).filter crossingRow =
        drawPhases .memoryRead 0
          (comparisons.map (groupDraw "memory.read comparison") ++ tail) n := by
  induction comparisons generalizing n with
  | nil => exact last
  | cons first rest ih =>
    have step := ih (n + 1) (by simpa [Nat.add_assoc, Nat.add_comm 1] using last)
    exact congrArg (List.cons (⟨⟨.memoryRead, 0, .draw n⟩, "memory.read comparison",
      .binary (phaseLoss first)⟩ : Phase)) step

/-- Each occupied family contributes link coefficients, port parameters and a read comparison. -/
private theorem crossingRows (shape : Shape) : familyRows shape .zicclsm = crossingPhases shape := by
  unfold familyRows
  rw [show (fun phase => decide (phaseFamily phase = .zicclsm)) = crossingRow from rfl,
    sharedRows]
  cases families : occupiedStraddles shape with
  | nil =>
    simp only [ScheduleInputs.ofShape, crossingPhases, straddleReads, families]
    rfl
  | cons family rest =>
    simp only [ScheduleInputs.ofShape, crossingPhases, straddleReads, families]
    have ports : (parameterGroups ((family :: rest).map fun f =>
        straddleParameters shape f.1 f.2)).isEmpty = false := by
      simp [parameterGroups, List.zipIdx_cons, straddleParameters, group, GroupKind.len]
    have protect : (ramProtectGroups ((family :: rest).any fun f => f.1 == .store)
        shape.logKRam.toNat (family :: rest).length).isEmpty = false := by
      simp [ramProtectGroups, group, GroupKind.len]
    simp only [ports, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, memoryReadDraws,
      List.isEmpty_map, protect, List.append_assoc, List.map_map, Function.comp_def]
    let comparisons := (family :: rest).map fun f => comparisonGroups 1 f.2 1
    let groups := ramProtectGroups ((family :: rest).any fun f => f.1 == .store)
      shape.logKRam.toNat (family :: rest).length
    have reads := readRows comparisons 1
      [binaryDraw "memory.read register-read coefficients" 1,
       groupDraw "memory.read RamProtect" groups] (by rfl)
    simp only [comparisons, List.map_map, Function.comp_def, List.append_assoc] at reads
    refine congrArg₂ List.append rfl (congrArg₂ List.append ?_ rfl)
    exact congrArg (List.cons (⟨⟨.memoryRead, 0, .draw 0⟩, "memory.read output point",
      .binary shape.logKRam.toNat⟩ : Phase)) reads

end LedgerRows

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- The crossing rows of the ledger are the link, read comparison, protection and port parameter
draws. Without Zicclsm the ledger has none of them and no batch hosts a port member. -/
theorem zicclsm_ledger : FamilyLedger .zicclsm := by
  refine ⟨crossingRows, ?_⟩
  intro shape inst off
  have empty := (zicclsm_disabled shape inst off).1
  have hosted : (ScheduleInputs.ofShape shape).hosted = hostedWithoutCrossing shape := by
    funext batch
    cases batch <;> simp [ScheduleInputs.ofShape, hostedWithoutCrossing, empty]
  refine ⟨by simp [crossingRows, crossingPhases, empty], hosted, ?_⟩
  simp only [ledger, hosted]
  simp only [sparseProloguePhases, ScheduleInputs.ofShape, empty,
    phasesWithoutCrossing, openColumnPhases]
  by_cases openSheets : shape.placement.nativeLogSheets shape.logKBytecode shape.logKRam.toNat <
      shape.placement.logSheets <;> simp only [openSheets, ↓reduceIte] <;> rfl

end BinaryJoltQed.Piop.Composition.Configured
