import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace

/-!
# Native cycles in the four configurations

When the window requires alignment, every accepted access fits in a single word.
The prover then writes the native increment and produces no crossing record.
-/

namespace BinaryJoltQed.Piop.Composition.MachineProof

open Spec Rv64i Bytecode Constraints.Run
open Rv64i.Configured StraddleRecord
open private lower_of_base_instruction from BinaryJoltQed.Cycle.M
open private written Produced produced mulProduced collectedAt collectedBound clipped straddleProduced
  from BinaryJoltQed.Piop.Composition.Proofs.Machine.Cycles

variable {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
  {σ τ : State K} {i : Instr} {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}

/-- Expansion rows are disabled throughout the scope. -/
theorem noExpansion (scope : cfg.InScope = true) : cfg.ap = false :=
  Router.Slots.Routing.no_expansion cfg scope

/-- Alignment excludes both kinds of crossing in the execution census. -/
theorem noCrossingFamily (aligned : w.zicclsm = false) (state : State K) (instr : Instr) :
    crossingFamily w state instr = none := by
  cases instr with
  | load op rd a imm =>
    cases loc : w.locate (state.read a + sext imm) op.width with
    | none => simp [crossingFamily, loc]
    | some pair =>
      obtain ⟨idx, off⟩ := pair
      have inside := (locate_contained w _ _ idx off
        (by cases op <;> simp [LoadOp.width]) aligned loc).1
      simp [crossingFamily, loc, Nat.not_lt.mpr inside]
  | store op src a imm =>
    cases loc : w.locate (state.read a + sext imm) op.width with
    | none => simp [crossingFamily, loc]
    | some pair =>
      obtain ⟨idx, off⟩ := pair
      have inside := (locate_contained w _ _ idx off
        (by cases op <;> simp [StoreOp.width]) aligned loc).1
      simp [crossingFamily, loc, Nat.not_lt.mpr inside]
  | _ => rfl

/-- With the base lines the crossing indicator vanishes for every byte offset. -/
theorem crossingDisabled (disabled : cfg.zicclsm = false) (row : BytecodeRow) (off : ℕ) :
    row.crossesWord cfg off = false := by
  rw [BytecodeRow.crosses_word_eq]
  cases row.accessWidth <;> simp [disabled]

/-- A checked aligned row cannot make the record producer select a crossing. -/
private theorem noStraddleAt (lines : cfg.BaseLines) (j : ℕ)
    (lowered : lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts)) :
    straddleAt cfg j σ bc base parts = none := by
  cases kind : bc.accessKind cfg with
  | none => simp [straddleAt, kind]
  | some k =>
    have width := BytecodeRow.width_of_access_kind kind
    have inside : parts.pos.toNat % 8 + k.width ≤ 8 := by
      cases access : i.isAccess with
      | false =>
        rw [access_width_eq_none_of_lower_of_no_access lowered access] at width
        contradiction
      | true =>
        have ordinary : i.inM = false := by cases i <;> first | rfl | contradiction
        rw [(lower_of_base_instruction _ _ _ _ ordinary).1] at lowered
        cases lowered
        have decoded := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane
        rw [decodedRelation_of_baseLines lines] at decoded
        cases i with
        | load op rd a imm =>
          rw [load_access_width, Option.some.injEq] at width
          rw [← width]
          exact aligned_access_contained (Nat.mod_lt _ (by decide))
            (by cases op <;> simp [LoadOp.width]) ((load_decoded ..).mp decoded).2.2.2
        | store op src a imm =>
          rw [store_access_width, Option.some.injEq] at width
          rw [← width]
          exact aligned_access_contained (Nat.mod_lt _ (by decide))
            (by cases op <;> simp [StoreOp.width]) ((store_decoded ..).mp decoded).2.2.2.2
        | _ => contradiction
    simp [straddleAt, kind, straddles, Nat.not_lt.mpr inside]

/-- A successful aligned load writes the destination difference from its unique RAM word. -/
private theorem alignedLoad (lines : cfg.BaseLines) (flag : w.zicclsm = false) (hK : 0 < K)
    (op : LoadOp) (rd a : Reg) (imm : BitVec 12) (j : ℕ)
    (executed : exec w (.load op rd a imm) σ = some τ) (listed : (prog τ.pc).isSome) :
    Produced cfg prog w hK σ τ (.load op rd a imm)
      (rowOf w.lowestAddress σ.pc (.load op rd a imm)) j := by
  cases loc : w.locate (σ.read a + sext imm) op.width with
  | none => simp [exec, loc] at executed
  | some pair =>
    obtain ⟨idx, off⟩ := pair
    have inside := (locate_contained w _ _ idx off
      (by cases op <;> simp [LoadOp.width]) flag loc).1
    obtain ⟨ob, lane, _⟩ := load_complete_honest prog w flag σ τ op rd a imm listed executed loc
    simp only [exec, loc, Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
      State.loadAt, ite_eq_left inside] at executed
    rw [← executed]
    let value : Word := if rd = 0 then 0 else op.extend (σ.ram idx >>> (8 * off))
    let b := accessBase σ (rowOf w.lowestAddress σ.pc (.load op rd a imm)) value idx
    let p := accessParts (b.rdPreValue ^^^ value) idx.val off
    refine ⟨b, p, [], ?_, ob, ?_, ?_, ?_⟩
    · simp only [cycleWords, loc, Option.bind_eq_bind, Option.bind_some, read_next, read_write]
      rfl
    · rw [laneWords_of_baseLines lines]
      exact lane
    · simp [IntegerRecord, rowOf, sourceRow]
    · exact ⟨by rw [crossingDisabled lines.1]; rfl, by simp [recordsAt]⟩

/-- An aligned store writes its whole difference in the native increment. -/
private theorem alignedStore (lines : cfg.BaseLines) (flag : w.zicclsm = false) (hK : 0 < K)
    (op : StoreOp) (src a : Reg) (imm : BitVec 12) (j : ℕ)
    (executed : exec w (.store op src a imm) σ = some τ) (listed : (prog τ.pc).isSome) :
    Produced cfg prog w hK σ τ (.store op src a imm)
      (rowOf w.lowestAddress σ.pc (.store op src a imm)) j := by
  cases loc : w.locate (σ.read a + sext imm) op.width with
  | none => simp [exec, loc] at executed
  | some pair =>
    obtain ⟨idx, off⟩ := pair
    have inside := (locate_contained w _ _ idx off
      (by cases op <;> simp [StoreOp.width]) flag loc).1
    obtain ⟨ob, lane, _⟩ := store_complete_honest prog w flag σ τ op src a imm listed executed loc
    simp only [exec, loc, Option.bind_eq_bind, Option.bind_some, ite_eq_left inside,
      Option.some.injEq] at executed
    rw [← executed]
    let b := accessBase σ (rowOf w.lowestAddress σ.pc (.store op src a imm)) (σ.read src) idx
    let p := accessParts (σ.ram idx ^^^ storeBytes (σ.ram idx) (σ.read src) op.width off) idx.val off
    refine ⟨b, p, [], ?_, ob, ?_, ?_, ?_⟩
    · simp [cycleWords, loc, inside, b, p]
    · rw [laneWords_of_baseLines lines]
      exact lane
    · simp [IntegerRecord, rowOf, sourceRow]
    · exact ⟨by rw [crossingDisabled lines.1]; rfl, by simp [recordsAt]⟩

/-- The two non-memory witness constructors compute the same words as the cycle producer. -/
private theorem ordinaryAligned (lines : cfg.BaseLines) (hK : 0 < K) (j : ℕ)
    (ordinary : i.inM = false) (noAccess : i.isAccess = false)
    (fetch : prog σ.pc = some i) (hs : step prog w σ = some τ) :
    Produced cfg prog w hK σ τ i (rowOf w.lowestAddress σ.pc i) j := by
  let row := rowOf w.lowestAddress σ.pc i
  let base := honestBase σ τ row hK
  obtain ⟨lowered, mode⟩ := lower_of_base_instruction cfg w.lowestAddress σ.pc i ordinary
  have width := access_width_eq_none_of_lower_of_no_access lowered noAccess
  have noM : activeMOp i = none := by cases i <;> first | rfl | contradiction
  have computed : cycleWords hK w σ τ i row =
      some (base, match shiftRoute i with
        | some (k, a, _, rd, imm) => shiftParts base (shiftPosition rd (k.amount (σ.read a ^^^ imm)))
        | none => honestParts w.lowestAddress i σ row base) := by
    cases i <;> first | contradiction | (simp only [cycleWords]; split <;> rename_i h <;> rw [h] <;> rfl)
  have witness : ∃ p, cycleWords hK w σ τ i row = some (base, p) ∧
      Obligations prog w σ row base p ∧ Lane.CycleRelation (Rv64i.laneWords w.lowestAddress row base p) := by
    rw [computed]
    rcases Instr.inS1_or_inS2_or_isAccess i ordinary with arithmetic | shift | access
    · have route : shiftRoute i = none := by
        cases i <;> try contradiction
        case' op op _ _ _ => cases op
        case' opW op _ _ _ => cases op
        all_goals first | rfl | contradiction
      rw [route]
      obtain ⟨ob, rel, _⟩ := cycle_complete_honest prog w hK σ τ i arithmetic fetch hs
      exact ⟨_, rfl, ob, rel⟩
    · obtain ⟨k, a, b, rd, imm, route⟩ := shiftRoute_of_inS2 i shift
      obtain ⟨ob, rel, _⟩ := cycle_complete_shift_honest prog w hK σ τ i route fetch hs
      have same : base = shiftBase σ τ a b rd hK := by
        simp [base, row, rowOf_shiftRoute route, honestBase, shiftBase]
      rw [route, same]
      exact ⟨_, rfl, ob, rel⟩
    · simp [noAccess] at access
  obtain ⟨p, made, ob, lane⟩ := witness
  refine ⟨base, p, [], made, ?_⟩
  simp only [written, integerAt, noM, Option.map_none]
  exact ⟨ob, by rw [lane_words_of_no_access lines.2 width]; exact lane,
    by simp [IntegerRecord, mode], ⟨by simp [recordsAt, BytecodeRow.crosses_word_eq, width],
      by simp [recordsAt]⟩⟩

/-- Dispatch a successful fetch to the corresponding computation of its native and record fields. -/
private theorem alignedProduced (lines : cfg.BaseLines) (flag : w.zicclsm = false) (hK : 0 < K) (j : ℕ)
    (fetch : prog σ.pc = some i) (hs : step prog w σ = some τ)
    (lowered : lower cfg w.lowestAddress σ.pc i = some bc) :
    Produced cfg prog w hK σ τ i bc j := by
  obtain ⟨_, other, same, executed, _, listed⟩ := (step_eq_some_iff ..).mp hs
  cases Option.some.inj (same.symm.trans fetch)
  cases mul : i.inM with
  | true => exact mulProduced hK j mul lowered executed listed
  | false =>
    rw [(lower_of_base_instruction _ _ _ _ mul).1] at lowered
    cases lowered
    cases access : i.isAccess with
    | false => exact ordinaryAligned lines hK j mul access fetch hs
    | true =>
      cases i with
      | load op rd a imm => exact alignedLoad lines flag hK op rd a imm j executed listed
      | store op src a imm => exact alignedStore lines flag hK op src a imm j executed listed
      | _ => contradiction


/-- The native producer computes a checked witness under either window policy. -/
private theorem configuredProduced (hap : cfg.ap = false) (flag : w.zicclsm = cfg.zicclsm)
    (hK : 0 < K) (j : ℕ) (fetch : prog σ.pc = some i) (hs : step prog w σ = some τ)
    (lowered : lower cfg w.lowestAddress σ.pc i = some bc) :
    Produced cfg prog w hK σ τ i bc j := by
  cases on : cfg.zicclsm with
  | true => exact produced ⟨on, hap⟩ hK j fetch hs lowered
  | false => exact alignedProduced ⟨on, hap⟩ (flag.trans on) hK j fetch hs lowered

variable {shape : Shape} (inst : Instance shape)

/-- The row and the two lists computed in cycle order encode the entire padded run. -/
theorem configuredEncoding (scope : shape.configuration.InScope = true) (steps : ℕ)
    (aligned : inst.source.Aligned)
    {haltState final : State (2 ^ Protocol.Tables.logKRam inst.admitted.widths)}
    (reached : run inst.source (machineWindow inst) steps (Run.initialState (publicRows inst)) =
      some haltState)
    (halt : inst.source haltState.pc = some (Run.haltInstr inst.statement.panic))
    (prem : HonestPremises (logT := shape.logT) shape.configuration inst.admitted.widths
      (publicRows inst) inst.source (machineWindow inst) inst.statement.panic final) :
    HonestEncoding shape.configuration Integer.encodeIntegerFields inst.admitted.widths
      (publicRows inst) inst.source (machineWindow inst) (Run.initialState (publicRows inst))
      (2 ^ shape.logT) (nativeTable inst steps) (honestStraddleRecords inst steps)
      (honestIntegerRecords inst steps) := by
  let ports := fun n => (honestCycle inst steps n).bind CycleWitness.straddle
  let integers := fun n => (honestCycle inst steps n).bind CycleWitness.integer
  refine ⟨?_, collectedBound StraddleRecord.cycle ports _, collectedBound MRecord.cycle integers _⟩
  intro j state before
  obtain ⟨next, after⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt
  have hs := Run.run_step _ _ _ _ _ before after
  obtain ⟨_, instr, fetch, executed, _⟩ := (step_eq_some_iff ..).mp hs
  obtain ⟨_, row, _, lowered, _⟩ := prem.rows _ _ fetch
  have normal := noExpansion scope
  obtain ⟨b, raw, rs, made, ob, lane, integer, checks⟩ :=
    configuredProduced normal prem.windowFlag (Nat.two_pow_pos _) j.val fetch hs lowered
  let p := written j.val instr b raw
  let index := (state.pc - (publicRows inst).pcBase).toNat / 4
  have cycle : honestCycle inst steps j.val = some
      ⟨Run.committedRow inst.admitted.widths index p, integerAt j.val instr b,
        straddleAt shape.configuration j.val state row b p⟩ := by
    simp only [honestCycle, clipped aligned reached halt, before, Option.bind_eq_bind,
      Option.bind_some, fetch, hs, lowered, made]
    rfl
  refine ⟨instr, row, b, p, fetch, lowered, ob, lane, integer, ?_, ?_, ?_⟩
  · rw [nativeTable, cycle]
    rfl
  · have localRead := collectedAt MRecord.cycle integers j
    change mRecordsAt (honestIntegerRecords inst steps) j.val =
      (((honestCycle inst steps j.val).bind CycleWitness.integer).map Subtype.val).toList at localRead
    rw [cycle] at localRead
    simp only [localRead, Option.bind_some, p, written, integerAt]
    cases activeMOp instr <;> simp [IntegerFields.writeTo]
  · have localRead := collectedAt StraddleRecord.cycle ports j
    change recordsAt (honestStraddleRecords inst steps) j.val =
      (((honestCycle inst steps j.val).bind CycleWitness.straddle).map Subtype.val).toList at localRead
    rw [cycle] at localRead
    cases enabled : shape.configuration.zicclsm with
    | true => exact straddleProduced ⟨enabled, normal⟩ lowered ob lane executed checks localRead
    | false =>
      rw [noCrossingFamily (prem.windowFlag.trans enabled)]
      change recordsAt (honestStraddleRecords inst steps) j.val = []
      change recordsAt (honestStraddleRecords inst steps) j.val =
        ((straddleAt shape.configuration j.val state row b p).map Subtype.val).toList at localRead
      rw [localRead, noStraddleAt ⟨enabled, normal⟩ _ lowered ob lane]
      rfl

end BinaryJoltQed.Piop.Composition.MachineProof
