import BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries

/-!
# Computing the honest cycles

The machine witnesses for ordinary instructions and shifts already specify their
words. For memory accesses we retain the located address and the actual result
while checking the lane and the possible crossing record.
-/

namespace BinaryJoltQed.Piop.Composition.MachineProof

open Spec Rv64i Bytecode Constraints.Run
open Rv64i.Configured StraddleRecord
open private access_obligations from BinaryJoltQed.Cycle.Straddle.Complete
open private cycleRelation_m_iff lower_of_base_instruction from BinaryJoltQed.Cycle.M
open private record_family from BinaryJoltQed.Machine.Run.Proofs.Witness

variable {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
  {σ τ : State K} {i : Instr} {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}

/-- Install the position and flags exactly when this cycle produces an integer record. -/
private def written (j : ℕ) (i : Instr) (base : BaseWords) (parts : SourceParts) :=
  match integerAt j i base with
  | some record => record.val.fields.writeTo parts
  | none => parts

/-- The concrete computation returns words satisfying the cycle checks before placement. -/
private def Produced (cfg : Configuration) (prog : Program) (w : Window K) (hK : 0 < K)
    (σ τ : State K) (i : Instr) (bc : BytecodeRow) (j : ℕ) : Prop :=
  ∃ base raw records, cycleWords hK w σ τ i bc = some (base, raw) ∧
    let p := written j i base raw
    Obligations prog w σ bc base p ∧
    Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base p) ∧
    IntegerRecord bc base ∧ StraddleObligations cfg σ bc base p records j

/-- On loads the register read from the successor also handles discarded and crossing results. -/
private theorem loadProduced (lines : cfg.ZicclsmLines) (hK : 0 < K)
    (op : LoadOp) (rd a : Reg) (imm : BitVec 12) (j : ℕ)
    (executed : exec w (.load op rd a imm) σ = some τ) (listed : (prog τ.pc).isSome) :
    Produced cfg prog w hK σ τ (.load op rd a imm)
      (rowOf w.lowestAddress σ.pc (.load op rd a imm)) j := by
  cases loc : w.locate (σ.read a + sext imm) op.width with
  | none => simp [exec, loc] at executed
  | some location =>
    obtain ⟨first, offset⟩ := location
    simp only [exec, loc, Option.bind_eq_bind, Option.bind_some, Option.some.injEq] at executed
    subst τ
    let row := rowOf w.lowestAddress σ.pc (.load op rd a imm)
    let value : Word := if rd = 0 then 0 else op.extend (σ.loadAt first offset op.width)
    let b := accessBase σ row value first
    let p := accessParts (b.rdPreValue ^^^ value) first.val offset
    have size : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
      cases op <;> simp [LoadOp.width]
    obtain ⟨idx, pos, bound, address⟩ :=
      access_parts_of_location size loc (b.rdPreValue ^^^ value) row b
    have result : b.rdPreValue ^^^ p.inc = value := Rv64i.xor_cancel_left _ _
    have ob : Obligations prog w σ row b p := by
      apply access_obligations row value p idx bound _ listed
      rw [show stores row = false from rowOf_load_stores ..]
      exact result.symm
    have decoded : Configured.DecodedRelation cfg w.lowestAddress row b p := by
      apply (load_decoded_zicclsm lines _ _ _ _ _ _ _ _).mpr
      refine ⟨address.trans ?_, ?_, rfl⟩
      · rw [add_sub_lowestAddress]
        simp [b, accessBase, row]
      · change value = _
        rw [show p.pos.toNat % 8 = offset from pos, result]
        by_cases discard : rd = 0#5 <;> by_cases inside : offset + op.width ≤ 8 <;>
          simp [value, State.loadAt, discard, inside, b, accessBase]
    obtain ⟨rs, checked, _⟩ := records_of_location lines.1 σ j loc
      (load_access_width w.lowestAddress σ.pc op rd a imm) (parts := p) (base := b) idx pos (by
        intro cross
        obtain ⟨kind, selected, _, discarded, ordinary⟩ :=
          load_kind_of_crossing lines.1 w.lowestAddress σ.pc op rd a imm cross
        refine ⟨kind, selected, ?_⟩
        intro r kindEq off low high _
        rw [result]
        by_cases zero : rd = 0
        · rw [loadResult, kindEq, ite_eq_left (discarded zero)]
          exact (ite_eq_left zero).symm
        · rw [load_result_eq_of_kind σ first offset op r (kindEq.trans (ordinary zero)) off low high]
          exact (ite_eq_right zero).symm)
    refine ⟨b, p, rs, ?_, ob, (Configured.laneWords_relation _ _ _ _ _ ob.pos).mpr decoded, ?_, checked⟩
    · simp only [cycleWords, loc, Option.bind_eq_bind, Option.bind_some, read_next, read_write]
      rfl
    · simp [IntegerRecord, rowOf, sourceRow]

/-- Stores write the native difference only for an access contained in the low word. -/
private theorem storeProduced (lines : cfg.ZicclsmLines) (hK : 0 < K)
    (op : StoreOp) (src a : Reg) (imm : BitVec 12) (j : ℕ)
    (executed : exec w (.store op src a imm) σ = some τ) (listed : (prog τ.pc).isSome) :
    Produced cfg prog w hK σ τ (.store op src a imm)
      (rowOf w.lowestAddress σ.pc (.store op src a imm)) j := by
  cases loc : w.locate (σ.read a + sext imm) op.width with
  | none => simp [exec, loc] at executed
  | some location =>
    obtain ⟨first, offset⟩ := location
    let row := rowOf w.lowestAddress σ.pc (.store op src a imm)
    let b := accessBase σ row (σ.read src) first
    let updated := if offset + op.width ≤ 8 then
        storeBytes (σ.ram first) (σ.read src) op.width offset else σ.ram first
    let p := accessParts (σ.ram first ^^^ updated) first.val offset
    have size : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
      cases op <;> simp [StoreOp.width]
    obtain ⟨idx, pos, bound, address⟩ :=
      access_parts_of_location size loc (σ.ram first ^^^ updated) row b
    simp only [exec, loc, Option.bind_eq_bind, Option.bind_some] at executed
    have next : τ.pc = σ.pc + 4 := by split at executed <;> cases executed <;> rfl
    have ob : Obligations prog w σ row b p := by
      apply access_obligations row (σ.read src) p idx bound _ (by rw [← next]; exact listed)
      simp [row]
    have result : b.ramReadValue ^^^ p.inc = updated := Rv64i.xor_cancel_left (σ.ram first) updated
    have decoded : Configured.DecodedRelation cfg w.lowestAddress row b p := by
      apply (store_decoded_zicclsm lines _ _ _ _ _ _ _ _).mpr
      refine ⟨address.trans ?_, ?_, ?_, rfl⟩
      · rw [add_sub_lowestAddress]
        simp [b, accessBase, row]
      · simp [b, accessBase, row]
      · rw [show p.pos.toNat % 8 = offset from pos, result]
        simp [b, accessBase, row, updated]
    obtain ⟨rs, checked, _⟩ := records_of_location lines.1 σ j loc
      (store_access_width w.lowestAddress σ.pc op src a imm) (parts := p) (base := b) idx pos (by
        intro _
        refine ⟨op.accessKind, store_access_kind .., ?_⟩
        intro r _ _ _ _ load
        cases op <;> contradiction)
    refine ⟨b, p, rs, ?_, ob, (Configured.laneWords_relation _ _ _ _ _ ob.pos).mpr decoded, ?_, checked⟩
    · split at executed <;> cases executed <;> simp [cycleWords, p, updated, b, row, *]
    · simp [IntegerRecord, rowOf, sourceRow]

/-- The M flags leave the increment and register reads unchanged. -/
private theorem mulProduced (hK : 0 < K) (j : ℕ)
    (mul : i.inM = true) (lowered : lower cfg w.lowestAddress σ.pc i = some bc)
    (executed : exec w i σ = some τ) (listed : (prog τ.pc).isSome) :
    Produced cfg prog w hK σ τ i bc j := by
  have width := access_width_eq_none_of_lower_of_no_access lowered
    (by cases i <;> first | rfl | contradiction)
  have empty (p : SourceParts) :
      (recordsAt [] j).length = (bc.crossesWord cfg (p.pos.toNat % 8)).toNat := by
    simp [recordsAt, BytecodeRow.crosses_word_eq, width]
  cases i <;> try contradiction
  all_goals
    rename_i op rd a b
    unfold lower at lowered
    split at lowered
    · contradiction
    cases lowered
    simp only [exec, Option.some.injEq] at executed
    subst τ
    let result := op.eval (σ.read a) (σ.read b)
    let base := shiftBase σ (σ.next rd result) a b rd hK
    let raw := shiftParts base 0
    refine ⟨base, raw, [], ?_, ?_⟩
    · by_cases zero : rd = 0#5 <;>
        simp [cycleWords, honestParts, honestBase, sourceRow, rowOf, shiftRoute, zero,
          withRdX0, base, shiftBase, raw, shiftParts, result, Variant.lineFor, Configuration.rv64i,
          Configuration.ap_eq, Variant.line]
    · intro p
      have pos : p.pos.toNat < 64 := by
        simp only [p, written]
        split
        · simp only [IntegerFields.writeTo, BitVec.toNat_ofNat]
          omega
        · exact (by decide : 0 < 64)
      refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, listed, pos⟩, ?_, ?_, ⟨?_, by simp [recordsAt]⟩⟩
      · simp [base, shiftBase, sourceRow, rowOf]
      · simp [base, shiftBase, sourceRow, rowOf]
      · simp [base, shiftBase, sourceRow, rowOf]
      · by_cases zero : rd = 0#5 <;>
          simp [p, written, integerAt, activeMOp, IntegerFields.writeTo, raw, shiftParts, stores,
            sourceRow, rowOf, zero, withRdX0]
      · unfold p written
        split <;> exact hK
      · change σ.ram ⟨0, hK⟩ = _
        apply congrArg σ.ram
        apply Fin.ext
        change 0 = p.ramIndex.toNat
        unfold p written
        split <;> rfl
      · apply (cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ pos).mpr
        exact ⟨rfl, fun zero => by simp [base, shiftBase, zero]⟩
      · by_cases zero : rd = 0#5 <;>
          simp [IntegerRecord, base, shiftBase, read_next, read_write, zero, result]
      · exact empty p

/-- The two non-memory witness constructors compute the same words as the cycle producer. -/
private theorem ordinaryProduced (lines : cfg.ZicclsmLines) (hK : 0 < K) (j : ℕ)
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
private theorem produced (lines : cfg.ZicclsmLines) (hK : 0 < K) (j : ℕ)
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
    | false => exact ordinaryProduced lines hK j mul access fetch hs
    | true =>
      cases i with
      | load op rd a imm => exact loadProduced lines hK op rd a imm j executed listed
      | store op src a imm => exact storeProduced lines hK op src a imm j executed listed
      | _ => contradiction


/-- Every record collected from the cycle range has a pointer in that range. -/
private theorem collectedBound {α : Type} (key : α → ℕ)
    (produce : (j : ℕ) → Option {r : α // key r = j}) (T : ℕ) :
    ∀ r ∈ (List.range T).filterMap (fun j => (produce j).map Subtype.val), key r < T := by
  intro r hr
  obtain ⟨j, inside, found⟩ := List.mem_filterMap.mp hr
  obtain ⟨x, _, rfl⟩ := Option.map_eq_some_iff.mp found
  rw [x.property]
  exact List.mem_range.mp inside

/-- Filtering the collected records by their pointer inverts the indexed producer. -/
private theorem collectedAt {α : Type} (key : α → ℕ)
    (produce : (j : ℕ) → Option {r : α // key r = j}) {T : ℕ} (j : Fin T) :
    ((List.range T).filterMap (fun n => (produce n).map Subtype.val)).filter
      (fun r => key r == j.val) = ((produce j.val).map Subtype.val).toList := by
  let get := fun n => (produce n).map Subtype.val
  have select (xs : List ℕ) (nodup : xs.Nodup) :
      (xs.filterMap get).filter (fun r => key r == j.val) =
        if j.val ∈ xs then (get j.val).toList else [] := by
    induction xs with
    | nil => simp
    | cons n xs ih =>
      obtain ⟨absent, tail⟩ := List.nodup_cons.mp nodup
      rw [List.filterMap_cons]
      by_cases eq : n = j.val
      · subst n
        cases h : produce j.val with
        | none =>
          have hg : get j.val = none := by simp [get, h]
          simp [hg, ih tail, absent]
        | some r =>
          have hg : get j.val = some r.val := by simp [get, h]
          simp [hg, ih tail, absent, r.property]
      · cases h : produce n with
        | none =>
          have hg : get n = none := by simp [get, h]
          simp [hg, ih tail, Ne.symm eq]
        | some r =>
          have hg : get n = some r.val := by simp [get, h]
          simp [hg, ih tail, Ne.symm eq, eq, r.property]
  exact (select (List.range T) List.nodup_range).trans
    (ite_eq_left (List.mem_range.mpr j.isLt))

/-- Clearing the unused source of a load preserves all of the port checks. -/
theorem committedAgrees {r : StraddleRecord} (agree : r.Agrees cfg σ bc base parts) :
    r.committed.Agrees cfg σ bc base parts := by
  unfold StraddleRecord.committed
  split
  · exact agree
  · rename_i load
    exact ⟨agree.kind, agree.baseWord, agree.offset, agree.inside, agree.oldLow, agree.oldHigh,
      fun h => (load h).elim, agree.result⟩

/-- A checked record fixes every bit of the crossing record that the producer writes. -/
private theorem crossingProduced {j : ℕ} {r : StraddleRecord} (ptr : r.cycle = j)
    (agree : r.Agrees cfg σ bc base parts) :
    (straddleAt cfg j σ bc base parts).map Subtype.val = some r.committed := by
  have kind := agree.kind
  have inside := agree.inside
  have offset := agree.offset
  have idx := agree.baseWord
  have cross := r.straddling
  have lo := agree.oldLow
  have hi := agree.oldHigh
  have source := agree.source
  cases r
  dsimp only at *
  subst_vars
  simp only [straddleAt, kind, Option.bind_eq_bind, Option.bind_some, cross, inside,
    ↓reduceDIte, Option.pure_def, Option.map_some, StraddleRecord.committed]
  split <;> simp_all only

/-- A noncrossing cycle cannot pass the crossing test of any selected kind. -/
private theorem noCrossing (enabled : cfg.zicclsm = true) (j : ℕ)
    (absent : bc.crossesWord cfg (parts.pos.toNat % 8) = false) :
    straddleAt cfg j σ bc base parts = none := by
  cases kind : bc.accessKind cfg with
  | none => simp [straddleAt, kind]
  | some k =>
    simp [BytecodeRow.crosses_word_eq, BytecodeRow.width_of_access_kind kind, enabled] at absent
    simp [straddleAt, kind, absent]

/-- The optional straddle record is the unique committed record of a crossing. -/
private theorem straddleProduced (lines : cfg.ZicclsmLines) {j : ℕ}
    {checkedRecords actual : List StraddleRecord}
    (lowered : lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (executed : exec w i σ = some τ)
    (checked : StraddleObligations cfg σ bc base parts checkedRecords j)
    (localRead : recordsAt actual j = ((straddleAt cfg j σ bc base parts).map Subtype.val).toList) :
    match crossingFamily w σ i with
    | some fam => ∃ r, recordsAt actual j = [r] ∧ r.family = fam ∧ r.Agrees cfg σ bc base parts
    | none => recordsAt actual j = [] := by
  rw [(Machine.Run.crossing_spec lines lowered ob lane executed).1]
  cases crossing : bc.crossesWord cfg (parts.pos.toNat % 8) with
  | false => simp [localRead, noCrossing lines.1 j crossing]
  | true =>
    have parity := checked.parity
    rw [crossing] at parity
    obtain ⟨r, mem, ptr⟩ := recordOfOdd StraddleRecord.cycle (xs := checkedRecords) (j := j) parity
    have agree := checked.agrees r (List.mem_filter.mpr ⟨mem, beq_iff_eq.mpr ptr⟩)
    rw [crossingProduced ptr agree] at localRead
    exact ⟨r.committed, localRead, record_family lines (committedAgrees agree), committedAgrees agree⟩

/-- Clipping the clock at the first halt gives the same state throughout the padded run. -/
private theorem clipped {start final : State K} {n : ℕ} {panic : Bool}
    (aligned : prog.Aligned) (reached : run prog w n start = some final)
    (halt : prog final.pc = some (Run.haltInstr panic)) (j : ℕ) :
    run prog w (min j n) start = run prog w j start := by
  rcases le_total j n with before | after
  · rw [min_eq_left before]
  have pc := (aligned _ _ halt).1
  have loop : step prog w final = some final :=
    (step_eq_some_iff ..).mpr ⟨pc, _, halt, by cases panic <;> rfl, pc,
      Option.isSome_iff_exists.mpr ⟨_, halt⟩⟩
  rw [min_eq_right after, reached]
  induction j, after using Nat.le_induction with
  | base => exact reached.symm
  | succ j _ ih =>
    rw [run_add_cycles, ← ih, Option.bind_eq_bind, Option.bind_some, run, loop,
      Option.bind_eq_bind, Option.bind_some, run]

variable {shape : Shape} (inst : Instance shape)

/-- The native table before the prover fills the spare columns of sheet zero. -/
def nativeTable (steps : ℕ) (j : Fin (2 ^ shape.logT)) : Fin 256 → Bool :=
  ((honestCycle inst steps j.val).map CycleWitness.native).getD (fun _ => false)

/-- The row and the two lists computed in cycle order encode the entire padded run. -/
theorem orderedEncoding (mask : shape.configuration.mask = 3) (steps : ℕ)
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
  have lines := lines_of_three mask
  obtain ⟨b, raw, rs, made, ob, lane, integer, checks⟩ :=
    produced lines (Nat.two_pow_pos _) j.val fetch hs lowered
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
  · apply straddleProduced lines lowered ob lane executed checks
    have localRead := collectedAt StraddleRecord.cycle ports j
    change recordsAt (honestStraddleRecords inst steps) j.val =
      (((honestCycle inst steps j.val).bind CycleWitness.straddle).map Subtype.val).toList at localRead
    rw [cycle] at localRead
    exact localRead

end BinaryJoltQed.Piop.Composition.MachineProof
